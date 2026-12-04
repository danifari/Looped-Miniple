"""Pre-pilot CPU/GPU unit tests for Looped MiniPLE (Track A — Middle-Cycle topology)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import AnchorInjection, MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder
from train import (
    DecayMixtureLoader,
    MemmapTokenLoader,
    accumulate_logical_microbatch,
    save_checkpoint,
    wsd_lr,
)


def make_small_looped_config(
    *,
    n_layers: int = 18,
    prelude_layers: int = 2,
    core_layers: int = 12,
    tail_layers: int = 4,
    attention_pattern: str = "GGLLLGLLLGLLLGLLLG",
    num_loops: int = 2,
    core_checkpoint_mode: str = "none",
    max_seq_len: int = 16,
    local_window: int = 4,
    vocab_size: int = 64,
    d_model: int = 32,
    d_ff: int = 64,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 8,
    ple_dim: int = 8,
) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        n_layers=n_layers,
        d_model=d_model,
        d_ff=d_ff,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        local_window=local_window,
        attention_pattern=attention_pattern,
        prelude_layers=prelude_layers,
        core_layers=core_layers,
        tail_layers=tail_layers,
        num_loops=num_loops,
        anchor_init_alpha=0.1,
        core_post_norm_init=0.15,
        core_checkpoint_mode=core_checkpoint_mode,
        ple_dim=ple_dim,
        attn_backend="sdpa",
        loss_backend="chunked",
        ce_chunk_size=16,
    )


def activate_all_residual_branches(model: MiniPLE, seed: int = 42) -> None:
    """Give Prelude/Tail projections and sinks small non-zero weights so every slot contributes."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            if not block.is_core:
                block.attn.out_proj.weight.normal_(0.0, 0.02, generator=gen)
                block.mlp.fc2.weight.normal_(0.0, 0.02, generator=gen)
            block.attn.sink_logits.normal_(0.0, 0.1, generator=gen)


class LoopedMiniPLETests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Test 1: Parameter inventory, initialization, versioning & grouping
    # ------------------------------------------------------------------
    def test_1_parameters_initialization_and_optimizer_grouping(self):
        torch.manual_seed(1337)
        cfg = MiniPLEConfig()
        self.assertEqual(cfg.core_checkpoint_mode, "none")
        self.assertFalse(cfg.gradient_checkpointing)
        model = MiniPLE(cfg)

        # Exact unique parameter count and Track A +-10% size band.
        unique_params = model.num_parameters()
        self.assertEqual(unique_params, 146_544_016)
        self.assertGreaterEqual(unique_params, 131_846_415)
        self.assertLessEqual(unique_params, 161_145_617)
        self.assertEqual(unique_params - 146_496_016, 48_000)

        # Ensure no weight is counted twice.
        all_params = list(model.parameters())
        param_ids = [id(p) for p in all_params]
        self.assertEqual(len(param_ids), len(set(param_ids)))
        self.assertEqual(sum(p.numel() for p in all_params), 146_544_016)

        # Effective depth & attention sequence checks.
        summary = model.parameter_summary()
        self.assertEqual(summary["n_effective_layers"], 30)
        self.assertEqual(summary["active_parameters_per_forward"], 204_553_456)
        self.assertEqual(cfg.effective_attention_pattern(), "GG" + "LLLG" * 7)
        self.assertEqual(cfg.effective_layers(1), 18)
        self.assertEqual(cfg.effective_layers(2), 30)
        self.assertEqual(cfg.effective_layers(3), 42)

        # Initialization rules: Prelude (0-1) & Tail (14-17) zero-init; Core (2-13) scaled Gaussian + LayerScale post-norms.
        expected_sigma_core = 0.02 / math.sqrt(2.0 * 30)
        for idx, block in enumerate(model.blocks):
            if 2 <= idx <= 13:
                self.assertTrue(block.is_core)
                self.assertIsNone(block.attn.norm)
                self.assertIsNone(block.mlp.norm)
                self.assertGreater(block.attn.out_proj.weight.abs().max().item(), 0.0)
                self.assertGreater(block.mlp.fc2.weight.abs().max().item(), 0.0)
                self.assertAlmostEqual(
                    block.attn.out_proj.weight.std().item(), expected_sigma_core, delta=expected_sigma_core * 0.08
                )
                self.assertAlmostEqual(
                    block.mlp.fc2.weight.std().item(), expected_sigma_core, delta=expected_sigma_core * 0.08
                )
                for norm in (*block.attn_pre_norms, *block.mlp_pre_norms):
                    self.assertTrue(torch.allclose(norm.weight, torch.ones_like(norm.weight)))
                for norm in (*block.attn_post_norms, *block.mlp_post_norms):
                    self.assertTrue(torch.allclose(norm.weight, torch.full_like(norm.weight, 0.15)))
            else:
                self.assertFalse(block.is_core)
                self.assertIsNotNone(block.attn.norm)
                self.assertIsNotNone(block.mlp.norm)
                self.assertEqual(block.attn.out_proj.weight.abs().max().item(), 0.0)
                self.assertEqual(block.mlp.fc2.weight.abs().max().item(), 0.0)

        self.assertIsInstance(model.anchor_injection, AnchorInjection)
        self.assertTrue(torch.allclose(model.anchor_injection.norm_s.weight, torch.ones(640)))
        self.assertTrue(torch.allclose(model.anchor_injection.norm_e.weight, torch.ones(640)))
        self.assertTrue(torch.allclose(model.anchor_injection.alpha, torch.full((640,), 0.1)))

        # Optimizer grouping check (Muon vs AdamW WD>0 vs AdamW WD=0).
        optimizer = MuonAdamW(
            model, lr=6e-4, muon_lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        group_summary = optimizer.parameter_group_summary()
        print(
            f"\n[Test 1] Optimizer groups: "
            f"Muon={group_summary['muon']['params']:,} ({group_summary['muon']['tensors']} tensors), "
            f"AdamW WD>0={group_summary['adamw_wd_pos']['params']:,}, "
            f"AdamW WD=0={group_summary['adamw_wd_zero']['params']:,} ({group_summary['adamw_wd_zero']['tensors']} tensors), "
            f"Total={group_summary['total']['params']:,}"
        )
        self.assertEqual(group_summary["muon"]["params"], 87_736_320)
        self.assertEqual(group_summary["adamw_wd_pos"]["params"], 0)
        self.assertEqual(group_summary["adamw_wd_zero"]["params"], 58_807_696)
        self.assertEqual(group_summary["total"]["params"], 146_544_016)

        muon_group, adamw_group = optimizer.param_groups
        self.assertEqual(muon_group["kind"], "muon")
        self.assertEqual(adamw_group["kind"], "adamw")
        self.assertEqual(adamw_group["weight_decay"], 0.0)

        # Verify Q/K/V split on all 18 blocks in Muon.
        qkv_splits = [
            split
            for name, split in zip(muon_group["param_names"], muon_group["splits"])
            if name.endswith(".attn.qkv_proj.weight")
        ]
        self.assertEqual(len(qkv_splits), 18)
        self.assertTrue(all(s == [512, 128, 128] for s in qkv_splits))

        # Verify ALL gamma^(r) and AnchorInjection parameters are in AdamW WD=0.
        adamw_names = set(adamw_group["param_names"])
        for anchor_param in (
            "anchor_injection.norm_s.weight",
            "anchor_injection.norm_e.weight",
            "anchor_injection.alpha",
        ):
            self.assertIn(anchor_param, adamw_names)
        for idx in range(2, 14):
            for norm_list in ("attn_pre_norms", "attn_post_norms", "mlp_pre_norms", "mlp_post_norms"):
                for r in range(2):
                    self.assertIn(f"blocks.{idx}.{norm_list}.{r}.weight", adamw_names)

        # Verify checkpoint versioning rejects incompatible baseline configs.
        legacy_cfg = asdict(cfg)
        legacy_cfg.pop("config_version")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            MiniPLEConfig.from_checkpoint(legacy_cfg)
        bad_cfg = asdict(cfg)
        bad_cfg["config_version"] = "baseline_v2"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            MiniPLEConfig.from_checkpoint(bad_cfg)

    # ------------------------------------------------------------------
    # Test 2: Strict causality through both passes of the recurrent Core
    # ------------------------------------------------------------------
    def test_2_causality_through_recurrent_core(self):
        torch.manual_seed(1337)
        cfg = make_small_looped_config(
            max_seq_len=16, local_window=4, core_checkpoint_mode="none"
        )
        model = MiniPLE(cfg).eval()
        activate_all_residual_branches(model, seed=101)

        batch_size, seq_len, t0 = 2, 12, 6
        x1 = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
        x2 = x1.clone()
        x2[:, t0 + 1 :] = (x2[:, t0 + 1 :] + 7) % cfg.vocab_size

        with torch.no_grad():
            for loops in (1, 2, 3):
                with self.subTest(num_loops=loops):
                    logits1 = model(x1, return_logits=True, num_loops_override=loops)["logits"]
                    logits2 = model(x2, return_logits=True, num_loops_override=loops)["logits"]
                    prefix_diff = (logits1[:, : t0 + 1] - logits2[:, : t0 + 1]).abs().max().item()
                    suffix_diff = (logits1[:, t0 + 1 :] - logits2[:, t0 + 1 :]).abs().max().item()
                    self.assertLess(prefix_diff, 1e-5)
                    self.assertGreater(suffix_diff, 1e-3)

    # ------------------------------------------------------------------
    # Test 3: Full BPTT gradient flow & selective checkpoint equivalence
    # ------------------------------------------------------------------
    def test_3_full_bptt_gradient_flow_and_checkpoint_modes(self):
        torch.manual_seed(1337)
        base_cfg = make_small_looped_config(
            n_layers=6,
            prelude_layers=1,
            core_layers=4,
            tail_layers=1,
            attention_pattern="GLLLGG",
            max_seq_len=12,
            local_window=4,
            core_checkpoint_mode="none",
        )
        base_model = MiniPLE(base_cfg)
        init_state = {k: v.clone() for k, v in base_model.state_dict().items()}

        x = torch.randint(0, base_cfg.vocab_size, (2, 10))
        y = torch.randint(0, base_cfg.vocab_size, (2, 10))

        reference_loss = None
        reference_grads: dict[str, torch.Tensor] = {}

        for mode in ("none", "core_pass0", "core_only", "all"):
            with self.subTest(core_checkpoint_mode=mode):
                cfg = make_small_looped_config(
                    n_layers=6,
                    prelude_layers=1,
                    core_layers=4,
                    tail_layers=1,
                    attention_pattern="GLLLGG",
                    max_seq_len=12,
                    local_window=4,
                    core_checkpoint_mode=mode,
                )
                model = MiniPLE(cfg).train()
                model.load_state_dict(init_state, strict=True)
                loss = model(x, y)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()

                # Check every required region has finite, non-zero gradients.
                self.assertIsNotNone(model.anchor_injection.alpha.grad)
                self.assertTrue(torch.isfinite(model.anchor_injection.alpha.grad).all())
                self.assertGreater(model.anchor_injection.alpha.grad.abs().max().item(), 0.0)
                for anchor_norm in (model.anchor_injection.norm_s, model.anchor_injection.norm_e):
                    self.assertTrue(torch.isfinite(anchor_norm.weight.grad).all())
                    self.assertGreater(anchor_norm.weight.grad.abs().max().item(), 0.0)

                # Core gamma^(0) and gamma^(1) must both receive non-zero finite gradients.
                for idx in range(cfg.prelude_layers, cfg.prelude_layers + cfg.core_layers):
                    block = model.blocks[idx]
                    for r in range(cfg.num_loops):
                        for norm in (
                            block.attn_pre_norms[r],
                            block.attn_post_norms[r],
                            block.mlp_pre_norms[r],
                            block.mlp_post_norms[r],
                        ):
                            self.assertIsNotNone(norm.weight.grad)
                            self.assertTrue(torch.isfinite(norm.weight.grad).all())
                            self.assertGreater(norm.weight.grad.abs().max().item(), 0.0)

                comp = model.component_grad_norms()
                for key in ("grad_norm_prelude", "grad_norm_core", "grad_norm_tail", "grad_norm_anchor"):
                    self.assertTrue(math.isfinite(comp[key]), key)
                    self.assertGreater(comp[key], 0.0, key)

                # Verify all parameters have finite grads and match uncheckpointed reference.
                if reference_loss is None:
                    reference_loss = loss.item()
                    for name, p in model.named_parameters():
                        self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                        self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")
                        reference_grads[name] = p.grad.detach().clone()
                else:
                    self.assertAlmostEqual(loss.item(), reference_loss, places=6)
                    for name, p in model.named_parameters():
                        self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                        self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")
                        diff = (p.grad - reference_grads[name]).abs().max().item()
                        self.assertLess(diff, 1e-5, f"Grad mismatch for {name} in mode={mode}: {diff}")

    # ------------------------------------------------------------------
    # Test 4: 30-slot KV-cache equivalence against parallel forward()
    # ------------------------------------------------------------------
    def test_4_kv_cache_30_slot_equivalence(self):
        torch.manual_seed(1337)
        cfg = make_small_looped_config(
            n_layers=18,
            prelude_layers=2,
            core_layers=12,
            tail_layers=4,
            attention_pattern="GGLLLGLLLGLLLGLLLG",
            num_loops=2,
            max_seq_len=16,
            local_window=4,
            core_checkpoint_mode="none",
        )
        model = MiniPLE(cfg).eval()
        activate_all_residual_branches(model, seed=202)

        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            # Reject wrong slot count (e.g. legacy 18-slot cache for R=2).
            bad_cache, bad_lengths = model.allocate_kv_cache(batch_size, num_loops_override=1)
            self.assertEqual(len(bad_cache), 18)
            with self.assertRaisesRegex(ValueError, "KV cache slot count mismatch"):
                model.forward_cached(input_ids[:, :4], bad_cache, bad_lengths)

            # Check R=2 (30 slots), R=1 (18 slots), and R=3 (42 slots).
            for loops, expected_slots in ((2, 30), (1, 18), (3, 42)):
                with self.subTest(num_loops=loops, expected_slots=expected_slots):
                    parallel_logits = model(
                        input_ids, return_logits=True, num_loops_override=loops
                    )["logits"]

                    # Prefill first 4 tokens, then decode remaining tokens autoregressively.
                    cache, lengths = model.allocate_kv_cache(batch_size, num_loops_override=loops)
                    self.assertEqual(len(cache), expected_slots)
                    prefill_len = 4
                    prefill_last = model.forward_cached(
                        input_ids[:, :prefill_len], cache, lengths, num_loops_override=loops
                    )
                    self.assertEqual(lengths.tolist(), [prefill_len] * batch_size)
                    self.assertLess(
                        (prefill_last - parallel_logits[:, prefill_len - 1]).abs().max().item(),
                        1e-4,
                    )

                    for pos in range(prefill_len, seq_len):
                        step_logits = model.forward_cached(
                            input_ids[:, pos : pos + 1], cache, lengths, num_loops_override=loops
                        )
                        self.assertEqual(lengths.tolist(), [pos + 1] * batch_size)
                        diff = (step_logits - parallel_logits[:, pos]).abs().max().item()
                        self.assertLess(diff, 1e-4, f"Mismatch at pos={pos}, R={loops}: {diff}")

                    # Pure token-by-token decode from pos=0 for default R=2.
                    if loops == 2:
                        cache_t, lengths_t = model.allocate_kv_cache(batch_size)
                        for pos in range(seq_len):
                            step_logits = model.forward_cached(
                                input_ids[:, pos : pos + 1], cache_t, lengths_t
                            )
                            diff = (step_logits - parallel_logits[:, pos]).abs().max().item()
                            self.assertLess(diff, 1e-4, f"Token-by-token mismatch at pos={pos}: {diff}")

    # ------------------------------------------------------------------
    # Test 5: Resume parity (10 continuous steps == 5 + save/load + 5)
    # ------------------------------------------------------------------
    def test_5_resume_parity_and_loop_diagnostics(self):
        cfg = make_small_looped_config(
            n_layers=6,
            prelude_layers=1,
            core_layers=4,
            tail_layers=1,
            attention_pattern="GLLLGG",
            max_seq_len=12,
            local_window=4,
            core_checkpoint_mode="core_only",
        )
        grad_accum = 2
        batch_size = 2
        seq_len = 8
        total_steps = 10
        stage1_steps = 7
        warmup_steps = 3

        def seed_all(seed: int):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        def run_step(model, optimizer, loader, step):
            lr_factor = wsd_lr(step, total_steps, stage1_steps, 1.0, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * lr_factor
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            for _ in range(grad_accum):
                x, y = loader.next_batch()
                loss = model(x, y) / grad_accum
                loss.backward()
                loss_total += float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return loss_total

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "train.bin"
            tokens = np.random.default_rng(1337).integers(
                0, cfg.vocab_size, size=2000, dtype=np.uint16
            )
            tokens.tofile(data_path)

            # Run A: 10 continuous steps.
            seed_all(1337)
            model_a = MiniPLE(cfg).train()
            opt_a = MuonAdamW(
                model_a, lr=6e-4, muon_lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)
            )
            loader_a = MemmapTokenLoader(
                data_path, batch_size, seq_len, torch.device("cpu"), seed=1347
            )
            losses_a = [run_step(model_a, opt_a, loader_a, s) for s in range(total_steps)]

            # Run B: 5 steps -> save_checkpoint -> reload -> 5 steps.
            seed_all(1337)
            model_b = MiniPLE(cfg).train()
            opt_b = MuonAdamW(
                model_b, lr=6e-4, muon_lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)
            )
            loader_b = MemmapTokenLoader(
                data_path, batch_size, seq_len, torch.device("cpu"), seed=1347
            )
            scaler_b = torch.amp.GradScaler("cpu", enabled=False)
            losses_b = [run_step(model_b, opt_b, loader_b, s) for s in range(5)]

            ckpt_path = root / "step5.pt"
            save_checkpoint(
                ckpt_path,
                model_b,
                opt_b,
                step=4,
                loader_states={"stage1": loader_b.state_dict()},
                args=argparse.Namespace(weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0),
                schedule={"tokens_per_step": batch_size * seq_len * grad_accum},
                scaler=scaler_b,
            )

            # Load into completely fresh model/optimizer/loader instances.
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg_reloaded = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
            model_r = MiniPLE(cfg_reloaded).train()
            model_r.load_state_dict(ckpt["model"], strict=True)
            opt_r = MuonAdamW(
                model_r, lr=6e-4, muon_lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)
            )
            opt_r.load_state_dict(ckpt["optimizer"])
            loader_r = MemmapTokenLoader(
                data_path, batch_size, seq_len, torch.device("cpu"), seed=9999
            )
            loader_r.load_state_dict(ckpt["loader_states"]["stage1"])
            torch.set_rng_state(ckpt["torch_rng"].cpu())
            np.random.set_state(ckpt["numpy_rng"])
            random.setstate(ckpt["python_rng"])

            start_step = int(ckpt["step"]) + 1
            self.assertEqual(start_step, 5)
            for s in range(start_step, total_steps):
                losses_b.append(run_step(model_r, opt_r, loader_r, s))

            # Compare per-step losses, model weights, optimizer state, and loader state.
            for s in range(total_steps):
                self.assertAlmostEqual(
                    losses_a[s], losses_b[s], places=6, msg=f"Loss mismatch at step {s}"
                )
            for (na, pa), (nb, pb) in zip(
                model_a.named_parameters(), model_r.named_parameters()
            ):
                self.assertEqual(na, nb)
                self.assertLess((pa - pb).abs().max().item(), 1e-6, f"Weight mismatch for {na}")

            # Verify optimizer state equality (Muon momentum buffers & AdamW exp_avg/exp_avg_sq).
            state_a = opt_a.state_dict()
            state_r = opt_r.state_dict()
            self.assertEqual(state_a["state"].keys(), state_r["state"].keys())
            for k in state_a["state"]:
                diff = (
                    state_a["state"][k]["momentum_buffer"]
                    - state_r["state"][k]["momentum_buffer"]
                ).abs().max().item()
                self.assertLess(diff, 1e-6)
            self.assertEqual(state_a["adamw"]["state"].keys(), state_r["adamw"]["state"].keys())
            for k in state_a["adamw"]["state"]:
                for field in ("exp_avg", "exp_avg_sq", "step"):
                    va = state_a["adamw"]["state"][k][field]
                    vr = state_r["adamw"]["state"][k][field]
                    if isinstance(va, torch.Tensor):
                        self.assertLess((va - vr).abs().max().item(), 1e-6)
                    else:
                        self.assertEqual(va, vr)

            self.assertEqual(loader_a.state_dict(), loader_r.state_dict())

            # Verify loop diagnostics and R=1 vs R=2 vs R=3 ablation on trained model.
            model_r.eval()
            x_diag, y_diag = loader_r.next_batch()
            with torch.no_grad():
                diag_out = model_r(x_diag, y_diag, return_loop_stats=True)
                self.assertIn("loss", diag_out)
                self.assertIn("loop_stats", diag_out)
                stats = diag_out["loop_stats"]
                for key in (
                    "loop_cos_s1_s2",
                    "loop_norm_ratio_s2_s1",
                    "alpha_mean",
                    "alpha_std",
                    "alpha_max",
                ):
                    self.assertIn(key, stats)
                    self.assertTrue(math.isfinite(stats[key]), key)
                loss_r1 = float(model_r(x_diag, y_diag, num_loops_override=1).item())
                loss_r2 = float(model_r(x_diag, y_diag, num_loops_override=2).item())
                loss_r3 = float(model_r(x_diag, y_diag, num_loops_override=3).item())
                self.assertTrue(all(math.isfinite(v) for v in (loss_r1, loss_r2, loss_r3)))
                self.assertNotAlmostEqual(loss_r1, loss_r2, places=5)
                self.assertNotAlmostEqual(loss_r2, loss_r3, places=5)

    # ------------------------------------------------------------------
    # Test 6: Logical batching (20 -> 10+10) exact equivalence & loader parity
    # ------------------------------------------------------------------
    def test_6_logical_batching_equivalence_full_and_sampled_softmax(self):
        cfg = make_small_looped_config(
            n_layers=6,
            prelude_layers=1,
            core_layers=4,
            tail_layers=1,
            attention_pattern="GLLLGG",
            max_seq_len=12,
            local_window=4,
            vocab_size=64,
            core_checkpoint_mode="none",
        )
        logical_mb = 4
        physical_mb = 2  # Mirrors 20 -> 10 + 10 logical batching
        grad_accum = 4
        seq_len = 8

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(2026)
            stream_paths = {}
            for name in ("l2", "qa", "style"):
                path = root / f"{name}.bin"
                rng.integers(0, cfg.vocab_size, size=4000, dtype=np.uint16).tofile(path)
                stream_paths[name] = path

            torch.manual_seed(1337)
            base_model = MiniPLE(cfg).train()
            activate_all_residual_branches(base_model, seed=303)
            init_state = {k: v.clone() for k, v in base_model.state_dict().items()}

            for regime, requested_p in (("full_softmax", 0), ("sampled_softmax", 32)):
                with self.subTest(regime=regime):
                    def make_runner():
                        m = MiniPLE(cfg).train()
                        m.load_state_dict(init_state, strict=True)
                        opt = MuonAdamW(
                            m, lr=6e-4, muon_lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)
                        )
                        mix = DecayMixtureLoader(
                            MemmapTokenLoader(stream_paths["l2"], logical_mb, seq_len, torch.device("cpu"), seed=10),
                            MemmapTokenLoader(stream_paths["qa"], logical_mb, seq_len, torch.device("cpu"), seed=20),
                            MemmapTokenLoader(stream_paths["style"], logical_mb, seq_len, torch.device("cpu"), seed=30),
                        )
                        builder = (
                            CandidateBuilder(
                                cfg.vocab_size,
                                candidate_counts=(32, 48),
                                negative_stride=17,
                            )
                            if requested_p > 0 else None
                        )
                        scaler = torch.amp.GradScaler("cpu", enabled=False)
                        return m, opt, mix, builder, scaler

                    model_full, opt_full, mix_full, builder_full, scaler_full = make_runner()
                    model_split, opt_split, mix_split, builder_split, scaler_split = make_runner()

                    # Observe physical input shapes/storage offsets seen by the split model.
                    seen_shapes: list[tuple[int, int]] = []
                    seen_offsets: list[int] = []
                    orig_forward = model_split.forward

                    def wrapped_forward(x_in, *args, **kwargs):
                        seen_shapes.append(tuple(x_in.shape))
                        seen_offsets.append(int(x_in.storage_offset()))
                        return orig_forward(x_in, *args, **kwargs)

                    model_split.forward = wrapped_forward

                    # Run 3 optimizer steps spanning stable_pattern (2 steps) and cooldown_pattern (1 step).
                    for step_idx, pattern in enumerate((
                        DecayMixtureLoader.stable_pattern,
                        DecayMixtureLoader.stable_pattern,
                        DecayMixtureLoader.cooldown_pattern,
                    )):
                        mix_full.set_pattern(pattern)
                        mix_split.set_pattern(pattern)
                        opt_full.zero_grad(set_to_none=True)
                        opt_split.zero_grad(set_to_none=True)
                        loss_full = torch.zeros((), dtype=torch.float32)
                        loss_split = torch.zeros((), dtype=torch.float32)
                        p_full = []
                        p_split = []

                        for _ in range(grad_accum):
                            p_full.append(
                                accumulate_logical_microbatch(
                                    model_full,
                                    mix_full,
                                    loss_full,
                                    physical_micro_batch=logical_mb,
                                    grad_accum=grad_accum,
                                    device=torch.device("cpu"),
                                    dtype=torch.float32,
                                    scaler=scaler_full,
                                    vocab_size=cfg.vocab_size,
                                    requested_p=requested_p,
                                    sampled_builder=builder_full,
                                )
                            )
                            p_split.append(
                                accumulate_logical_microbatch(
                                    model_split,
                                    mix_split,
                                    loss_split,
                                    physical_micro_batch=physical_mb,
                                    grad_accum=grad_accum,
                                    device=torch.device("cpu"),
                                    dtype=torch.float32,
                                    scaler=scaler_split,
                                    vocab_size=cfg.vocab_size,
                                    requested_p=requested_p,
                                    sampled_builder=builder_split,
                                )
                            )

                        # Candidate counts, loss, gradients, loader state, and candidate builder state must match.
                        self.assertEqual(p_full, p_split)
                        self.assertAlmostEqual(
                            float(loss_full.item()),
                            float(loss_split.item()),
                            places=5,
                            msg=f"Loss mismatch at step {step_idx} ({regime})",
                        )
                        for (na, pa), (nb, pb) in zip(
                            model_full.named_parameters(), model_split.named_parameters()
                        ):
                            self.assertEqual(na, nb)
                            self.assertIsNotNone(pa.grad)
                            self.assertIsNotNone(pb.grad)
                            diff = (pa.grad - pb.grad).abs().max().item()
                            self.assertLess(
                                diff,
                                1e-5,
                                f"Grad mismatch for {na} at step {step_idx} ({regime}): {diff}",
                            )

                        self.assertEqual(mix_full.state_dict(), mix_split.state_dict())
                        if builder_full is not None:
                            self.assertEqual(builder_full.state_dict(), builder_split.state_dict())

                        torch.nn.utils.clip_grad_norm_(model_full.parameters(), 1.0, error_if_nonfinite=True)
                        torch.nn.utils.clip_grad_norm_(model_split.parameters(), 1.0, error_if_nonfinite=True)
                        opt_full.step()
                        opt_split.step()

                        for (na, pa), (nb, pb) in zip(
                            model_full.named_parameters(), model_split.named_parameters()
                        ):
                            self.assertEqual(na, nb)
                            diff = (pa - pb).abs().max().item()
                            self.assertLess(
                                diff,
                                1e-5,
                                f"Weight mismatch for {na} after step {step_idx} ({regime}): {diff}",
                            )

                    # Every physical pass saw shape (physical_mb, seq_len) with storage_offset == 0.
                    expected_passes = 3 * grad_accum * (logical_mb // physical_mb)
                    self.assertEqual(len(seen_shapes), expected_passes)
                    self.assertTrue(all(s == (physical_mb, seq_len) for s in seen_shapes))
                    self.assertTrue(all(off == 0 for off in seen_offsets))

            # Reject non-divisible physical_micro_batch.
            bad_loader = MemmapTokenLoader(
                stream_paths["l2"], logical_mb, seq_len, torch.device("cpu"), seed=99
            )
            with self.assertRaisesRegex(ValueError, "evenly divisible"):
                accumulate_logical_microbatch(
                    base_model,
                    bad_loader,
                    torch.zeros((), dtype=torch.float32),
                    physical_micro_batch=3,
                    grad_accum=2,
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    scaler=torch.amp.GradScaler("cpu", enabled=False),
                    vocab_size=cfg.vocab_size,
                )


if __name__ == "__main__":
    unittest.main()
