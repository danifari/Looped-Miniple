"""CPU/stdlib unit tests for modal_app.py helpers and Modal launch contract."""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _install_fake_modal():
    """Install a minimal fake modal module only when modal is not installed."""
    if "modal" in sys.modules or importlib.util.find_spec("modal") is not None:
        return None

    fake = types.ModuleType("modal")

    class _FakeImage:
        @classmethod
        def debian_slim(cls, **kwargs):
            inst = cls()
            inst.calls = [("debian_slim", kwargs)]
            return inst

        def _chain(self, name, *args, **kwargs):
            nxt = _FakeImage()
            nxt.calls = [*self.calls, (name, args, kwargs)]
            return nxt

        def apt_install(self, *args, **kwargs):
            return self._chain("apt_install", *args, **kwargs)

        def run_commands(self, *args, **kwargs):
            return self._chain("run_commands", *args, **kwargs)

        def workdir(self, *args, **kwargs):
            return self._chain("workdir", *args, **kwargs)

        def env(self, *args, **kwargs):
            return self._chain("env", *args, **kwargs)

        def add_local_dir(self, *args, **kwargs):
            return self._chain("add_local_dir", *args, **kwargs)

    class _FakeVolume:
        @classmethod
        def from_name(cls, name, **kwargs):
            inst = cls()
            inst.name = name
            inst.kwargs = kwargs
            return inst

        def reload(self):
            pass

        def commit(self):
            pass

    class _FakeSecret:
        @classmethod
        def from_name(cls, name):
            return ("secret", name)

    class _FakeRetries:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeApp:
        def __init__(self, name):
            self.name = name

        def function(self, **kwargs):
            def _dec(fn):
                fn._modal_kwargs = kwargs
                return fn
            return _dec

        def local_entrypoint(self):
            def _dec(fn):
                return fn
            return _dec

    fake.Image = _FakeImage
    fake.Volume = _FakeVolume
    fake.Secret = _FakeSecret
    fake.Retries = _FakeRetries
    fake.App = _FakeApp
    sys.modules["modal"] = fake
    return fake


def _import_modal_app():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    installed_fake = _install_fake_modal()
    try:
        if "modal_app" in sys.modules:
            mod = importlib.reload(sys.modules["modal_app"])
        else:
            mod = importlib.import_module("modal_app")
        return mod, installed_fake
    except Exception:
        if installed_fake is not None:
            sys.modules.pop("modal", None)
            sys.modules.pop("modal_app", None)
        raise


class ModalAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod, cls._fake = _import_modal_app()

    @classmethod
    def tearDownClass(cls):
        if cls._fake is not None:
            sys.modules.pop("modal_app", None)
            sys.modules.pop("modal", None)

    def test_validate_run_name(self):
        self.assertEqual(self.mod.validate_run_name("looped_miniple_3b"), "looped_miniple_3b")
        self.assertEqual(self.mod.validate_run_name("run-01.seed1337"), "run-01.seed1337")
        for bad in ("", " ", "../escape", "a/b", ".hidden", ".."):
            with self.assertRaises(ValueError):
                self.mod.validate_run_name(bad)

    def test_validate_gpu_spec(self):
        for ok in ("L4", "A10G", "L40S", "A100-40GB", "A100-80GB", "H100"):
            self.assertEqual(self.mod.validate_gpu_spec(ok), ok)
        for bad in ("", "T4", "t4:1", "V100", "P100"):
            with self.assertRaises(ValueError):
                self.mod.validate_gpu_spec(bad)

    def test_resolve_resume_checkpoint_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "my_run"
            out_dir.mkdir()

            # Fresh run
            self.assertEqual(
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=True, resume_checkpoint=None
                ),
                ("fresh", None),
            )

            # Existing metrics without latest.pt:
            # - auto_resume=True restarts cleanly after archiving pre-checkpoint logs
            # - auto_resume=False refuses overwrite
            # - status=="complete" refuses overwrite even with auto_resume=True
            (out_dir / "metrics.jsonl").write_text("{}\n")
            (out_dir / "status").write_text("training\n")
            self.assertEqual(
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=True, resume_checkpoint=None
                ),
                ("restart_pre_checkpoint", None),
            )
            with self.assertRaises(RuntimeError):
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=False, resume_checkpoint=None
                )
            (out_dir / "status").write_text("complete\n")
            with self.assertRaises(RuntimeError):
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=True, resume_checkpoint=None
                )
            (out_dir / "status").write_text("training\n")
            archived = self.mod.archive_pre_checkpoint_logs(out_dir, stamp="20261204T200000Z")
            self.assertEqual([p.name for p in archived], ["metrics.preempted_20261204T200000Z.jsonl"])
            self.assertFalse((out_dir / "metrics.jsonl").exists())
            (out_dir / "metrics.jsonl").write_text("{}\n")

            # latest.pt triggers auto-resume when enabled, refuses when disabled
            latest = out_dir / "latest.pt"
            latest.write_bytes(b"ckpt")
            self.assertEqual(
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=True, resume_checkpoint=None
                ),
                ("resume", latest),
            )
            with self.assertRaises(RuntimeError):
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=False, resume_checkpoint=None
                )

            # Manual relative resume checkpoint inside out_dir
            branch = out_dir / "mix_start.pt"
            branch.write_bytes(b"branch")
            self.assertEqual(
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=False, resume_checkpoint="mix_start.pt"
                ),
                ("resume", branch),
            )

            # Pilot completion guard
            pilot = out_dir / "pilot_step_50.pt"
            pilot.write_bytes(b"pilot")
            self.assertEqual(
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=50, auto_resume=True, resume_checkpoint=None
                ),
                ("already_complete", pilot),
            )

            # Full 3B completion guard
            final = out_dir / "final_l3_mix.pt"
            final.write_bytes(b"final")
            self.assertEqual(
                self.mod.resolve_resume_checkpoint(
                    out_dir, max_steps=None, auto_resume=True, resume_checkpoint=None
                ),
                ("already_complete", final),
            )

    def test_build_train_command_matches_looped_defaults(self):
        cmd = self.mod.build_train_command(
            python_bin="python3",
            data_dir=Path("/tmp/ultrafineweb_3b"),
            out_dir=Path("/vol/runs/test_run"),
            stage1_tokens=2_100_000_000,
            decay_tokens=900_000_000,
            mix_start_tokens=1_500_000_000,
            warmup_tokens=73_728_000,
            lr=6e-4,
            muon_lr=6e-4,
            grad_clip=1.0,
            micro_batch=20,
            physical_micro_batch=10,
            grad_accum=4,
            seq_len=2048,
            prelude_layers=2,
            core_layers=12,
            tail_layers=4,
            num_loops=2,
            anchor_init_alpha=0.1,
            core_post_norm_init=0.15,
            core_checkpoint_mode="none",
            attn="flash",
            loss_backend="liger",
            dtype="bf16",
            sampled_softmax="pr360",
            full_softmax_at_decay=True,
            compile_model=True,
            compile_mode="max-autotune-no-cudagraphs",
            log_interval=10,
            diag_interval=250,
            eval_interval=250,
            eval_sequences=128,
            eval_loop_ablation=True,
            save_interval=500,
            seed=1337,
            max_steps=50,
            resume_path=Path("/vol/runs/test_run/latest.pt"),
        )
        self.assertEqual(cmd[:3], ["python3", "-u", "train.py"])
        pairs = {
            "--data-dir": "/tmp/ultrafineweb_3b",
            "--out-dir": "/vol/runs/test_run",
            "--micro-batch": "20",
            "--physical-micro-batch": "10",
            "--grad-accum": "4",
            "--seq-len": "2048",
            "--prelude-layers": "2",
            "--core-layers": "12",
            "--tail-layers": "4",
            "--num-loops": "2",
            "--attn": "flash",
            "--loss-backend": "liger",
            "--dtype": "bf16",
            "--sampled-softmax": "pr360",
            "--compile-mode": "max-autotune-no-cudagraphs",
            "--save-interval": "500",
            "--seed": "1337",
            "--max-steps": "50",
            "--resume": "/vol/runs/test_run/latest.pt",
        }
        for flag, expected in pairs.items():
            idx = cmd.index(flag)
            self.assertEqual(cmd[idx + 1], expected, flag)
        self.assertIn("--compile", cmd)
        self.assertIn("--full-softmax-at-decay", cmd)
        self.assertIn("--eval-loop-ablation", cmd)

    def test_should_commit_for_line(self):
        self.assertTrue(
            self.mod.should_commit_for_line(
                "saved recovery checkpoint: /vol/runs/r/latest.pt (step 500)\n"
            )
        )
        self.assertTrue(
            self.mod.should_commit_for_line(
                "saved data-mixture branch checkpoint: /vol/runs/r/mix_start.pt"
            )
        )
        self.assertTrue(
            self.mod.should_commit_for_line("saved /vol/runs/r/final_l3_mix.pt")
        )
        self.assertFalse(
            self.mod.should_commit_for_line("step     10/18310 | stable-L2 | loss 9.1234")
        )

    def test_ignore_patterns_preserve_frozen_validation_bin(self):
        # baselines/validation/val_l2.bin must NOT be excluded from the Modal container.
        self.assertNotIn("*.bin", self.mod.IGNORE_PATTERNS)
        self.assertIn("data", self.mod.IGNORE_PATTERNS)
        self.assertIn("runs", self.mod.IGNORE_PATTERNS)
        self.assertIn("*.pt", self.mod.IGNORE_PATTERNS)

    def test_volumes_use_v2_when_stubbed(self):
        if self._fake is not None:
            for vol in (self.mod.data_vol, self.mod.runs_vol, self.mod.cache_vol):
                self.assertEqual(vol.kwargs.get("version"), 2)
                self.assertTrue(vol.kwargs.get("create_if_missing"))

    def test_build_train_command_parses_with_real_train_parser(self):
        tree = ast.parse((ROOT / "train.py").read_text(), "train.py")
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "parse_args"
        )
        ns = {"argparse": argparse, "Path": Path}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "train.py", "exec"), ns)

        cmd = self.mod.build_train_command(
            python_bin="python3",
            data_dir=Path("/tmp/ultrafineweb_3b"),
            out_dir=Path("/vol/runs/test_run"),
            stage1_tokens=2_100_000_000,
            decay_tokens=900_000_000,
            mix_start_tokens=1_500_000_000,
            warmup_tokens=73_728_000,
            lr=6e-4,
            muon_lr=6e-4,
            grad_clip=1.0,
            micro_batch=20,
            physical_micro_batch=10,
            grad_accum=4,
            seq_len=2048,
            prelude_layers=2,
            core_layers=12,
            tail_layers=4,
            num_loops=2,
            anchor_init_alpha=0.1,
            core_post_norm_init=0.15,
            core_checkpoint_mode="none",
            attn="flash",
            loss_backend="liger",
            dtype="bf16",
            sampled_softmax="pr360",
            full_softmax_at_decay=True,
            compile_model=True,
            compile_mode="max-autotune-no-cudagraphs",
            log_interval=10,
            diag_interval=250,
            eval_interval=250,
            eval_sequences=128,
            eval_loop_ablation=True,
            save_interval=500,
            seed=1337,
            max_steps=50,
            resume_path=Path("/vol/runs/test_run/latest.pt"),
        )
        old_argv = sys.argv
        try:
            sys.argv = ["train.py", *cmd[3:]]
            parsed = ns["parse_args"]()
        finally:
            sys.argv = old_argv

        self.assertEqual(parsed.data_dir, Path("/tmp/ultrafineweb_3b"))
        self.assertEqual(parsed.out_dir, Path("/vol/runs/test_run"))
        self.assertEqual(parsed.micro_batch, 20)
        self.assertEqual(parsed.physical_micro_batch, 10)
        self.assertEqual(parsed.grad_accum, 4)
        self.assertEqual(parsed.prelude_layers, 2)
        self.assertEqual(parsed.core_layers, 12)
        self.assertEqual(parsed.tail_layers, 4)
        self.assertEqual(parsed.num_loops, 2)
        self.assertEqual(parsed.warmup_tokens, 73_728_000)
        self.assertEqual(parsed.muon_lr, 6e-4)
        self.assertEqual(parsed.save_interval, 500)
        self.assertEqual(parsed.max_steps, 50)
        self.assertTrue(parsed.compile)
        self.assertTrue(parsed.eval_loop_ablation)
        self.assertEqual(parsed.resume, Path("/vol/runs/test_run/latest.pt"))


if __name__ == "__main__":
    unittest.main()
