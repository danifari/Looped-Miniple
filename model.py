from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from attention_sinks import (
    FLASH_ATTN_AVAILABLE as _FLASH_ATTN_AVAILABLE,
    cached_attention_with_sink,
    flash_attention_with_sink,
    sdpa_attention_with_sink,
    sdpa_cached_attention_with_sink,
)

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    _LIGER_AVAILABLE = True
except Exception:
    LigerFusedLinearCrossEntropyLoss = None
    _LIGER_AVAILABLE = False


@dataclass
class MiniPLEConfig:
    """Configuration for Looped MiniPLE (Middle-Cycle topology, 146,544,016 unique params)."""

    architecture_version: int = 2
    config_version: str = "miniple_looped_v1"
    vocab_size: int = 32_768
    max_seq_len: int = 2_048

    n_layers: int = 18
    d_model: int = 640
    d_ff: int = 3_072

    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    local_window: int = 256
    attention_pattern: str = "GGLLLGLLLGLLLGLLLG"
    global_nope: bool = True  # Local layers keep RoPE; global layers omit it.

    # Middle-Cycle looped topology: Prelude GG (0-1) -> Core LLLGx3 (2-13) x R=2 -> Tail LLLG (14-17).
    prelude_layers: int = 2
    core_layers: int = 12
    tail_layers: int = 4
    num_loops: int = 2
    anchor_init_alpha: float = 0.1
    core_post_norm_init: float = 0.15
    # Selective checkpointing mode: "none" | "core_pass0" | "core_only" | "all"
    core_checkpoint_mode: str = "core_only"

    # Gemma-4-inspired per-layer token memory.
    ple_dim: int = 64

    dropout: float = 0.0
    rope_base: float = 10_000.0
    rms_eps: float = 1e-6

    # auto: FlashAttention-2 on compatible CUDA, else PyTorch SDPA
    # flash: require FlashAttention-2
    # sdpa: force PyTorch SDPA
    attn_backend: str = "auto"

    # auto: Liger on CUDA when installed; otherwise PyTorch's memory-efficient
    # linear CE (when LinearCrossEntropyOptions is available); otherwise chunked PyTorch.
    # torch: require the memory-efficient PyTorch linear CE API.
    # liger: require Liger Kernel
    # chunked: portable chunked logits + CE
    loss_backend: str = "auto"
    ce_chunk_size: int = 2048

    gradient_checkpointing: bool = False

    @property
    def n_effective_layers(self) -> int:
        return self.prelude_layers + self.core_layers * self.num_loops + self.tail_layers

    def effective_layers(self, num_loops_override: Optional[int] = None) -> int:
        loops = self.num_loops if num_loops_override is None else num_loops_override
        if loops < 1:
            raise ValueError("num_loops_override must be >= 1")
        if self.core_layers == 0 and loops != 1:
            raise ValueError("num_loops_override must be 1 when core_layers == 0")
        return self.prelude_layers + self.core_layers * loops + self.tail_layers

    def effective_attention_pattern(self, num_loops_override: Optional[int] = None) -> str:
        loops = self.num_loops if num_loops_override is None else num_loops_override
        if loops < 1:
            raise ValueError("num_loops_override must be >= 1")
        prelude = self.attention_pattern[: self.prelude_layers]
        core = self.attention_pattern[self.prelude_layers : self.prelude_layers + self.core_layers]
        tail = self.attention_pattern[self.prelude_layers + self.core_layers :]
        return prelude + core * loops + tail

    @classmethod
    def from_checkpoint(cls, config: dict) -> "MiniPLEConfig":
        if config.get("architecture_version") != 2 or config.get("config_version") != "miniple_looped_v1":
            raise ValueError(
                "Checkpoint architecture is incompatible with Looped MiniPLE "
                "(expected architecture_version=2 and config_version='miniple_looped_v1', "
                f"got architecture_version={config.get('architecture_version')!r}, "
                f"config_version={config.get('config_version')!r}). "
                "Use the source snapshot recorded for that checkpoint."
            )
        try:
            cfg = cls(**config)
        except TypeError as exc:
            raise ValueError(f"Incompatible Looped MiniPLE checkpoint config fields: {exc}") from exc
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.architecture_version != 2:
            raise ValueError("architecture_version must be 2")
        if self.config_version != "miniple_looped_v1":
            raise ValueError("config_version must be 'miniple_looped_v1'")
        for name in ("vocab_size", "max_seq_len", "n_layers", "d_model", "d_ff",
                     "n_heads", "n_kv_heads", "head_dim", "local_window",
                     "ple_dim", "ce_chunk_size", "num_loops"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("prelude_layers", "core_layers", "tail_layers"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.prelude_layers + self.core_layers + self.tail_layers != self.n_layers:
            raise ValueError(
                "prelude_layers + core_layers + tail_layers must equal n_layers "
                f"({self.prelude_layers} + {self.core_layers} + {self.tail_layers} != {self.n_layers})"
            )
        if self.core_layers == 0 and self.num_loops != 1:
            raise ValueError("num_loops must be 1 when core_layers == 0")
        if not math.isfinite(self.anchor_init_alpha):
            raise ValueError("anchor_init_alpha must be finite")
        if not math.isfinite(self.core_post_norm_init) or self.core_post_norm_init <= 0:
            raise ValueError("core_post_norm_init must be finite and positive")
        if self.core_checkpoint_mode not in {"none", "core_pass0", "core_only", "all"}:
            raise ValueError("core_checkpoint_mode must be one of: none, core_pass0, core_only, all")
        if self.n_heads * self.head_dim > self.d_model:
            raise ValueError("attention inner width must not exceed d_model in this repo")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if len(self.attention_pattern) != self.n_layers or set(self.attention_pattern) - {"L", "G"}:
            raise ValueError("attention_pattern must contain one L or G per layer")
        if not isinstance(self.global_nope, bool):
            raise ValueError("global_nope must be a boolean")
        if self.attn_backend not in {"auto", "flash", "sdpa"}:
            raise ValueError("attn_backend must be one of: auto, flash, sdpa")
        if self.loss_backend not in {"auto", "torch", "liger", "chunked"}:
            raise ValueError("loss_backend must be one of: auto, torch, liger, chunked")


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cache. Input layout is [B, T, H, D]."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0):
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        cos = self.cos[:t].to(device=x.device, dtype=x.dtype)[None, :, None, :]
        sin = self.sin[:t].to(device=x.device, dtype=x.dtype)[None, :, None, :]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        y_even = x_even * cos - x_odd * sin
        y_odd = x_even * sin + x_odd * cos
        return torch.stack((y_even, y_odd), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, cfg: MiniPLEConfig, is_local: bool, use_pre_norm: bool = True):
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        self.kv_repeat = cfg.n_heads // cfg.n_kv_heads

        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps) if use_pre_norm else None
        self.q_width = cfg.n_heads * cfg.head_dim
        self.kv_width = cfg.n_kv_heads * cfg.head_dim
        self.qkv_proj = nn.Linear(
            cfg.d_model,
            self.q_width + 2 * self.kv_width,
            bias=False,
        )

        # QK-Norm applies to every layer; RoPE is optional on global layers.
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_eps)
        self.rope = (
            RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
            if is_local or not cfg.global_nope else None
        )
        self.sink_logits = nn.Parameter(torch.zeros(cfg.n_heads))

        self.out_proj = nn.Linear(self.q_width, cfg.d_model, bias=False)

    def _use_flash(self, x: torch.Tensor) -> bool:
        if self.cfg.attn_backend == "sdpa":
            return False
        if self.cfg.attn_backend == "flash":
            if not _FLASH_ATTN_AVAILABLE:
                raise RuntimeError(
                    "attn_backend='flash' requested but flash-attn is not installed"
                )
            if not x.is_cuda:
                raise RuntimeError("FlashAttention-2 requires CUDA in this repo")
            if x.dtype not in {torch.float16, torch.bfloat16}:
                raise RuntimeError("FlashAttention-2 requires BF16/FP16 autocast")
            return True
        return (_FLASH_ATTN_AVAILABLE and x.is_cuda
                and x.dtype in {torch.float16, torch.bfloat16})

    def forward(self, x: torch.Tensor, local_mask: Optional[torch.Tensor],
                kv_cache=None, cache_lengths=None) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.norm(x) if self.norm is not None else x

        # FlashAttention native layout: [B, T, H, D].
        qkv = self.qkv_proj(h)
        q, k, v = qkv.split(
            (self.q_width, self.kv_width, self.kv_width), dim=-1
        )
        q = q.view(b, t, self.cfg.n_heads, self.cfg.head_dim)
        k = k.view(b, t, self.cfg.n_kv_heads, self.cfg.head_dim)
        v = v.view(b, t, self.cfg.n_kv_heads, self.cfg.head_dim)

        # Older RMSNorm implementations can promote activations with FP32 weights.
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        if kv_cache is not None:
            window_left = self.cfg.local_window - 1 if self.is_local else -1
            rotary_cos = self.rope.cos if self.rope is not None else None
            rotary_sin = self.rope.sin if self.rope is not None else None
            if self._use_flash(q):
                out = cached_attention_with_sink(
                    q, k, v, kv_cache[0], kv_cache[1], cache_lengths, self.sink_logits,
                    window_left=window_left,
                    rotary_cos=rotary_cos,
                    rotary_sin=rotary_sin,
                )
            else:
                out = sdpa_cached_attention_with_sink(
                    q, k, v, kv_cache[0], kv_cache[1], cache_lengths, self.sink_logits,
                    window_left=window_left,
                    rotary_cos=rotary_cos,
                    rotary_sin=rotary_sin,
                )
            return self.out_proj(out.reshape(b, t, self.q_width))

        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        if self._use_flash(q):
            # FlashAttention supports GQA without physically duplicating K/V heads.
            window = (self.cfg.local_window - 1, 0) if self.is_local else (-1, -1)
            dropout_p = self.cfg.dropout if self.training else 0.0
            out = flash_attention_with_sink(q, k, v, self.sink_logits, dropout_p, window[0])
            out = out.reshape(b, t, self.q_width)
        else:
            # Portable SDPA fallback. K/V expansion is less memory-efficient than the
            # FlashAttention path but works on CUDA, MPS, and CPU backends.
            q_sdpa = q.transpose(1, 2)  # [B, Hq, T, D]
            k_sdpa = k.transpose(1, 2).repeat_interleave(self.kv_repeat, dim=1)
            v_sdpa = v.transpose(1, 2).repeat_interleave(self.kv_repeat, dim=1)

            if self.is_local and local_mask is None:
                raise RuntimeError("local attention requires local_mask on SDPA fallback")
            out = sdpa_attention_with_sink(
                q_sdpa, k_sdpa, v_sdpa, self.sink_logits,
                mask=local_mask if self.is_local else None,
                dropout_p=self.cfg.dropout if self.training else 0.0,
            )
            out = out.transpose(1, 2).contiguous().view(b, t, self.q_width)

        return self.out_proj(out)


class ReLU2MLP(nn.Module):
    def __init__(self, cfg: MiniPLEConfig, use_pre_norm: bool = True):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps) if use_pre_norm else None
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) if self.norm is not None else x
        h = self.fc1(h)
        h = F.relu(h).square()
        return self.fc2(h)


class PLEInjection(nn.Module):
    """Gemma-4-inspired gated injection of a layer-specific token embedding."""

    def __init__(self, cfg: MiniPLEConfig):
        super().__init__()
        self.ple_norm = nn.RMSNorm(cfg.ple_dim, eps=cfg.rms_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.ple_dim, bias=False)
        self.out_proj = nn.Linear(cfg.ple_dim, cfg.d_model, bias=False)
        self.out_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)

    def forward(self, x: torch.Tensor, ple: torch.Tensor) -> torch.Tensor:
        ple = self.ple_norm(ple)
        gate = F.gelu(self.gate(x), approximate="tanh")
        update = self.out_proj(gate * ple)
        return self.out_norm(update)


class AnchorInjection(nn.Module):
    """Anti-shock anchor injection between recurrent Core passes (r=0 -> r=1)."""

    def __init__(self, d_model: int, init_alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.norm_s = nn.RMSNorm(d_model, eps=eps)
        self.norm_e = nn.RMSNorm(d_model, eps=eps)
        self.alpha = nn.Parameter(torch.full((d_model,), init_alpha))

    def forward(self, s1: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # Compute RMSNorm reductions and fusion in FP32, then cast back to stream dtype (BF16).
        s_norm = self.norm_s(s1).float()
        e_norm = self.norm_e(e).float()
        return (s_norm + self.alpha.float() * e_norm).to(s1.dtype)


class MiniPLEBlock(nn.Module):
    def __init__(self, cfg: MiniPLEConfig, is_local: bool, is_core: bool = False):
        super().__init__()
        self.is_core = is_core
        self.attn = GQAAttention(cfg, is_local=is_local, use_pre_norm=not is_core)
        self.mlp = ReLU2MLP(cfg, use_pre_norm=not is_core)
        self.ple = PLEInjection(cfg)
        if is_core:
            # Sandwich RMSNorm (Variant A) with separate iteration-specific gamma^(r) scales.
            self.attn_pre_norms = nn.ModuleList(
                [nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps) for _ in range(cfg.num_loops)]
            )
            self.attn_post_norms = nn.ModuleList(
                [nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps) for _ in range(cfg.num_loops)]
            )
            self.mlp_pre_norms = nn.ModuleList(
                [nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps) for _ in range(cfg.num_loops)]
            )
            self.mlp_post_norms = nn.ModuleList(
                [nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps) for _ in range(cfg.num_loops)]
            )
        else:
            self.attn_pre_norms = None
            self.attn_post_norms = None
            self.mlp_pre_norms = None
            self.mlp_post_norms = None

    def forward(
        self,
        x: torch.Tensor,
        ple: torch.Tensor,
        local_mask: Optional[torch.Tensor],
        loop_idx: int = 0,
        kv_cache=None,
        cache_lengths=None,
    ) -> torch.Tensor:
        if self.is_core:
            attn_out = self.attn(
                self.attn_pre_norms[loop_idx](x), local_mask, kv_cache, cache_lengths
            )
            x = x + self.attn_post_norms[loop_idx](attn_out).to(x.dtype)

            mlp_out = self.mlp(self.mlp_pre_norms[loop_idx](x))
            x = x + self.mlp_post_norms[loop_idx](mlp_out).to(x.dtype)
        else:
            x = x + self.attn(x, local_mask, kv_cache, cache_lengths).to(x.dtype)
            x = x + self.mlp(x).to(x.dtype)
        x = x + self.ple(x, ple).to(x.dtype)
        return x


class MiniPLE(nn.Module):
    """
    Looped MiniPLE causal LM (146,544,016 unique parameters, L_eff=30 with Middle-Cycle).

    Topology (18 unique blocks):
      - Prelude (0..1): GG, unchanged baseline Pre-RMSNorm & zero-init residual projections
      - Core (2..13): LLLGx3 executed R=2 times with shared weights, Sandwich RMSNorm
        (Variant A) with separate per-loop gamma^(0)/gamma^(1), and Anti-Shock Anchor Injection
      - Tail (14..17): LLLG, unchanged baseline Pre-RMSNorm & zero-init residual projections
    Unrolled sequence: GG | LLLGx3 (r=0) | LLLGx3 (r=1) | LLLG = GG (LLLG)x7 (30 effective layers).
    """

    def __init__(self, cfg: Optional[MiniPLEConfig] = None):
        super().__init__()
        cfg = MiniPLEConfig() if cfg is None else cfg
        cfg.validate()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # One packed lookup gives every token a distinct PLE vector per unique block.
        self.ple_embedding = nn.Embedding(cfg.vocab_size, cfg.n_layers * cfg.ple_dim)
        self.ple_context_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.ple_context_proj = nn.Linear(
            cfg.d_model, cfg.n_layers * cfg.ple_dim, bias=False
        )

        prelude_end = cfg.prelude_layers
        core_end = prelude_end + cfg.core_layers
        self.blocks = nn.ModuleList(
            [
                MiniPLEBlock(
                    cfg,
                    is_local=(kind == "L"),
                    is_core=(prelude_end <= idx < core_end),
                )
                for idx, kind in enumerate(cfg.attention_pattern)
            ]
        )
        self.anchor_injection = (
            AnchorInjection(cfg.d_model, init_alpha=cfg.anchor_init_alpha, eps=cfg.rms_eps)
            if cfg.core_layers > 0 and cfg.num_loops > 1
            else None
        )
        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)

        # Shared local-causal mask for the portable SDPA fallback only.
        idx = torch.arange(cfg.max_seq_len)
        i = idx[:, None]
        j = idx[None, :]
        local_mask = (j <= i) & ((i - j) < cfg.local_window)
        self.register_buffer("local_mask", local_mask, persistent=False)

        self._liger_ce = (
            LigerFusedLinearCrossEntropyLoss() if _LIGER_AVAILABLE else None
        )

        self.apply(self._init_weights)
        self._init_residual_and_core_parameters()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_residual_and_core_parameters(self) -> None:
        # Prelude & Tail preserve baseline zero-init residual projections.
        # Core blocks replace zero-init with scaled Gaussian (0.02 / sqrt(2 * L_eff))
        # to avoid RMSNorm gradient explosion at zero, paired with LayerScale-like
        # gamma_post^(r) = core_post_norm_init (default 0.15) and gamma_pre^(r) = 1.0.
        sigma_core = 0.02 / math.sqrt(2.0 * self.cfg.n_effective_layers)
        for block in self.blocks:
            if block.is_core:
                nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=sigma_core)
                nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=sigma_core)
                for norm in block.attn_pre_norms:
                    nn.init.ones_(norm.weight)
                for norm in block.mlp_pre_norms:
                    nn.init.ones_(norm.weight)
                for norm in block.attn_post_norms:
                    nn.init.constant_(norm.weight, self.cfg.core_post_norm_init)
                for norm in block.mlp_post_norms:
                    nn.init.constant_(norm.weight, self.cfg.core_post_norm_init)
            else:
                nn.init.zeros_(block.attn.out_proj.weight)
                nn.init.zeros_(block.mlp.fc2.weight)
        if self.anchor_injection is not None:
            nn.init.ones_(self.anchor_injection.norm_s.weight)
            nn.init.ones_(self.anchor_injection.norm_e.weight)
            nn.init.constant_(self.anchor_injection.alpha, self.cfg.anchor_init_alpha)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_active_parameters(self, num_loops_override: Optional[int] = None) -> int:
        """Count parameters executed per forward pass, including Core weight reuse."""
        loops = self.cfg.num_loops if num_loops_override is None else num_loops_override
        if loops < 1:
            raise ValueError("num_loops_override must be >= 1")
        total = (
            self.token_embedding.weight.numel()
            + self.ple_embedding.weight.numel()
            + self.ple_context_norm.weight.numel()
            + self.ple_context_proj.weight.numel()
            + self.final_norm.weight.numel()
        )
        if self.anchor_injection is not None and loops > 1:
            total += sum(p.numel() for p in self.anchor_injection.parameters())
        for block in self.blocks:
            if block.is_core:
                shared_params = (
                    sum(p.numel() for p in block.attn.parameters())
                    + sum(p.numel() for p in block.mlp.parameters())
                    + sum(p.numel() for p in block.ple.parameters())
                )
                per_pass_norms = 4 * self.cfg.d_model
                total += loops * (shared_params + per_pass_norms)
            else:
                total += sum(p.numel() for p in block.parameters())
        return total

    def parameter_summary(self, num_loops_override: Optional[int] = None) -> dict[str, int]:
        loops = self.cfg.num_loops if num_loops_override is None else num_loops_override
        prelude_end = self.cfg.prelude_layers
        core_end = prelude_end + self.cfg.core_layers
        unique_total = self.num_parameters()
        active_total = self.num_active_parameters(loops)
        return {
            "unique_parameters": unique_total,
            "trainable_parameters": unique_total,
            "active_parameters_per_forward": active_total,
            "reused_core_parameters_per_forward": active_total - unique_total,
            "prelude_parameters": sum(
                p.numel() for b in self.blocks[:prelude_end] for p in b.parameters()
            ),
            "core_unique_parameters": sum(
                p.numel() for b in self.blocks[prelude_end:core_end] for p in b.parameters()
            ),
            "tail_parameters": sum(
                p.numel() for b in self.blocks[core_end:] for p in b.parameters()
            ),
            "anchor_parameters": (
                sum(p.numel() for p in self.anchor_injection.parameters())
                if self.anchor_injection is not None else 0
            ),
            "n_unique_blocks": self.cfg.n_layers,
            "n_effective_layers": self.cfg.effective_layers(loops),
            "num_loops": loops,
        }

    def allocate_kv_cache(
        self,
        batch_size: int,
        num_loops_override: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """Allocate per-effective-layer KV cache slots (30 slots for default R=2)."""
        weight = self.token_embedding.weight
        device = weight.device if device is None else device
        dtype = weight.dtype if dtype is None else dtype
        n_slots = self.cfg.effective_layers(num_loops_override)
        shape = (batch_size, self.cfg.max_seq_len, self.cfg.n_kv_heads, self.cfg.head_dim)
        cache = [
            (
                torch.empty(shape, device=device, dtype=dtype),
                torch.empty(shape, device=device, dtype=dtype),
            )
            for _ in range(n_slots)
        ]
        lengths = torch.zeros(batch_size, device=device, dtype=torch.int32)
        return cache, lengths

    def alpha_stats(self) -> dict[str, float]:
        if self.anchor_injection is None:
            return {}
        a = self.anchor_injection.alpha.detach().float()
        return {
            "alpha_mean": float(a.mean().item()),
            "alpha_std": float(a.std(unbiased=False).item()),
            "alpha_min": float(a.min().item()),
            "alpha_max": float(a.max().item()),
            "alpha_abs_max": float(a.abs().max().item()),
        }

    @torch.no_grad()
    def component_grad_norms(self) -> dict[str, float]:
        prelude_end = self.cfg.prelude_layers
        core_end = prelude_end + self.cfg.core_layers
        regions = {
            "grad_norm_prelude": [
                p.grad for b in self.blocks[:prelude_end] for p in b.parameters() if p.grad is not None
            ],
            "grad_norm_core": [
                p.grad for b in self.blocks[prelude_end:core_end] for p in b.parameters() if p.grad is not None
            ],
            "grad_norm_tail": [
                p.grad for b in self.blocks[core_end:] for p in b.parameters() if p.grad is not None
            ],
        }
        if self.anchor_injection is not None:
            regions["grad_norm_anchor"] = [
                p.grad for p in self.anchor_injection.parameters() if p.grad is not None
            ]
        result: dict[str, float] = {}
        for key, grads in regions.items():
            if not grads:
                result[key] = 0.0
            else:
                sq = sum(g.detach().float().square().sum() for g in grads)
                result[key] = float(sq.sqrt().item())
        return result

    def _summarize_loop_stats(self, s_hist: list[torch.Tensor]) -> dict[str, float]:
        stats: dict[str, float] = {}
        if len(s_hist) >= 2:
            s1 = s_hist[0].float()
            s2 = s_hist[1].float()
            stats["loop_cos_s1_s2"] = float(
                F.cosine_similarity(s1, s2, dim=-1).mean().item()
            )
            s1_norm = float(s1.norm().item())
            s2_norm = float(s2.norm().item())
            stats["loop_norm_ratio_s2_s1"] = s2_norm / max(s1_norm, 1e-12)
            stats["loop_s1_rms"] = float(s1.square().mean().sqrt().item())
            stats["loop_s2_rms"] = float(s2.square().mean().sqrt().item())
            for r_idx in range(2, len(s_hist)):
                prev = s_hist[r_idx - 1].float()
                curr = s_hist[r_idx].float()
                stats[f"loop_cos_s{r_idx}_s{r_idx + 1}"] = float(
                    F.cosine_similarity(prev, curr, dim=-1).mean().item()
                )
                stats[f"loop_norm_ratio_s{r_idx + 1}_s{r_idx}"] = (
                    float(curr.norm().item()) / max(float(prev.norm().item()), 1e-12)
                )
        stats.update(self.alpha_stats())
        return stats

    def _should_checkpoint_core(self, r: int, block_idx: int) -> bool:
        del block_idx
        if self.cfg.gradient_checkpointing or self.cfg.core_checkpoint_mode == "all":
            return True
        if self.cfg.core_checkpoint_mode == "core_only":
            return True
        if self.cfg.core_checkpoint_mode == "core_pass0":
            return r == 0
        return False

    def _should_checkpoint_outer(self) -> bool:
        return self.cfg.gradient_checkpointing or self.cfg.core_checkpoint_mode == "all"

    def _run_block(
        self,
        block: MiniPLEBlock,
        x: torch.Tensor,
        layer_ple: torch.Tensor,
        mask: torch.Tensor,
        loop_idx: int = 0,
        kv_cache=None,
        kv_idx: int = 0,
        cache_lengths=None,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        if use_ckpt and self.training and kv_cache is None:
            # Keep checkpoint arguments pure tensors for torch.compile compatibility,
            # and always use use_reentrant=False for shared Core modules in Full BPTT.
            if loop_idx == 0:
                return checkpoint(block, x, layer_ple, mask, use_reentrant=False)

            def _ckpt_loop_block(
                h: torch.Tensor, p: torch.Tensor, m: torch.Tensor
            ) -> torch.Tensor:
                return block(h, p, m, loop_idx=loop_idx)

            return checkpoint(_ckpt_loop_block, x, layer_ple, mask, use_reentrant=False)
        slot = kv_cache[kv_idx] if kv_cache is not None else None
        return block(
            x,
            layer_ple,
            mask,
            loop_idx=loop_idx,
            kv_cache=slot,
            cache_lengths=cache_lengths,
        )

    @staticmethod
    def _cast_embedding_activation(x: torch.Tensor) -> torch.Tensor:
        # nn.Embedding is not autocast to BF16/FP16. Without this explicit cast,
        # the residual stream stays FP32 after every residual add, wasting VRAM and
        # throughput on consumer GPUs while the linear layers run in low precision.
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            target_dtype = torch.get_autocast_dtype(device_type)
            if target_dtype in {torch.float16, torch.bfloat16}:
                return x.to(dtype=target_dtype)
        return x

    def _build_ple(self, input_ids: torch.Tensor, token_emb: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        static = self.ple_embedding(input_ids).to(dtype=token_emb.dtype).view(
            b, t, self.cfg.n_layers, self.cfg.ple_dim
        )
        contextual = self.ple_context_proj(self.ple_context_norm(token_emb)).view(
            b, t, self.cfg.n_layers, self.cfg.ple_dim
        )
        return (static + contextual) * (1.0 / math.sqrt(2.0))

    def _decoder(
        self,
        input_ids: torch.Tensor,
        kv_cache=None,
        cache_lengths=None,
        num_loops_override: Optional[int] = None,
        return_loop_stats: bool = False,
    ):
        _, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}"
            )

        R = self.cfg.num_loops if num_loops_override is None else num_loops_override
        if R < 1:
            raise ValueError("num_loops_override must be >= 1")
        if self.cfg.core_layers == 0 and R != 1:
            raise ValueError("num_loops_override must be 1 when core_layers == 0")
        if R > 1 and self.anchor_injection is None:
            raise ValueError("Running R > 1 requires a model initialized with num_loops > 1")

        expected_kv_slots = self.cfg.effective_layers(R)
        if kv_cache is not None and len(kv_cache) != expected_kv_slots:
            raise ValueError(
                f"KV cache slot count mismatch: expected {expected_kv_slots} slots "
                f"(prelude={self.cfg.prelude_layers} + core={self.cfg.core_layers} * R={R} + "
                f"tail={self.cfg.tail_layers}), got {len(kv_cache)}"
            )

        token_emb = self._cast_embedding_activation(self.token_embedding(input_ids))
        x = token_emb * math.sqrt(self.cfg.d_model)
        # Split once so backward assembles layer gradients together.
        layer_ples = self._build_ple(input_ids, token_emb).unbind(dim=2)
        mask = self.local_mask[:t, :t]

        prelude_end = self.cfg.prelude_layers
        core_end = prelude_end + self.cfg.core_layers
        n_layers = self.cfg.n_layers
        use_outer_ckpt = self._should_checkpoint_outer()
        kv_idx = 0

        # 1. Prelude (blocks 0..1)
        for i in range(0, prelude_end):
            x = self._run_block(
                self.blocks[i], x, layer_ples[i], mask,
                loop_idx=0, kv_cache=kv_cache, kv_idx=kv_idx,
                cache_lengths=cache_lengths, use_ckpt=use_outer_ckpt,
            )
            kv_idx += 1

        e = x  # Contextualized anchor from Prelude

        # 2. Recurrent Core (blocks 2..13) executed R times (static unroll for torch.compile)
        s_hist = []
        if self.cfg.core_layers > 0:
            for r in range(R):
                if r > 0:
                    x = self.anchor_injection(x, e)
                # Extrapolation R > num_loops reuses the last trained loop's RMSNorm scales.
                r_eff = min(r, self.cfg.num_loops - 1)
                for i in range(prelude_end, core_end):
                    use_ckpt = self._should_checkpoint_core(r, i)
                    x = self._run_block(
                        self.blocks[i], x, layer_ples[i], mask,
                        loop_idx=r_eff, kv_cache=kv_cache, kv_idx=kv_idx,
                        cache_lengths=cache_lengths, use_ckpt=use_ckpt,
                    )
                    kv_idx += 1
                if return_loop_stats:
                    s_hist.append(x.detach())

        # 3. Tail / Coda (blocks 14..17)
        for i in range(core_end, n_layers):
            x = self._run_block(
                self.blocks[i], x, layer_ples[i], mask,
                loop_idx=0, kv_cache=kv_cache, kv_idx=kv_idx,
                cache_lengths=cache_lengths, use_ckpt=use_outer_ckpt,
            )
            kv_idx += 1

        hidden = self.final_norm(x).to(x.dtype)
        if cache_lengths is not None:
            cache_lengths.add_(t)

        if return_loop_stats:
            return hidden, self._summarize_loop_stats(s_hist)
        return hidden

    def forward_cached(
        self,
        input_ids: torch.Tensor,
        kv_cache,
        cache_lengths,
        num_loops_override: Optional[int] = None,
    ) -> torch.Tensor:
        """Append tokens to the inference cache and project only the final position.

        Use inference.KVGenerator to allocate caches and enforce context bounds.
        """
        hidden = self._decoder(
            input_ids, kv_cache, cache_lengths, num_loops_override=num_loops_override
        )
        return F.linear(hidden[:, -1], self.token_embedding.weight)

    @staticmethod
    def _chunked_linear_cross_entropy(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        """Bound logits memory in both forward and backward.

        Ordinary chunking retains every chunk's log-softmax output for backward.
        Checkpoint only this small loss region to release those outputs; fused
        linear CE backends avoid this recomputation and are preferred on CUDA.
        """
        # Cast once outside checkpoint regions. Autocast's weight cache can hold
        # a cast made under no_grad by a fused loss, changing the saved tensors
        # between forward and checkpoint recomputation on older CUDA runtimes.
        if torch.is_autocast_enabled(hidden.device.type):
            dtype = torch.get_autocast_dtype(hidden.device.type)
            hidden = hidden.to(dtype)
            weight = weight.to(dtype)

        def chunk_loss(h, w, y):
            return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        n = hidden.size(0)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
                part = checkpoint(
                    chunk_loss, hidden[start:end], weight, targets[start:end],
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                part = chunk_loss(hidden[start:end], weight, targets[start:end])
            total = total + part
        return total / n

    @staticmethod
    def _torch_memory_efficient_ce_available() -> bool:
        # Feature-detect linear_cross_entropy. Its default options=None
        # is the reference path and can materialize full logits; passing an explicit
        # LinearCrossEntropyOptions object selects the chunked/memory-efficient path.
        return hasattr(F, "linear_cross_entropy") and hasattr(
            nn, "LinearCrossEntropyOptions"
        )

    def _linear_ce(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        backend = self.cfg.loss_backend
        weight = self.token_embedding.weight if weight is None else weight

        # On CUDA, prefer Liger in auto mode because it is designed as a fused
        # linear+CE kernel and composes cleanly with the rest of this training path.
        if backend in {"auto", "liger"} and self._liger_ce is not None and hidden.is_cuda:
            return self._liger_linear_ce(weight, hidden, targets)
        if backend == "liger":
            raise RuntimeError(
                "loss_backend='liger' requested but Liger Kernel/CUDA is unavailable"
            )

        if backend in {"auto", "torch"} and self._torch_memory_efficient_ce_available():
            options = nn.LinearCrossEntropyOptions()
            return F.linear_cross_entropy(
                hidden,
                weight,
                targets,
                options=options,
            )
        if backend == "torch":
            raise RuntimeError(
                "loss_backend='torch' requires PyTorch's memory-efficient "
                "linear_cross_entropy API (F.linear_cross_entropy + "
                "nn.LinearCrossEntropyOptions). Use --loss-backend chunked or "
                "install a sufficiently recent PyTorch."
            )

        return self._chunked_linear_cross_entropy(
            hidden,
            weight,
            targets,
            self.cfg.ce_chunk_size,
        )

    @torch.compiler.disable
    def _liger_linear_ce(self, weight, hidden, targets):
        # Liger already runs fused CUDA kernels. Keep its Python dispatch outside
        # Dynamo: some supported torch/Liger versions fail tracing that dispatch.
        return self._liger_ce(weight, hidden, targets)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        sampled_candidates: Optional[torch.Tensor] = None,
        sampled_targets: Optional[torch.Tensor] = None,
        num_loops_override: Optional[int] = None,
        return_loop_stats: bool = False,
    ):
        if return_loop_stats:
            hidden, loop_stats = self._decoder(
                input_ids,
                num_loops_override=num_loops_override,
                return_loop_stats=True,
            )
        else:
            hidden = self._decoder(
                input_ids,
                num_loops_override=num_loops_override,
                return_loop_stats=False,
            )
            loop_stats = None

        loss = None
        if targets is not None:
            flat_h = hidden.reshape(-1, self.cfg.d_model)
            if sampled_candidates is not None:
                if sampled_targets is None:
                    raise ValueError("sampled_targets is required with sampled_candidates")
                if sampled_candidates.ndim != 1:
                    raise ValueError("sampled_candidates must be a 1-D tensor")
                flat_y = sampled_targets.reshape(-1)
                if flat_y.numel() != flat_h.size(0):
                    raise ValueError("sampled_targets must have one label per hidden row")
                # Gather candidate rows from the tied input/output embedding.
                # Keep the temporary small while gradients scatter to FP32 weights.
                sampled_weight = self.token_embedding.weight.index_select(
                    0, sampled_candidates
                )
                if hidden.dtype in {torch.float16, torch.bfloat16}:
                    sampled_weight = sampled_weight.to(dtype=hidden.dtype)
                loss = self._linear_ce(flat_h, flat_y, weight=sampled_weight)
            else:
                flat_y = targets.reshape(-1)
                loss = self._linear_ce(flat_h, flat_y)
            if not return_logits:
                if return_loop_stats:
                    return {"loss": loss, "loop_stats": loop_stats}
                return loss

        logits = F.linear(hidden, self.token_embedding.weight)
        out = {"loss": loss, "logits": logits}
        if return_loop_stats:
            out["loop_stats"] = loop_stats
        return out


if __name__ == "__main__":
    model = MiniPLE()
    summary = model.parameter_summary()
    print(f"unique trainable parameters: {summary['unique_parameters']:,} ({summary['unique_parameters'] / 1e6:.3f}M)")
    print(f"active parameters/forward:   {summary['active_parameters_per_forward']:,} ({summary['active_parameters_per_forward'] / 1e6:.3f}M)")
    print(f"effective depth L_eff:       {summary['n_effective_layers']} ({model.cfg.effective_attention_pattern()})")
