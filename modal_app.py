"""Modal.com runner for Track A Looped MiniPLE (Middle-Cycle R=2).

Provides:
- Reproducible container images mirroring scripts/install.sh + requirements-eval.txt
- Persistent Modal Volumes v2 for the 3B corpus, run artifacts, and compile caches
- CPU-only corpus download and SHA256 verification (prepare_data)
- GPU environment/unit-test/kernel smoke check (smoke_check)
- Preemption-safe, auto-resuming training with local-SSD data staging and volume commits (train_looped)
- Frozen validation loss (R=2 + R=1 ablation) and zero-shot benchmarks (evaluate_run)
- Sample continuation generation (generate_sample)

See docs/MODAL.md for complete usage instructions.
"""

import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Optional

import modal

# ---------------------------------------------------------------------------
# Configuration & Modal resources
# ---------------------------------------------------------------------------

APP_NAME = os.environ.get("MINIPLE_MODAL_APP", "looped-miniple")
DATA_VOLUME_NAME = os.environ.get("MINIPLE_DATA_VOLUME", "miniple-data")
RUNS_VOLUME_NAME = os.environ.get("MINIPLE_RUNS_VOLUME", "miniple-runs")
CACHE_VOLUME_NAME = os.environ.get("MINIPLE_CACHE_VOLUME", "miniple-cache")

# Default GPU supports FlashAttention-2 + BF16 and comfortably finishes 3B well
# within Modal's 24h limit. Override via --gpu (local_entrypoint) or MODAL_GPU.
DEFAULT_GPU = os.environ.get("MODAL_GPU", "L40S")

LOCAL_ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/root/miniple"
DATA_MOUNT = "/vol/data"
RUNS_MOUNT = "/vol/runs"
CACHE_MOUNT = "/vol/cache"
CORPUS_SUBDIR = "ultrafineweb_3b"
LOCAL_STAGING_DATA_DIR = f"/tmp/{CORPUS_SUBDIR}"

FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/"
    "v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)
LM_EVAL_SPEC = (
    "lm_eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git"
    "@d6de81643928d653435c431bae19945d41d32520"
)

IGNORE_PATTERNS = [
    ".git",
    ".venv",
    "__pycache__",
    "**/__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    "data",
    "runs",
    "checkpoints",
    "presentation",
    "*.pt",
    "*.tmp",
    "*.part",
    ".DS_Store",
]

CORPUS_FILES = (
    "stage1_l2.bin",
    "decay_l2.bin",
    "decay_l3_qa.bin",
    "decay_l3_style.bin",
    "val_l2.bin",
    "tokenizer.json",
    "metadata.json",
)

UNSUPPORTED_GPU_PREFIXES = ("T4", "K80", "P100", "V100")

_OPTIONAL_HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET", "").strip()
HF_SECRETS = (
    [modal.Secret.from_name(_OPTIONAL_HF_SECRET_NAME)]
    if _OPTIONAL_HF_SECRET_NAME
    else []
)

app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True, version=2)
cache_vol = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True, version=2)

# Mirror scripts/install.sh on Linux x86_64 + Python 3.12.
# build-essential supplies gcc/g++ required by TorchInductor/Triton for --compile.
_base_train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git", "coreutils")
    .run_commands(
        "python -m pip install --upgrade pip",
        "python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128",
        (
            "python -m pip install "
            "'numpy>=1.26' 'tokenizers>=0.20' 'datasets==5.0.1' 'tqdm>=4.66' "
            "'huggingface_hub>=0.24' 'matplotlib>=3.8' "
            "packaging ninja psutil einops==0.8.2"
        ),
        "python -m pip install --no-deps liger-kernel==0.8.4",
        f"python -m pip install --no-deps '{FLASH_ATTN_WHEEL}'",
    )
    .workdir(REMOTE_ROOT)
    .env(
        {
            "PYTHONPATH": REMOTE_ROOT,
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "4",
            "TORCHINDUCTOR_COMPILE_THREADS": "4",
            "HF_HOME": f"{DATA_MOUNT}/hf_cache",
        }
    )
)

train_image = _base_train_image.add_local_dir(
    str(LOCAL_ROOT), remote_path=REMOTE_ROOT, ignore=IGNORE_PATTERNS
)

eval_image = (
    _base_train_image.run_commands(
        f"python -m pip install '{LM_EVAL_SPEC}'",
        (
            "python -c 'import torch, lm_eval; "
            'assert torch.__version__.startswith("2.8.0"), torch.__version__\''
        ),
    ).add_local_dir(str(LOCAL_ROOT), remote_path=REMOTE_ROOT, ignore=IGNORE_PATTERNS)
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without a Modal runtime)
# ---------------------------------------------------------------------------


def validate_run_name(run_name: str) -> str:
    """Validate run directory name so it stays safely inside /vol/runs."""
    cleaned = run_name.strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", cleaned):
        raise ValueError(
            f"Invalid run_name {run_name!r}: use 1-128 characters matching "
            "[A-Za-z0-9][A-Za-z0-9._-]*"
        )
    if cleaned in (".", ".."):
        raise ValueError(f"Invalid run_name {run_name!r}")
    return cleaned


def validate_gpu_spec(gpu: str) -> str:
    """Reject GPUs that lack FlashAttention-2 / native BF16 (e.g. T4)."""
    spec = gpu.strip()
    if not spec:
        raise ValueError("GPU spec cannot be empty")
    base = spec.split(":", 1)[0].upper()
    if any(base.startswith(prefix) for prefix in UNSUPPORTED_GPU_PREFIXES):
        raise ValueError(
            f"GPU {gpu!r} does not support FlashAttention-2 + native BF16 required by "
            "Looped MiniPLE. Use one of: L4, A10G, L40S, A100-40GB, A100-80GB, H100."
        )
    return spec


def resolve_resume_checkpoint(
    out_dir: Path,
    *,
    max_steps: Optional[int],
    auto_resume: bool,
    resume_checkpoint: Optional[str],
) -> tuple[str, Optional[Path]]:
    """Decide whether a run is complete, should resume, restart pre-checkpoint, or start fresh.

    Returns (status, resume_path) where status is one of:
    - "already_complete": target checkpoint already exists; do not re-run.
    - "resume": resume from returned checkpoint path.
    - "restart_pre_checkpoint": prior attempt died/preempted before saving latest.pt;
      archive prior partial logs and restart cleanly from step 0.
    - "fresh": start a fresh run from random initialization.
    """
    if max_steps is None and (out_dir / "final_l3_mix.pt").exists():
        return "already_complete", out_dir / "final_l3_mix.pt"
    if max_steps is not None and (out_dir / f"pilot_step_{max_steps}.pt").exists():
        return "already_complete", out_dir / f"pilot_step_{max_steps}.pt"

    if resume_checkpoint:
        candidate = Path(resume_checkpoint)
        if not candidate.is_absolute():
            in_run = out_dir / candidate
            in_mount = Path(RUNS_MOUNT) / candidate
            candidate = in_run if in_run.exists() else in_mount
        if not candidate.is_file():
            raise FileNotFoundError(f"Requested resume checkpoint not found: {candidate}")
        return "resume", candidate

    latest = out_dir / "latest.pt"
    if auto_resume and latest.is_file():
        return "resume", latest

    has_metrics = (out_dir / "metrics.jsonl").exists()
    if auto_resume and has_metrics and not latest.exists():
        status_path = out_dir / "status"
        status_text = status_path.read_text().strip() if status_path.is_file() else ""
        if status_text != "complete":
            return "restart_pre_checkpoint", None

    if has_metrics or latest.exists():
        raise RuntimeError(
            f"Output directory {out_dir} already contains training artifacts. "
            "Use a fresh --run-name or keep --auto-resume enabled (or pass --resume-checkpoint)."
        )
    return "fresh", None


def archive_pre_checkpoint_logs(out_dir: Path, *, stamp: Optional[str] = None) -> list[Path]:
    """Preserve logs from a pre-checkpoint preempted attempt before restarting at step 0."""
    tag = stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    archived: list[Path] = []
    for filename in ("metrics.jsonl", "train.log"):
        src = out_dir / filename
        if not src.is_file():
            continue
        stem = src.stem
        suffix = src.suffix
        dst = out_dir / f"{stem}.preempted_{tag}{suffix}"
        counter = 1
        while dst.exists():
            dst = out_dir / f"{stem}.preempted_{tag}_{counter}{suffix}"
            counter += 1
        os.replace(src, dst)
        archived.append(dst)
    return archived


def build_train_command(
    *,
    python_bin: str,
    data_dir: Path,
    out_dir: Path,
    stage1_tokens: int,
    decay_tokens: int,
    mix_start_tokens: int,
    warmup_tokens: int,
    lr: float,
    muon_lr: float,
    grad_clip: float,
    micro_batch: int,
    physical_micro_batch: int,
    grad_accum: int,
    seq_len: int,
    prelude_layers: int,
    core_layers: int,
    tail_layers: int,
    num_loops: int,
    anchor_init_alpha: float,
    core_post_norm_init: float,
    core_checkpoint_mode: str,
    attn: str,
    loss_backend: str,
    dtype: str,
    sampled_softmax: str,
    full_softmax_at_decay: bool,
    compile_model: bool,
    compile_mode: str,
    log_interval: int,
    diag_interval: int,
    eval_interval: int,
    eval_sequences: int,
    eval_loop_ablation: bool,
    save_interval: int,
    seed: int,
    max_steps: Optional[int],
    resume_path: Optional[Path],
) -> list[str]:
    """Build the exact train.py CLI command mirroring scripts/train_looped.sh."""
    cmd = [
        python_bin,
        "-u",
        "train.py",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--stage1-tokens", str(stage1_tokens),
        "--decay-tokens", str(decay_tokens),
        "--mix-start-tokens", str(mix_start_tokens),
        "--micro-batch", str(micro_batch),
        "--physical-micro-batch", str(physical_micro_batch),
        "--grad-accum", str(grad_accum),
        "--seq-len", str(seq_len),
        "--lr", str(lr),
        "--muon-lr", str(muon_lr),
        "--warmup-tokens", str(warmup_tokens),
        "--grad-clip", str(grad_clip),
        "--prelude-layers", str(prelude_layers),
        "--core-layers", str(core_layers),
        "--tail-layers", str(tail_layers),
        "--num-loops", str(num_loops),
        "--anchor-init-alpha", str(anchor_init_alpha),
        "--core-post-norm-init", str(core_post_norm_init),
        "--core-checkpoint-mode", str(core_checkpoint_mode),
        "--attn", str(attn),
        "--loss-backend", str(loss_backend),
        "--dtype", str(dtype),
        "--sampled-softmax", str(sampled_softmax),
        "--full-softmax-at-decay" if full_softmax_at_decay else "--no-full-softmax-at-decay",
        "--log-interval", str(log_interval),
        "--diag-interval", str(diag_interval),
        "--eval-interval", str(eval_interval),
        "--eval-sequences", str(eval_sequences),
        "--save-interval", str(save_interval),
        "--seed", str(seed),
    ]
    if compile_model:
        cmd.extend(["--compile", "--compile-mode", str(compile_mode)])
    if eval_loop_ablation:
        cmd.append("--eval-loop-ablation")
    if max_steps is not None:
        cmd.extend(["--max-steps", str(max_steps)])
    if resume_path is not None:
        cmd.extend(["--resume", str(resume_path)])
    return cmd


def should_commit_for_line(line: str) -> bool:
    """Detect train.py checkpoint save lines that should trigger volume.commit()."""
    stripped = line.strip()
    if not stripped.startswith("saved "):
        return False
    return ".pt" in stripped


def local_git_provenance(repo_root: Path = LOCAL_ROOT) -> tuple[str, Optional[bool]]:
    """Capture local git revision and dirty status on the caller before remote execution."""
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return rev, bool(status)
    except Exception:
        return "", None


def _slugify_gpu_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_").lower()
    return slug or "unknown_gpu"


def _run_checked(cmd: list[str], *, cwd: Optional[Path] = None, env: Optional[dict[str, str]] = None) -> None:
    print(f"[modal] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def _stage_corpus_to_local_ssd(vol_data_dir: Path, local_dir: Path) -> Path:
    """Copy the 6.02 GB packed corpus to local NVMe SSD for fast np.memmap I/O."""
    local_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    t0 = time.perf_counter()
    for name in CORPUS_FILES:
        src = vol_data_dir / name
        dst = local_dir / name
        if not src.is_file():
            raise FileNotFoundError(
                f"Missing prepared corpus file {src}. Run `modal run modal_app.py --action prepare-data` first."
            )
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            continue
        tmp = local_dir / f".{name}.copying"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        copied += 1
    elapsed = time.perf_counter() - t0
    if copied:
        print(
            f"[modal] Staged {copied} corpus files to local SSD ({local_dir}) in {elapsed:.1f}s",
            flush=True,
        )
    else:
        print(f"[modal] Reusing already-staged local SSD corpus at {local_dir}", flush=True)
    return local_dir


def _collect_hardware_provenance() -> dict[str, Any]:
    """Collect GPU, driver, and package versions inside the Modal container."""
    import flash_attn
    import torch

    info: dict[str, Any] = {
        "time_unix": time.time(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "flash_attn_version": getattr(flash_attn, "__version__", "unknown"),
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import importlib.metadata as md

        info["liger_kernel_version"] = md.version("liger-kernel")
        info["datasets_version"] = md.version("datasets")
    except Exception:
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = f"{props.major}.{props.minor}"
        info["gpu_total_memory_gib"] = round(props.total_memory / (2**30), 2)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        try:
            smi = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,uuid,driver_version,memory.total,power.limit",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip()
            info["nvidia_smi"] = smi
        except Exception:
            pass
    return info


class _PreemptionSignal(BaseException):
    """Internal exception raised on SIGTERM/SIGINT to trigger graceful checkpointing."""


def _drain_remaining_output(
    proc: subprocess.Popen[str],
    log_file,
    *,
    deadline: float,
) -> None:
    """Drain subprocess stdout until process exits or deadline expires."""
    if proc.stdout is None:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            pass
        return

    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            events = sel.select(timeout=min(0.5, remaining))
            if events:
                line = proc.stdout.readline()
                if not line:
                    break
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()
            elif proc.poll() is not None:
                # Process exited; drain any buffered tail non-blockingly
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    log_file.flush()
                break
    finally:
        sel.close()


# ---------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------


@app.function(
    image=train_image,
    gpu=DEFAULT_GPU,
    cpu=4.0,
    memory=16384,
    timeout=900,
    single_use_containers=True,
)
def smoke_check(run_unit_tests: bool = True) -> dict[str, Any]:
    """Verify GPU, FlashAttention-2, Liger, compiler, starter checks, and 1 CUDA step."""
    import flash_attn
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    import torch

    os.chdir(REMOTE_ROOT)
    assert torch.cuda.is_available(), "CUDA GPU is not available"
    props = torch.cuda.get_device_properties(0)
    assert props.major >= 8, (
        f"GPU {torch.cuda.get_device_name(0)} (sm_{props.major}{props.minor}) "
        "does not support FlashAttention-2 + native BF16; use L4/A10G/L40S/A100/H100."
    )
    assert LigerFusedLinearCrossEntropyLoss is not None

    hw = _collect_hardware_provenance()
    print(f"[modal] Hardware provenance: {json.dumps(hw, indent=2)}", flush=True)
    _run_checked(["gcc", "--version"])
    _run_checked([sys.executable, "scripts/check_starter.py"])
    _run_checked([sys.executable, "scripts/verify_artifacts.py", "--checkpoints", "none"])
    if run_unit_tests:
        _run_checked([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])

    # Tiny 1-step CUDA forward + backward sanity check with FlashAttention-2 + Liger + BF16
    from model import MiniPLE, MiniPLEConfig
    from muon import MuonAdamW

    cfg = MiniPLEConfig(
        attn_backend="flash",
        loss_backend="liger",
        core_checkpoint_mode="none",
    )
    cfg.validate()
    device = torch.device("cuda")
    model = MiniPLE(cfg).to(device)
    opt = MuonAdamW(
        model, lr=6e-4, muon_lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95), compile_ns=False
    )
    x = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = model(x, y)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    summary = model.parameter_summary()
    peak_gib = torch.cuda.max_memory_allocated() / (2**30)
    print(
        f"[modal] CUDA FlashAttn+Liger smoke OK: loss={float(loss):.4f}, "
        f"unique_params={summary['unique_parameters']:,}, "
        f"active_params={summary['active_parameters_per_forward']:,}, "
        f"peak_vram={peak_gib:.2f} GiB",
        flush=True,
    )
    return {
        "hardware": hw,
        "smoke_loss": float(loss),
        "parameter_summary": summary,
        "peak_vram_gib": round(peak_gib, 3),
        "flash_attn_version": flash_attn.__version__,
    }


@app.function(
    image=train_image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    volumes={DATA_MOUNT: data_vol},
    single_use_containers=True,
)
def prepare_data(force: bool = False) -> dict[str, Any]:
    """Download and SHA256-verify the exact 3B prepared corpus on CPU (no GPU cost)."""
    os.chdir(REMOTE_ROOT)
    data_vol.reload()

    vol_data_dir = Path(DATA_MOUNT) / CORPUS_SUBDIR
    sha_manifest = Path(REMOTE_ROOT) / "baselines/3b/data.sha256"
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    if not force and (vol_data_dir / "metadata.json").is_file():
        print(f"[modal] Found existing corpus at {vol_data_dir}; verifying...", flush=True)
        try:
            _run_checked(
                [sys.executable, "-u", "train.py", "--data-dir", str(vol_data_dir), "--validate-data-only"],
                env=cpu_env,
            )
            _run_checked(["sha256sum", "--check", str(sha_manifest)], cwd=vol_data_dir)
            print("[modal] Existing 3B corpus on Volume passed all checks.", flush=True)
            return {"status": "already_verified", "data_dir": str(vol_data_dir)}
        except subprocess.CalledProcessError:
            print("[modal] Existing corpus failed verification; re-downloading cleanly...", flush=True)

    # Download & extract on fast local ephemeral SSD (avoids network-FS overhead and hardlink edge cases).
    local_tmp = Path("/tmp/miniple_download_3b")
    if local_tmp.exists():
        shutil.rmtree(local_tmp)
    _run_checked([sys.executable, "-u", "scripts/download_data.py", "--data-dir", str(local_tmp)])
    _run_checked(
        [sys.executable, "-u", "train.py", "--data-dir", str(local_tmp), "--validate-data-only"],
        env=cpu_env,
    )
    _run_checked(["sha256sum", "--check", str(sha_manifest)], cwd=local_tmp)

    # Copy verified files to the persistent Volume with metadata.json last.
    staging = Path(DATA_MOUNT) / f".{CORPUS_SUBDIR}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    for name in [f for f in CORPUS_FILES if f != "metadata.json"] + ["metadata.json"]:
        print(f"[modal] Copying {name} to persistent Volume...", flush=True)
        shutil.copyfile(local_tmp / name, staging / name)

    if vol_data_dir.exists():
        shutil.rmtree(vol_data_dir)
    os.replace(staging, vol_data_dir)

    _run_checked(["sha256sum", "--check", str(sha_manifest)], cwd=vol_data_dir)
    data_vol.commit()
    shutil.rmtree(local_tmp, ignore_errors=True)
    print(f"[modal] Verified 3B corpus committed to Volume: {vol_data_dir}", flush=True)
    return {"status": "downloaded_and_verified", "data_dir": str(vol_data_dir)}


@app.function(
    image=train_image,
    gpu=DEFAULT_GPU,
    cpu=6.0,
    memory=24576,
    timeout=86400,
    single_use_containers=True,
    retries=modal.Retries(max_retries=3, initial_delay=5.0, backoff_coefficient=1.0),
    volumes={DATA_MOUNT: data_vol, RUNS_MOUNT: runs_vol, CACHE_MOUNT: cache_vol},
)
def train_looped(
    run_name: str = "looped_miniple_3b",
    stage1_tokens: int = 2_100_000_000,
    decay_tokens: int = 900_000_000,
    mix_start_tokens: int = 1_500_000_000,
    warmup_tokens: int = 73_728_000,
    lr: float = 6e-4,
    muon_lr: float = 6e-4,
    grad_clip: float = 1.0,
    micro_batch: int = 20,
    physical_micro_batch: int = 10,
    grad_accum: int = 4,
    seq_len: int = 2048,
    prelude_layers: int = 2,
    core_layers: int = 12,
    tail_layers: int = 4,
    num_loops: int = 2,
    anchor_init_alpha: float = 0.1,
    core_post_norm_init: float = 0.15,
    core_checkpoint_mode: str = "none",
    attn: str = "flash",
    loss_backend: str = "liger",
    dtype: str = "bf16",
    sampled_softmax: str = "pr360",
    full_softmax_at_decay: bool = True,
    compile_model: bool = True,
    compile_mode: str = "max-autotune-no-cudagraphs",
    log_interval: int = 10,
    diag_interval: int = 250,
    eval_interval: int = 250,
    eval_sequences: int = 128,
    eval_loop_ablation: bool = True,
    save_interval: int = 250,
    seed: int = 1337,
    max_steps: Optional[int] = None,
    auto_resume: bool = True,
    resume_checkpoint: Optional[str] = None,
    stage_data_to_local_ssd: bool = True,
    cold_compile_cache: bool = False,
    git_revision: str = "",
    git_dirty: Optional[bool] = None,
) -> dict[str, Any]:
    """Train Looped MiniPLE on Modal with auto-resume, local-SSD staging, and graceful preemption."""
    import torch

    os.chdir(REMOTE_ROOT)
    run_name = validate_run_name(run_name)

    data_vol.reload()
    runs_vol.reload()
    cache_vol.reload()

    vol_data_dir = Path(DATA_MOUNT) / CORPUS_SUBDIR
    if not (vol_data_dir / "metadata.json").is_file():
        raise FileNotFoundError(
            f"Prepared 3B corpus not found at {vol_data_dir}. "
            "Run `modal run modal_app.py --action prepare-data` first."
        )

    out_dir = Path(RUNS_MOUNT) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    state, resume_path = resolve_resume_checkpoint(
        out_dir,
        max_steps=max_steps,
        auto_resume=auto_resume,
        resume_checkpoint=resume_checkpoint,
    )
    if state == "already_complete":
        print(f"[modal] Run already completed ({resume_path}); skipping.", flush=True)
        return {"status": "already_complete", "run_name": run_name, "checkpoint": str(resume_path)}

    if state == "restart_pre_checkpoint":
        archived = archive_pre_checkpoint_logs(out_dir)
        archived_names = ", ".join(p.name for p in archived) or "none"
        print(
            "[modal] Prior attempt was interrupted before saving latest.pt; "
            f"preserved interrupted logs ({archived_names}) and restarting cleanly from step 0.",
            flush=True,
        )
        runs_vol.commit()

    assert torch.cuda.is_available(), "CUDA GPU is required for training"
    props = torch.cuda.get_device_properties(0)
    if attn == "flash" and props.major < 8:
        raise RuntimeError(
            f"GPU {torch.cuda.get_device_name(0)} (sm_{props.major}{props.minor}) "
            "does not support FlashAttention-2 + BF16. Use L4, A10G, L40S, A100, or H100."
        )

    # Stage 6.02 GB corpus to local NVMe SSD for low-latency np.memmap reads.
    if stage_data_to_local_ssd:
        data_dir = _stage_corpus_to_local_ssd(vol_data_dir, Path(LOCAL_STAGING_DATA_DIR))
    else:
        data_dir = vol_data_dir

    # CPU preflight validation matching scripts/train_looped.sh.
    (out_dir / "status").write_text("validating_data\n")
    _run_checked(
        [sys.executable, "-u", "train.py", "--data-dir", str(data_dir), "--validate-data-only"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )

    # Per-GPU compile cache (isolated by GPU architecture slug; optionally cold).
    gpu_slug = _slugify_gpu_name(torch.cuda.get_device_name(0))
    if cold_compile_cache:
        inductor_cache = Path("/tmp/compile_cache/inductor")
        triton_cache = Path("/tmp/compile_cache/triton")
        shutil.rmtree("/tmp/compile_cache", ignore_errors=True)
    else:
        inductor_cache = Path(CACHE_MOUNT) / "inductor" / gpu_slug
        triton_cache = Path(CACHE_MOUNT) / "triton" / gpu_slug
    inductor_cache.mkdir(parents=True, exist_ok=True)
    triton_cache.mkdir(parents=True, exist_ok=True)

    train_env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        TORCHINDUCTOR_COMPILE_THREADS="4",
        TORCHINDUCTOR_CACHE_DIR=str(inductor_cache),
        TORCHINDUCTOR_FX_GRAPH_CACHE="1",
        TRITON_CACHE_DIR=str(triton_cache),
    )

    cmd = build_train_command(
        python_bin=sys.executable,
        data_dir=data_dir,
        out_dir=out_dir,
        stage1_tokens=stage1_tokens,
        decay_tokens=decay_tokens,
        mix_start_tokens=mix_start_tokens,
        warmup_tokens=warmup_tokens,
        lr=lr,
        muon_lr=muon_lr,
        grad_clip=grad_clip,
        micro_batch=micro_batch,
        physical_micro_batch=physical_micro_batch,
        grad_accum=grad_accum,
        seq_len=seq_len,
        prelude_layers=prelude_layers,
        core_layers=core_layers,
        tail_layers=tail_layers,
        num_loops=num_loops,
        anchor_init_alpha=anchor_init_alpha,
        core_post_norm_init=core_post_norm_init,
        core_checkpoint_mode=core_checkpoint_mode,
        attn=attn,
        loss_backend=loss_backend,
        dtype=dtype,
        sampled_softmax=sampled_softmax,
        full_softmax_at_decay=full_softmax_at_decay,
        compile_model=compile_model,
        compile_mode=compile_mode,
        log_interval=log_interval,
        diag_interval=diag_interval,
        eval_interval=eval_interval,
        eval_sequences=eval_sequences,
        eval_loop_ablation=eval_loop_ablation,
        save_interval=save_interval,
        seed=seed,
        max_steps=max_steps,
        resume_path=resume_path,
    )

    # Save software/hardware provenance required by docs/PROTOCOL.md.
    env_txt = out_dir / "environment.txt"
    if not env_txt.exists():
        freeze_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        env_txt.write_text(freeze_out)

    hw = _collect_hardware_provenance()
    segment_record = {
        **hw,
        "run_name": run_name,
        "git_revision": git_revision,
        "git_dirty": git_dirty,
        "resume_mode": state,
        "resumed_from": str(resume_path) if resume_path else None,
        "stage_data_to_local_ssd": stage_data_to_local_ssd,
        "compile_cache_mode": "cold" if cold_compile_cache else f"persistent:{gpu_slug}",
        "command": cmd,
    }
    with (out_dir / "hardware_segments.jsonl").open("a") as f:
        f.write(json.dumps(segment_record) + "\n")

    (out_dir / "status").write_text("training\n")
    runs_vol.commit()

    print(f"[modal] Starting train.py ({state}): {' '.join(cmd)}", flush=True)

    # Trap SIGTERM as _PreemptionSignal so both Modal SIGINT and SIGTERM enter the
    # same graceful-checkpoint shutdown handler.
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum, _frame):
        raise _PreemptionSignal("SIGTERM")

    signal.signal(signal.SIGTERM, _on_sigterm)

    proc = subprocess.Popen(
        cmd,
        cwd=REMOTE_ROOT,
        env=train_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,  # Isolate child from container SIGINT so we forward SIGTERM cleanly
    )
    assert proc.stdout is not None

    interrupted = False
    cache_committed = False
    log_path = out_dir / "train.log"

    try:
        with log_path.open("a", buffering=1) as log_file:
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    if should_commit_for_line(line):
                        log_file.flush()
                        runs_vol.commit()
                        if not cold_compile_cache:
                            cache_vol.commit()
                        print("[modal] Committed checkpoint to Modal Volume.", flush=True)
                    elif not cache_committed and not cold_compile_cache and line.startswith("step "):
                        cache_vol.commit()
                        cache_committed = True
            except BaseException as exc:
                # Catches KeyboardInterrupt, _PreemptionSignal, and modal.exception.InputCancellation
                # (which inherits from BaseException, not Exception).
                interrupted = True
                print(
                    f"\n[modal] Caught {type(exc).__name__}; forwarding SIGTERM to train.py "
                    "for graceful recovery checkpoint (24s budget)...",
                    flush=True,
                )
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                _drain_remaining_output(proc, log_file, deadline=time.monotonic() + 24.0)
                if proc.poll() is None:
                    print("[modal] train.py did not exit within grace window; killing.", flush=True)
                    proc.kill()
                    proc.wait(timeout=2.0)
                log_file.flush()
                (out_dir / "status").write_text("interrupted (resumable)\n")
                runs_vol.commit()
                if not cold_compile_cache:
                    cache_vol.commit()
                raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    returncode = proc.wait()
    if returncode == 0:
        (out_dir / "status").write_text("complete\n")
        runs_vol.commit()
        if not cold_compile_cache:
            cache_vol.commit()
        final_ckpt = (
            out_dir / f"pilot_step_{max_steps}.pt"
            if max_steps is not None
            else out_dir / "final_l3_mix.pt"
        )
        print(f"[modal] Training complete and committed: {final_ckpt}", flush=True)
        return {
            "status": "complete",
            "run_name": run_name,
            "checkpoint": str(final_ckpt),
            "gpu": hw.get("gpu_name"),
        }

    if returncode == 143 and not interrupted:
        (out_dir / "status").write_text("interrupted (resumable)\n")
        runs_vol.commit()
        if not cold_compile_cache:
            cache_vol.commit()
        raise RuntimeError(
            "train.py exited gracefully on SIGTERM after saving latest.pt; retry will resume."
        )

    (out_dir / "status").write_text(f"failed (exit {returncode})\n")
    runs_vol.commit()
    raise RuntimeError(f"train.py failed with exit code {returncode}")


@app.function(
    image=eval_image,
    gpu=DEFAULT_GPU,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    single_use_containers=True,
    secrets=HF_SECRETS,
    volumes={DATA_MOUNT: data_vol, RUNS_MOUNT: runs_vol},
)
def evaluate_run(
    run_name: str = "looped_miniple_3b",
    checkpoint_name: str = "final_l3_mix.pt",
    loss_batch_size: int = 20,
    eval_batch_size: int = 8,
    run_loop_ablation: bool = True,
    run_benchmarks: bool = True,
    benchmark_limit: Optional[int] = None,
    num_loops_override: Optional[int] = None,
) -> dict[str, Any]:
    """Run frozen validation loss (R=configured + R=1 ablation, or custom R override) and zero-shot benchmarks."""
    os.chdir(REMOTE_ROOT)
    run_name = validate_run_name(run_name)
    if num_loops_override is not None and num_loops_override < 1:
        raise ValueError("num_loops_override must be >= 1")
    data_vol.reload()
    runs_vol.reload()

    out_dir = Path(RUNS_MOUNT) / run_name
    ckpt_path = out_dir / checkpoint_name
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found on Volume: {ckpt_path}")

    stem = Path(checkpoint_name).stem
    ckpt_suffix = "" if checkpoint_name == "final_l3_mix.pt" else f"_{stem}"
    loop_suffix = "" if num_loops_override is None else f"_r{num_loops_override}"
    suffix = f"{ckpt_suffix}{loop_suffix}"

    val_out = out_dir / f"validation{suffix}.json"
    val_cmd = [
        sys.executable,
        "-u",
        "scripts/evaluate_loss.py",
        "--checkpoint", str(ckpt_path),
        "--data-dir", "baselines/validation",
        "--batch-size", str(loss_batch_size),
        "--loop-diagnostics",
        "--out", str(val_out),
    ]
    if num_loops_override is not None:
        val_cmd.extend(["--num-loops-override", str(num_loops_override)])
    _run_checked(val_cmd)
    results: dict[str, Any] = {"validation": json.loads(val_out.read_text())}

    if (
        num_loops_override is None
        and run_loop_ablation
        and results["validation"].get("num_loops_configured", 1) >= 2
    ):
        val_r1_out = out_dir / f"validation{ckpt_suffix}_r1.json"
        _run_checked(
            [
                sys.executable,
                "-u",
                "scripts/evaluate_loss.py",
                "--checkpoint", str(ckpt_path),
                "--data-dir", "baselines/validation",
                "--batch-size", str(loss_batch_size),
                "--num-loops-override", "1",
                "--out", str(val_r1_out),
            ]
        )
        results["validation_r1"] = json.loads(val_r1_out.read_text())

    if run_benchmarks:
        eval_out = out_dir / f"evaluation{suffix}.json"
        eval_cmd = [
            sys.executable,
            "-u",
            "scripts/evaluate.py",
            "--checkpoint", str(ckpt_path),
            "--data-dir", "baselines/validation",
            "--batch-size", str(eval_batch_size),
            "--out", str(eval_out),
        ]
        if num_loops_override is not None:
            eval_cmd.extend(["--num-loops-override", str(num_loops_override)])
        if benchmark_limit is not None:
            eval_cmd.extend(["--limit", str(benchmark_limit)])
        _run_checked(eval_cmd)
        results["evaluation"] = json.loads(eval_out.read_text())

    runs_vol.commit()
    data_vol.commit()
    return results


@app.function(
    image=train_image,
    gpu=DEFAULT_GPU,
    cpu=4.0,
    memory=16384,
    timeout=600,
    single_use_containers=True,
    volumes={RUNS_MOUNT: runs_vol},
)
def generate_sample(
    run_name: str = "looped_miniple_3b",
    checkpoint_name: str = "final_l3_mix.pt",
    prompt: str = "The most important discovery was",
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 1337,
    num_loops_override: Optional[int] = None,
) -> str:
    """Generate a continuation from a saved checkpoint on Modal."""
    os.chdir(REMOTE_ROOT)
    run_name = validate_run_name(run_name)
    runs_vol.reload()

    ckpt_path = Path(RUNS_MOUNT) / run_name / checkpoint_name
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found on Volume: {ckpt_path}")

    cmd = [
        sys.executable,
        "-u",
        "scripts/generate.py",
        "--checkpoint", str(ckpt_path),
        "--data-dir", "baselines/validation",
        "--prompt", prompt,
        "--max-new-tokens", str(max_new_tokens),
        "--temperature", str(temperature),
        "--top-p", str(top_p),
        "--top-k", str(top_k),
        "--seed", str(seed),
    ]
    if num_loops_override is not None:
        cmd.extend(["--num-loops-override", str(num_loops_override)])
    print(f"[modal] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=REMOTE_ROOT, capture_output=True, text=True, check=True)
    print(proc.stdout, flush=True)
    return proc.stdout


# ---------------------------------------------------------------------------
# Unified CLI entrypoint (supports dynamic --gpu selection via with_options)
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    action: str = "smoke",
    gpu: str = DEFAULT_GPU,
    run_name: str = "looped_miniple_3b",
    max_steps: Optional[int] = None,
    physical_micro_batch: int = 10,
    core_checkpoint_mode: str = "none",
    save_interval: int = 250,
    lr: float = 6e-4,
    muon_lr: float = 8e-4,
    warmup_tokens: int = 10_000_000,
    num_loops: int = 2,
    seed: int = 1337,
    compile_model: bool = True,
    auto_resume: bool = True,
    resume_checkpoint: Optional[str] = None,
    cold_compile_cache: bool = False,
    checkpoint_name: str = "final_l3_mix.pt",
    loss_batch_size: int = 20,
    eval_batch_size: int = 8,
    run_benchmarks: bool = True,
    benchmark_limit: Optional[int] = None,
    prompt: str = "The most important discovery was",
    max_new_tokens: int = 128,
    num_loops_override: Optional[int] = None,
    force_download: bool = False,
    spawn: bool = False,
):
    """Run Looped MiniPLE workflows on Modal.

    Actions:
      smoke         Verify Modal GPU, FlashAttn, Liger, starter checks & unit tests
      prepare-data  Download & verify the 3B corpus on CPU into Modal Volume
      train         Train Looped MiniPLE (use --max-steps N for a pilot; full 3B if omitted)
      eval          Run frozen validation loss (R=2 & R=1) + 4 zero-shot benchmarks
      generate      Generate text continuation from a saved checkpoint
    """
    action_key = action.strip().lower()
    if action_key == "prepare-data":
        if spawn:
            call = prepare_data.spawn(force=force_download)
            print(f"[modal] Spawned prepare_data: {call.object_id}")
        else:
            res = prepare_data.remote(force=force_download)
            print(json.dumps(res, indent=2))
        return

    gpu = validate_gpu_spec(gpu)

    if action_key == "smoke":
        fn = smoke_check.with_options(gpu=gpu)
        res = fn.remote()
        print(json.dumps(res, indent=2))
        return

    if action_key == "train":
        run_name = validate_run_name(run_name)
        git_rev, git_dirty = local_git_provenance()
        fn = train_looped.with_options(gpu=gpu)
        kwargs = dict(
            run_name=run_name,
            physical_micro_batch=physical_micro_batch,
            core_checkpoint_mode=core_checkpoint_mode,
            save_interval=save_interval,
            lr=lr,
            muon_lr=muon_lr,
            warmup_tokens=warmup_tokens,
            num_loops=num_loops,
            seed=seed,
            max_steps=max_steps,
            compile_model=compile_model,
            auto_resume=auto_resume,
            resume_checkpoint=resume_checkpoint,
            cold_compile_cache=cold_compile_cache,
            git_revision=git_rev,
            git_dirty=git_dirty,
        )
        print(
            f"[modal] Launching train_looped on GPU={gpu}, run_name={run_name}, "
            f"physical_micro_batch={physical_micro_batch}, max_steps={max_steps}, "
            f"git_rev={git_rev[:10] if git_rev else 'unknown'} (dirty={git_dirty})",
            flush=True,
        )
        if spawn:
            call = fn.spawn(**kwargs)
            print(f"[modal] Spawned train_looped in background: {call.object_id}")
            print(
                "[modal] Safe to close this terminal (ensure you launched with `modal run --detach`). "
                f"Follow logs in the Modal dashboard or run: modal app logs {APP_NAME}"
            )
        else:
            print(
                "[modal] Streaming live logs via .remote(). Keep this terminal open; "
                "to run in the background and close the terminal safely, pass BOTH "
                "`modal run --detach` AND `--spawn`.",
                flush=True,
            )
            res = fn.remote(**kwargs)
            print(json.dumps(res, indent=2))
        return

    if action_key == "eval":
        run_name = validate_run_name(run_name)
        fn = evaluate_run.with_options(gpu=gpu)
        kwargs = dict(
            run_name=run_name,
            checkpoint_name=checkpoint_name,
            loss_batch_size=loss_batch_size,
            eval_batch_size=eval_batch_size,
            run_benchmarks=run_benchmarks,
            benchmark_limit=benchmark_limit,
            num_loops_override=num_loops_override,
        )
        if spawn:
            call = fn.spawn(**kwargs)
            print(f"[modal] Spawned evaluate_run in background: {call.object_id}")
            print(
                "[modal] Safe to close this terminal (ensure you launched with `modal run --detach`). "
                f"Follow logs in the Modal dashboard or run: modal app logs {APP_NAME}"
            )
        else:
            res = fn.remote(**kwargs)
            print(json.dumps(res, indent=2))
        return

    if action_key == "generate":
        run_name = validate_run_name(run_name)
        fn = generate_sample.with_options(gpu=gpu)
        fn.remote(
            run_name=run_name,
            checkpoint_name=checkpoint_name,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            seed=seed,
            num_loops_override=num_loops_override,
        )
        return

    raise ValueError(
        f"Unknown --action {action!r}. Expected one of: smoke, prepare-data, train, eval, generate."
    )
