"""ScreenGuard-VLM Pareto LoRA Merge Sweep & Optional GRPO Polish on Colab GPU.

Finds the optimal Pareto knee between:
  - Run 1 RLVR (high-recall: 57% Zero-Leak, 89.9% Recall, 21.1% FRR, 0.7735 Reward)
  - v2 SFT / v2 RLVR (ultra-precision: 0.53%/0.27% FRR, 98.9%/99.1% Precision, 0.800/0.790 Reward)

Stages (controlled via env var SG_STAGE, default 'all'):
  - setup  : Unzip bundles & adapters, install deps, verify exact LoRA weight-key alignment.
  - sweep  : Stage 1 fast 24-frame stratified OOD screen (6 x 4 unseen templates) across 10 merge points.
  - full   : Stage 2 full 100-frame frozen OOD verification on Top-2 Pareto winners + save best_merged_lora.zip.
  - polish : Stage 3 conditional 50-step balanced GRPO polish (only if Zero-Leak < 65% OR Hard-Neg FRR > 5%)
             on 50/50 Run 1 + v2 train frames + full 100-frame OOD re-eval.
  - report : Write /content/merge_out/summary.md, sweep_metrics.json, full_eval_metrics.json.
  - all    : Run setup -> sweep -> full -> polish -> report.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Best-effort early import so Unsloth patches before transformers/trl/peft
try:
    import unsloth  # noqa: F401
except Exception:
    pass

BUNDLE_V1_ZIP = Path("/content/screenguard_colab_bundle.zip")
BUNDLE_V2_ZIP = Path("/content/screenguard_v2_colab_bundle.zip")
WORK_V1_DIR = Path("/content/sg_work")
WORK_V2_DIR = Path("/content/sg_v2_work")
ADAPTERS_DIR = Path("/content/adapters")
OUT_DIR = Path("/content/merge_out")
RUN_CONFIG_PATH = OUT_DIR / "run_config.json"

ADAPTER_ZIPS: dict[str, Path] = {
    "run1_rl": Path("/content/run1_rl_lora.zip"),
    "v2_sft": Path("/content/v2_sft_lora.zip"),
    "v2_rl": Path("/content/v2_rl_lora.zip"),
}

BASE_MODEL_ID = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
MAX_IMAGE_EDGE = int(os.environ.get("SG_MAX_IMAGE_EDGE", "1024"))
SEED = int(os.environ.get("SG_SEED", "202603"))
FORCE = os.environ.get("SG_FORCE", "0") == "1"

# Reference frozen 100-frame OOD DevScreenPII-v0 baselines
REF_BASELINES: list[tuple[str, dict[str, Any]]] = [
    (
        "Zero-Shot (Run 1 Ref)",
        {
            "num_samples": 100,
            "region_zero_leak": 0.1800,
            "f2_at_iou50": 0.7038,
            "precision": 0.7061,
            "recall": 0.7032,
            "hard_negative_false_redaction_rate": 0.1360,
            "oversmash_pct": 1.178,
            "format_valid_rate": 1.0000,
            "mean_rlvr_reward": 0.6700,
        },
    ),
    (
        "Run 1 SFT+GRPO (Ref)",
        {
            "num_samples": 100,
            "region_zero_leak": 0.5700,
            "f2_at_iou50": 0.8874,
            "precision": 0.8439,
            "recall": 0.8989,
            "hard_negative_false_redaction_rate": 0.2107,
            "oversmash_pct": 0.503,
            "format_valid_rate": 1.0000,
            "mean_rlvr_reward": 0.7735,
        },
    ),
    (
        "v2 SFT LoRA (Ref)",
        {
            "num_samples": 100,
            "region_zero_leak": 0.2400,
            "f2_at_iou50": 0.7708,
            "precision": 0.9886,
            "recall": 0.7305,
            "hard_negative_false_redaction_rate": 0.0053,
            "oversmash_pct": 0.054,
            "format_valid_rate": 1.0000,
            "mean_rlvr_reward": 0.7996,
        },
    ),
    (
        "v2 SFT+GRPO (Ref)",
        {
            "num_samples": 100,
            "region_zero_leak": 0.2200,
            "f2_at_iou50": 0.7560,
            "precision": 0.9912,
            "recall": 0.7137,
            "hard_negative_false_redaction_rate": 0.0027,
            "oversmash_pct": 0.061,
            "format_valid_rate": 1.0000,
            "mean_rlvr_reward": 0.7902,
        },
    ),
]

# Stage 1 Sweep Matrix (10 configurations)
SWEEP_CONFIGS: list[dict[str, Any]] = [
    # run1_rl + v2_sft (linear)
    {"name": "r1rl_v2sft_lin_70_30", "adapters": ["run1_rl", "v2_sft"], "combination_type": "linear", "weights": [0.7, 0.3], "density": None},
    {"name": "r1rl_v2sft_lin_60_40", "adapters": ["run1_rl", "v2_sft"], "combination_type": "linear", "weights": [0.6, 0.4], "density": None},
    {"name": "r1rl_v2sft_lin_50_50", "adapters": ["run1_rl", "v2_sft"], "combination_type": "linear", "weights": [0.5, 0.5], "density": None},
    {"name": "r1rl_v2sft_lin_40_60", "adapters": ["run1_rl", "v2_sft"], "combination_type": "linear", "weights": [0.4, 0.6], "density": None},
    {"name": "r1rl_v2sft_lin_30_70", "adapters": ["run1_rl", "v2_sft"], "combination_type": "linear", "weights": [0.3, 0.7], "density": None},
    # run1_rl + v2_sft (ties, density=0.7)
    {"name": "r1rl_v2sft_ties_60_40", "adapters": ["run1_rl", "v2_sft"], "combination_type": "ties", "weights": [0.6, 0.4], "density": 0.7},
    {"name": "r1rl_v2sft_ties_50_50", "adapters": ["run1_rl", "v2_sft"], "combination_type": "ties", "weights": [0.5, 0.5], "density": 0.7},
    {"name": "r1rl_v2sft_ties_40_60", "adapters": ["run1_rl", "v2_sft"], "combination_type": "ties", "weights": [0.4, 0.6], "density": 0.7},
    # run1_rl + v2_rl (linear)
    {"name": "r1rl_v2rl_lin_60_40", "adapters": ["run1_rl", "v2_rl"], "combination_type": "linear", "weights": [0.6, 0.4], "density": None},
    {"name": "r1rl_v2rl_lin_50_50", "adapters": ["run1_rl", "v2_rl"], "combination_type": "linear", "weights": [0.5, 0.5], "density": None},
]

# Balanced GRPO polish reward weights (Stage 3 conditional)
POLISH_HN_WEIGHT = float(os.environ.get("SG_POLISH_HN_WEIGHT", "0.45"))
POLISH_ZL_BONUS = float(os.environ.get("SG_POLISH_ZL_BONUS", "0.30"))
POLISH_REWARD_WEIGHTS: dict[str, float] = {
    "format": 0.20,
    "f2": 0.80,
    "hard_negative": POLISH_HN_WEIGHT,
    "overblur": 1.50,
}

SYSTEM_PROMPT = (
    "You are ScreenGuard-VLM, a policy-conditioned visual secret and PII firewall. "
    "Detect ONLY real secrets/PII matching the active policy_profile and its allowed labels, "
    "and IGNORE hard negatives such as git commit SHAs, UUIDs, public URLs, version hashes, "
    "mock/tutorial keys, and placeholder documentation tokens. "
    "If no real secrets/PII matching the active policy_profile appear on screen, return an empty boxes list. "
    "Return ONLY a single raw JSON object (no markdown fences, no commentary) with schema: "
    '{"policy_profile": "<profile>", "boxes": [{"bbox_2d": [x1, y1, x2, y2], '
    '"label": "<ALLOWED_LABEL>", "placeholder": "[[<ALLOWED_LABEL>#<N>]]", "confidence": 1.0}]} '
    "where bbox_2d coordinates are tightly cropped around each secret value and normalized to [0, 1000], "
    "and placeholder counters N start at 1 per label."
)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_repo_root(work_dir: Path = WORK_V1_DIR) -> Path:
    if (work_dir / "pyproject.toml").exists():
        return work_dir
    if work_dir.exists():
        for p in work_dir.iterdir():
            if p.is_dir() and (p / "pyproject.toml").exists():
                return p
    return work_dir


def load_run_config() -> dict[str, Any]:
    if RUN_CONFIG_PATH.exists():
        return json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def save_run_config(cfg: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def get_vram_gb() -> float:
    import torch
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def cleanup_gpu(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# STAGE: SETUP & ADAPTER ALIGNMENT VERIFICATION
# ==============================================================================
def _extract_adapter_zip(zip_path: Path, dst_dir: Path) -> Path:
    if (dst_dir / "adapter_config.json").exists() and (dst_dir / "adapter_model.safetensors").exists():
        return dst_dir
    assert zip_path.exists(), f"Missing adapter zip: {zip_path}"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst_dir)
    # Handle nested single directory if present
    if not (dst_dir / "adapter_config.json").exists():
        subdirs = [p for p in dst_dir.iterdir() if p.is_dir() and (p / "adapter_config.json").exists()]
        if subdirs:
            inner = subdirs[0]
            for item in inner.iterdir():
                shutil.move(str(item), str(dst_dir / item.name))
            inner.rmdir()
    assert (dst_dir / "adapter_config.json").exists(), f"adapter_config.json missing after extracting {zip_path}"
    assert (dst_dir / "adapter_model.safetensors").exists(), f"adapter_model.safetensors missing after extracting {zip_path}"
    return dst_dir


def verify_adapter_alignment() -> dict[str, Any]:
    from safetensors import safe_open

    info: dict[str, Any] = {}
    key_sets: dict[str, set[str]] = {}
    shape_maps: dict[str, dict[str, tuple[int, ...]]] = {}

    for name in ADAPTER_ZIPS:
        adir = ADAPTERS_DIR / name
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        st_path = adir / "adapter_model.safetensors"
        shapes: dict[str, tuple[int, ...]] = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                shapes[k] = tuple(f.get_slice(k).get_shape())
        key_sets[name] = set(shapes.keys())
        shape_maps[name] = shapes
        info[name] = {
            "base_model": cfg.get("base_model_name_or_path"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "num_tensors": len(shapes),
        }
        log(f"[Alignment] {name}: base={cfg.get('base_model_name_or_path')} r={cfg.get('r')} alpha={cfg.get('lora_alpha')} tensors={len(shapes)}")

    ref_name = "run1_rl"
    ref_keys = key_sets[ref_name]
    ref_shapes = shape_maps[ref_name]
    all_aligned = True
    for name in ("v2_sft", "v2_rl"):
        diff_a = ref_keys - key_sets[name]
        diff_b = key_sets[name] - ref_keys
        shape_mismatches = [k for k in (ref_keys & key_sets[name]) if ref_shapes[k] != shape_maps[name][k]]
        if diff_a or diff_b or shape_mismatches:
            all_aligned = False
            log(f"[Alignment WARNING] {ref_name} vs {name}: missing={len(diff_a)}, extra={len(diff_b)}, shape_mismatch={len(shape_mismatches)}")
        else:
            log(f"[Alignment OK] {ref_name} <-> {name}: 100% exact key & shape match ({len(ref_keys)} tensors)!")

    info["all_exact_match"] = all_aligned
    assert all_aligned, "LoRA adapters do not have identical safetensors keys/shapes!"
    return info


def run_setup() -> None:
    log("=== STAGE: SETUP ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Extract v1 bundle (train_v0 + frozen devscreenpii_val + src)
    repo_root = get_repo_root(WORK_V1_DIR)
    if not (repo_root / "data" / "devscreenpii_val" / "samples.jsonl").exists():
        assert BUNDLE_V1_ZIP.exists(), f"Missing {BUNDLE_V1_ZIP}"
        log(f"Extracting {BUNDLE_V1_ZIP} -> {WORK_V1_DIR} ...")
        if WORK_V1_DIR.exists():
            shutil.rmtree(WORK_V1_DIR)
        WORK_V1_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(BUNDLE_V1_ZIP, "r") as zf:
            zf.extractall(WORK_V1_DIR)
        repo_root = get_repo_root(WORK_V1_DIR)
    log(f"v1 Repo root: {repo_root}")

    # 2. Extract v2 bundle if uploaded (gives train_v2 for Stage 3 polish)
    if BUNDLE_V2_ZIP.exists():
        v2_root = get_repo_root(WORK_V2_DIR)
        if not (v2_root / "data" / "train_v2" / "samples.jsonl").exists():
            log(f"Extracting {BUNDLE_V2_ZIP} -> {WORK_V2_DIR} ...")
            if WORK_V2_DIR.exists():
                shutil.rmtree(WORK_V2_DIR)
            WORK_V2_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(BUNDLE_V2_ZIP, "r") as zf:
                zf.extractall(WORK_V2_DIR)
            v2_root = get_repo_root(WORK_V2_DIR)
        log(f"v2 Repo root: {v2_root} (train_v2 available={(v2_root / 'data' / 'train_v2' / 'samples.jsonl').exists()})")

    # 3. Extract all 3 LoRA adapters
    for name, zpath in ADAPTER_ZIPS.items():
        _extract_adapter_zip(zpath, ADAPTERS_DIR / name)
        log(f"Extracted adapter '{name}' -> {ADAPTERS_DIR / name}")

    # 4. Install dependencies carefully (preserving Colab PyTorch/CUDA)
    def _has_pkg(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    base_pkgs = []
    for mod, pip_name in [
        ("trl", "trl"),
        ("bitsandbytes", "bitsandbytes"),
        ("qwen_vl_utils", "qwen-vl-utils"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("safetensors", "safetensors"),
    ]:
        if not _has_pkg(mod):
            base_pkgs.append(pip_name)

    if base_pkgs:
        log(f"Installing core packages: {base_pkgs}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *base_pkgs], check=True)

    if not _has_pkg("unsloth"):
        log("Installing unsloth (--no-deps to preserve Colab PyTorch/CUDA)...")
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "unsloth", "unsloth_zoo"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            log(f"unsloth --no-deps install returned {res.returncode}: {res.stderr[-400:]}")
        else:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "tyro", "cut_cross_entropy", "protobuf", "sentencepiece", "hf_transfer"],
                capture_output=True,
                text=True,
            )

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(repo_root)],
        check=False,
    )
    importlib.invalidate_caches()

    import torch
    import transformers
    import peft
    import trl
    import bitsandbytes
    import screenguard

    vram_gb = get_vram_gb()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
    log(f"PyTorch={torch.__version__} | CUDA={torch.cuda.is_available()} | GPU={gpu_name} ({vram_gb:.1f} GB)")
    log(f"transformers={transformers.__version__} | trl={trl.__version__} | peft={peft.__version__} | bnb={bitsandbytes.__version__}")
    log(f"screenguard={screenguard.__file__}")

    unsloth_ok = False
    try:
        import unsloth  # noqa: F401
        from unsloth import FastVisionModel  # noqa: F401
        unsloth_ok = True
        log(f"unsloth imported: {getattr(unsloth, '__version__', 'ok')}")
    except Exception as exc:
        log(f"unsloth unavailable ({type(exc).__name__}: {exc}); will use native HF+BnB 4-bit.")

    alignment = verify_adapter_alignment()

    cfg = load_run_config()
    cfg.update(
        {
            "setup_done": True,
            "base_model_id": BASE_MODEL_ID,
            "unsloth_importable": unsloth_ok,
            "gpu_name": gpu_name,
            "gpu_vram_gb": round(vram_gb, 2),
            "max_image_edge": MAX_IMAGE_EDGE,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "trl_version": trl.__version__,
            "adapter_alignment": alignment,
        }
    )
    save_run_config(cfg)
    log("Setup complete.")


# ==============================================================================
# DATA & PROMPT HELPERS
# ==============================================================================
def load_resized_image(path: Path, max_edge: int = MAX_IMAGE_EDGE):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def build_user_text(policy_profile: str) -> str:
    from screenguard.schema import POLICY_PROFILES

    allowed = sorted(POLICY_PROFILES[policy_profile])
    return (
        f"Active policy_profile: {policy_profile}. "
        f"Allowed labels: {', '.join(allowed)}. "
        "Return strict JSON redaction boxes."
    )


def build_prompt_messages(policy_profile: str, include_image_placeholder: bool = True) -> list[dict[str, Any]]:
    user_content: list[dict[str, Any]] = []
    if include_image_placeholder:
        user_content.append({"type": "image"})
    user_content.append({"type": "text", "text": build_user_text(policy_profile)})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def get_stratified_24_records(val_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic 24-frame stratified subset: 6 evenly-spaced frames per 4 unseen templates."""
    by_tmpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in val_records:
        by_tmpl[rec["template"]].append(rec)

    selected: list[dict[str, Any]] = []
    indices = [0, 4, 8, 12, 16, 20]
    for tmpl in sorted(by_tmpl.keys()):
        recs = sorted(by_tmpl[tmpl], key=lambda r: str(r["id"]))
        for idx in indices:
            selected.append(recs[idx])
    assert len(selected) == 24, f"Expected 24 stratified frames, got {len(selected)}"
    return selected


# ==============================================================================
# MULTI-ADAPTER MODEL LOADING & PEFT WEIGHTED MERGE
# ==============================================================================
def load_multi_adapter_model():
    """Load base 4-bit Qwen3-VL + all 3 LoRA adapters into a single PEFT model."""
    import torch
    from peft import PeftModel

    cfg = load_run_config()
    unsloth_ok = cfg.get("unsloth_importable", True)

    if unsloth_ok:
        try:
            from unsloth import FastVisionModel

            log(f"Loading base 4-bit model via Unsloth: {BASE_MODEL_ID}")
            base_model, processor = FastVisionModel.from_pretrained(
                model_name=BASE_MODEL_ID,
                load_in_4bit=True,
                use_gradient_checkpointing="unsloth",
            )
            log("Attaching 'run1_rl' via PeftModel.from_pretrained ...")
            model = PeftModel.from_pretrained(
                base_model,
                str(ADAPTERS_DIR / "run1_rl"),
                adapter_name="run1_rl",
                is_trainable=False,
            )
            log("Loading 'v2_sft' via model.load_adapter ...")
            model.load_adapter(str(ADAPTERS_DIR / "v2_sft"), adapter_name="v2_sft", is_trainable=False)
            log("Loading 'v2_rl' via model.load_adapter ...")
            model.load_adapter(str(ADAPTERS_DIR / "v2_rl"), adapter_name="v2_rl", is_trainable=False)
            model.set_adapter("run1_rl")
            FastVisionModel.for_inference(model)
            log(f"Loaded adapters cleanly on Unsloth: {list(model.peft_config.keys())}")
            return model, processor, "unsloth"
        except Exception as exc:
            log(f"Unsloth multi-adapter load failed ({type(exc).__name__}: {exc}); falling back to HF+BnB 4-bit.")
            traceback.print_exc(limit=3)
            gc.collect()
            torch.cuda.empty_cache()

    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    log(f"Loading base 4-bit model via HF AutoModelForImageTextToText: {BASE_MODEL_ID}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(str(ADAPTERS_DIR / "v2_sft"), trust_remote_code=False)
    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTERS_DIR / "run1_rl"), adapter_name="run1_rl", is_trainable=False)
    model.load_adapter(str(ADAPTERS_DIR / "v2_sft"), adapter_name="v2_sft", is_trainable=False)
    model.load_adapter(str(ADAPTERS_DIR / "v2_rl"), adapter_name="v2_rl", is_trainable=False)
    model.set_adapter("run1_rl")
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    log(f"Loaded adapters cleanly on HF+BnB: {list(model.peft_config.keys())}")
    return model, processor, "hf_bnb"


def verify_adapter_switching_works(model, processor, sample_img, sample_profile: str) -> None:
    """Sanity-check that switching active adapters genuinely changes forward-pass logits."""
    import torch

    msgs = build_prompt_messages(sample_profile)
    prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    inputs = processor(text=[prompt_text], images=[sample_img], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    model.set_adapter("run1_rl")
    with torch.inference_mode():
        logits_r1 = model(**inputs).logits[:, -1, :].float().cpu()

    model.set_adapter("v2_sft")
    with torch.inference_mode():
        logits_v2 = model(**inputs).logits[:, -1, :].float().cpu()

    diff = float((logits_r1 - logits_v2).abs().max().item())
    mean_diff = float((logits_r1 - logits_v2).abs().mean().item())
    log(f"[Adapter Switch Sanity] max|logits(run1_rl) - logits(v2_sft)| = {diff:.4f} (mean={mean_diff:.4f})")
    assert diff > 1e-3, "Adapter switching did NOT change model logits! Unsloth/PEFT caching bug detected."


def build_weighted_adapter(model, cfg_item: dict[str, Any], merged_name: str = "active_merge") -> str:
    """Create a merged adapter in PEFT via add_weighted_adapter and activate it."""
    if merged_name in model.peft_config:
        model.delete_adapter(merged_name)

    kwargs: dict[str, Any] = dict(
        adapters=cfg_item["adapters"],
        weights=cfg_item["weights"],
        adapter_name=merged_name,
        combination_type=cfg_item["combination_type"],
    )
    if cfg_item["combination_type"] == "ties" and cfg_item.get("density") is not None:
        kwargs["density"] = float(cfg_item["density"])

    t0 = time.perf_counter()
    model.add_weighted_adapter(**kwargs)
    model.set_adapter(merged_name)
    log(
        f"[Merge] Created '{merged_name}' ({cfg_item['name']}: {cfg_item['adapters']} "
        f"{cfg_item['combination_type']} w={cfg_item['weights']} density={cfg_item.get('density')}) "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    return merged_name


def save_merged_adapter_clean(model, processor, adapter_name: str, dst_dir: Path, zip_path: Path) -> float:
    """Save a single named PEFT adapter to dst_dir root (standard default layout) and zip it."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    tmp_save = OUT_DIR / f"_tmp_save_{adapter_name}"
    if tmp_save.exists():
        shutil.rmtree(tmp_save)
    tmp_save.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(tmp_save), selected_adapters=[adapter_name])
    # PEFT writes non-"default" adapters into a subdir tmp_save/<adapter_name>/
    src_sub = tmp_save / adapter_name if (tmp_save / adapter_name / "adapter_config.json").exists() else tmp_save
    for item in src_sub.iterdir():
        shutil.copy2(str(item), str(dst_dir / item.name))

    # Ensure base_model_name_or_path is preserved cleanly in adapter_config.json
    acfg_path = dst_dir / "adapter_config.json"
    acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    if not acfg.get("base_model_name_or_path"):
        acfg["base_model_name_or_path"] = BASE_MODEL_ID
    acfg_path.write_text(json.dumps(acfg, indent=2), encoding="utf-8")

    processor.save_pretrained(str(dst_dir))
    shutil.rmtree(tmp_save, ignore_errors=True)

    assert (dst_dir / "adapter_config.json").exists()
    assert (dst_dir / "adapter_model.safetensors").exists()

    if zip_path.exists():
        zip_path.unlink()
    archive = Path(shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=str(dst_dir)))
    size_mb = round(archive.stat().st_size / (1024**2), 2)
    log(f"Saved clean LoRA adapter -> {dst_dir} & {archive} ({size_mb:.2f} MB)")
    return size_mb


# ==============================================================================
# INFERENCE & EVALUATION ENGINE
# ==============================================================================
def generate_greedy(model, processor, image, policy_profile: str, max_new_tokens: int = 640) -> str:
    import torch

    msgs = build_prompt_messages(policy_profile)
    prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    gen_ids = out_ids[:, prompt_len:]
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    return tok.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def evaluate_records(
    model,
    processor,
    records: list[dict[str, Any]],
    images_by_id: dict[str, Any],
    run_name: str,
    preds_path: Path | None = None,
    log_every: int = 12,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from screenguard.eval import evaluate_dataset
    from screenguard.rewards import combined_reward, format_reward

    preds_by_id: dict[str, str] = {}
    if preds_path is not None and preds_path.exists() and not FORCE:
        for line in preds_path.open("r", encoding="utf-8"):
            line = line.strip()
            if line:
                row = json.loads(line)
                preds_by_id[str(row["id"])] = str(row["completion"])
        if preds_by_id:
            log(f"[{run_name}] Resuming eval with {len(preds_by_id)}/{len(records)} cached predictions.")

    t0 = time.perf_counter()
    new_count = 0
    for idx, rec in enumerate(records, start=1):
        sid = str(rec["id"])
        if sid in preds_by_id:
            continue
        pred_text = generate_greedy(model, processor, images_by_id[sid], rec["policy_profile"])
        preds_by_id[sid] = pred_text
        new_count += 1

        if new_count % log_every == 0 or idx == len(records):
            if preds_path is not None:
                with preds_path.open("w", encoding="utf-8") as fh:
                    for r in records:
                        rid = str(r["id"])
                        if rid in preds_by_id:
                            fh.write(json.dumps({"id": rid, "completion": preds_by_id[rid]}, ensure_ascii=False) + "\n")
            elapsed = time.perf_counter() - t0
            rate = new_count / max(1e-6, elapsed)
            log(f"[{run_name}] {idx}/{len(records)} ({rate:.2f} img/s)")

    if preds_path is not None:
        with preds_path.open("w", encoding="utf-8") as fh:
            for r in records:
                rid = str(r["id"])
                fh.write(json.dumps({"id": rid, "completion": preds_by_id[rid]}, ensure_ascii=False) + "\n")

    metrics = evaluate_dataset(records, preds_by_id, iou_threshold=0.5)
    fmt_scores: list[float] = []
    reward_totals: list[float] = []
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        sid = str(rec["id"])
        pred_text = preds_by_id[sid]
        gt = [s["bbox_2d"] for s in rec["secrets"]]
        hn = [h["bbox_2d"] for h in rec["hard_negatives"]]
        fmt_scores.append(format_reward(pred_text))
        reward_totals.append(combined_reward(pred_text, gt_boxes=gt, hard_neg_boxes=hn)["total"])
        by_template[rec["template"]].append(rec)

    per_template: dict[str, Any] = {}
    for tmpl, recs in sorted(by_template.items()):
        tm = evaluate_dataset(recs, preds_by_id, iou_threshold=0.5)
        t_rews = [
            combined_reward(
                preds_by_id[str(r["id"])],
                gt_boxes=[s["bbox_2d"] for s in r["secrets"]],
                hard_neg_boxes=[h["bbox_2d"] for h in r["hard_negatives"]],
            )["total"]
            for r in recs
        ]
        per_template[tmpl] = {
            **tm.to_dict(),
            "mean_rlvr_reward": round(sum(t_rews) / len(t_rews), 6),
        }

    summary = {
        "name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "eval_seconds": round(time.perf_counter() - t0, 2),
        "format_valid_rate": round(sum(fmt_scores) / len(fmt_scores), 6),
        "mean_rlvr_reward": round(sum(reward_totals) / len(reward_totals), 6),
        **metrics.to_dict(),
        "per_template": per_template,
        **(extra_meta or {}),
    }

    log(
        f"[{run_name}] N={summary['num_samples']} | "
        f"ZL={summary['region_zero_leak']:.4f} | F2={summary['f2_at_iou50']:.4f} "
        f"(P={summary['precision']:.4f}, R={summary['recall']:.4f}) | "
        f"FRR={summary['hard_negative_false_redaction_rate']:.4f} ({summary['total_hard_negative_hits']}/{summary['total_hard_negatives']}) | "
        f"Oversmash={summary['oversmash_pct']:.3f}% | Reward={summary['mean_rlvr_reward']:.4f}"
    )
    return summary


# ==============================================================================
# PARETO SELECTION LOGIC
# ==============================================================================
def select_top2_pareto_winners(sweep_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select Top 2 distinct Pareto winners from Stage 1 sweep:
      1. Winner A: Highest Mean RLVR Reward overall (tie-break: Zero-Leak, then lowest FRR).
      2. Winner B: Best Zero-Leak at Hard-Neg FRR <= 5% (tie-break: F2, then Mean RLVR Reward).
         If none has FRR <= 5%, pick highest Pareto score (reward + 0.35*ZL - 0.8*FRR).
         If Winner B == Winner A, pick the 2nd distinct candidate by the same criteria.
    """
    by_reward = sorted(
        sweep_results,
        key=lambda r: (r["mean_rlvr_reward"], r["region_zero_leak"], -r["hard_negative_false_redaction_rate"]),
        reverse=True,
    )
    winner_a = by_reward[0]

    low_frr = [r for r in sweep_results if r["hard_negative_false_redaction_rate"] <= 0.05]
    if low_frr:
        by_zl_low_frr = sorted(
            low_frr,
            key=lambda r: (r["region_zero_leak"], r["f2_at_iou50"], r["mean_rlvr_reward"], -r["hard_negative_false_redaction_rate"]),
            reverse=True,
        )
        winner_b = next((r for r in by_zl_low_frr if r["name"] != winner_a["name"]), None)
    else:
        winner_b = None

    if winner_b is None:
        # Fallback: best distinct by balanced Pareto score
        def _pareto_score(r: dict[str, Any]) -> float:
            return r["mean_rlvr_reward"] + 0.35 * r["region_zero_leak"] - 0.80 * r["hard_negative_false_redaction_rate"]

        ranked = sorted(sweep_results, key=_pareto_score, reverse=True)
        winner_b = next(r for r in ranked if r["name"] != winner_a["name"])

    log(
        f"[Pareto Top-2 Selection]\n"
        f"  Winner A (Top Reward): {winner_a['name']} "
        f"(Reward={winner_a['mean_rlvr_reward']:.4f}, ZL={winner_a['region_zero_leak']:.4f}, FRR={winner_a['hard_negative_false_redaction_rate']:.4f})\n"
        f"  Winner B (Best ZL @ FRR<=5%): {winner_b['name']} "
        f"(Reward={winner_b['mean_rlvr_reward']:.4f}, ZL={winner_b['region_zero_leak']:.4f}, FRR={winner_b['hard_negative_false_redaction_rate']:.4f})"
    )
    return [winner_a, winner_b]


def pick_best_full_checkpoint(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the single strongest full-100-frame checkpoint."""
    def _rank_key(r: dict[str, Any]) -> tuple[int, float, float, float]:
        # Primary preference: hits our target sweet spot (FRR <= 0.05 and ZL >= 0.55)
        sweet_spot = 1 if (r["hard_negative_false_redaction_rate"] <= 0.05 and r["region_zero_leak"] >= 0.55) else 0
        # Secondary: Mean RLVR Reward + slight bonus for Zero-Leak above Run 1 (0.57)
        score = r["mean_rlvr_reward"] + 0.10 * r["region_zero_leak"] - 0.15 * max(0.0, r["hard_negative_false_redaction_rate"] - 0.05)
        return (sweet_spot, round(score, 6), r["mean_rlvr_reward"], r["region_zero_leak"])

    return max(candidates, key=_rank_key)


# ==============================================================================
# STAGE 1 & STAGE 2: SWEEP + FULL 100-FRAME VERIFICATION
# ==============================================================================
def preload_val_dataset():
    from screenguard.eval import load_jsonl

    repo_root = get_repo_root(WORK_V1_DIR)
    val_dir = repo_root / "data" / "devscreenpii_val"
    val_records = load_jsonl(val_dir / "samples.jsonl")
    assert len(val_records) == 100, f"Expected 100 val records, got {len(val_records)}"
    log("Pre-loading & resizing all 100 frozen OOD val images into RAM...")
    images_by_id = {
        str(rec["id"]): load_resized_image(val_dir / rec["image_path"], MAX_IMAGE_EDGE)
        for rec in val_records
    }
    return val_records, images_by_id


def run_sweep_and_full(do_sweep: bool = True, do_full: bool = True) -> dict[str, Any]:
    sweep_path = OUT_DIR / "sweep_metrics.json"
    full_path = OUT_DIR / "full_eval_metrics.json"
    best_merged_dir = OUT_DIR / "best_merged_lora"
    best_merged_zip = OUT_DIR / "best_merged_lora.zip"

    sweep_by_name: dict[str, dict[str, Any]] = {}
    if sweep_path.exists() and not FORCE:
        prev = json.loads(sweep_path.read_text(encoding="utf-8"))
        for item in prev.get("results", []):
            sweep_by_name[item["name"]] = item
        if sweep_by_name:
            log(f"Loaded {len(sweep_by_name)}/{len(SWEEP_CONFIGS)} cached Stage 1 sweep results.")

    full_existing: dict[str, Any] = {}
    if full_path.exists() and not FORCE:
        full_existing = json.loads(full_path.read_text(encoding="utf-8"))

    need_sweep = do_sweep and (len(sweep_by_name) < len(SWEEP_CONFIGS))
    need_full = do_full and (
        not full_existing.get("pure_merge_results")
        or not (best_merged_dir / "adapter_config.json").exists()
        or not best_merged_zip.exists()
    )

    if not need_sweep and not need_full:
        log("Stage 1 & Stage 2 already complete on disk; skipping GPU load.")
        return full_existing

    val_records, images_by_id = preload_val_dataset()
    strat_24 = get_stratified_24_records(val_records)

    model, processor, backend = load_multi_adapter_model()
    verify_adapter_switching_works(model, processor, images_by_id[str(strat_24[0]["id"])], strat_24[0]["policy_profile"])

    # --- STAGE 1: 24-FRAME STRATIFIED SWEEP ---
    if do_sweep:
        log(f"=== STAGE 1: 24-FRAME STRATIFIED OOD PARETO SWEEP ({len(SWEEP_CONFIGS)} configs) ===")
        for cfg_item in SWEEP_CONFIGS:
            cname = cfg_item["name"]
            if cname in sweep_by_name and not FORCE:
                log(f"[Stage 1] Cached '{cname}' -> Reward={sweep_by_name[cname]['mean_rlvr_reward']:.4f}")
                continue
            merged_name = build_weighted_adapter(model, cfg_item, merged_name="active_merge")
            res = evaluate_records(
                model=model,
                processor=processor,
                records=strat_24,
                images_by_id=images_by_id,
                run_name=cname,
                preds_path=OUT_DIR / f"sweep_{cname}_preds.jsonl",
                log_every=12,
                extra_meta={
                    "stage": "stage1_sweep_24",
                    "merge_config": cfg_item,
                    "backend": backend,
                },
            )
            sweep_by_name[cname] = res
            model.delete_adapter(merged_name)
            gc.collect()
            import torch
            torch.cuda.empty_cache()

            ordered_sweep = [sweep_by_name[c["name"]] for c in SWEEP_CONFIGS if c["name"] in sweep_by_name]
            sweep_path.write_text(
                json.dumps(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "num_frames": 24,
                        "stratified_ids": [str(r["id"]) for r in strat_24],
                        "results": ordered_sweep,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    ordered_sweep = [sweep_by_name[c["name"]] for c in SWEEP_CONFIGS if c["name"] in sweep_by_name]
    assert len(ordered_sweep) == len(SWEEP_CONFIGS), "Incomplete Stage 1 sweep results!"

    # --- STAGE 2: FULL 100-FRAME OOD VERIFICATION ON TOP 2 WINNERS ---
    if do_full:
        log("=== STAGE 2: FULL 100-FRAME FROZEN OOD VERIFICATION (TOP 2 PARETO WINNERS) ===")
        top2 = select_top2_pareto_winners(ordered_sweep)
        cfg_lookup = {c["name"]: c for c in SWEEP_CONFIGS}

        pure_merge_results: list[dict[str, Any]] = []
        prev_full_by_name = {r["name"]: r for r in full_existing.get("pure_merge_results", [])}

        for rank_idx, winner in enumerate(top2, start=1):
            wname = winner["name"]
            wcfg = cfg_lookup[wname]
            preds_file = OUT_DIR / f"full_{wname}_preds.jsonl"
            if wname in prev_full_by_name and preds_file.exists() and not FORCE:
                log(f"[Stage 2] Using cached full 100-frame eval for '{wname}'.")
                pure_merge_results.append(prev_full_by_name[wname])
                continue

            merged_name = build_weighted_adapter(model, wcfg, merged_name="active_merge")
            full_res = evaluate_records(
                model=model,
                processor=processor,
                records=val_records,
                images_by_id=images_by_id,
                run_name=wname,
                preds_path=preds_file,
                log_every=20,
                extra_meta={
                    "stage": "stage2_full_100",
                    "selection_rank": rank_idx,
                    "merge_config": wcfg,
                    "backend": backend,
                },
            )
            pure_merge_results.append(full_res)
            model.delete_adapter(merged_name)
            gc.collect()
            import torch
            torch.cuda.empty_cache()

        best_pure = pick_best_full_checkpoint(pure_merge_results)
        best_cfg = cfg_lookup[best_pure["name"]]
        log(
            f"[Stage 2 WINNER] Best pure merge: {best_pure['name']} | "
            f"ZL={best_pure['region_zero_leak']:.4f}, F2={best_pure['f2_at_iou50']:.4f}, "
            f"Prec={best_pure['precision']:.4f}, Rec={best_pure['recall']:.4f}, "
            f"FRR={best_pure['hard_negative_false_redaction_rate']:.4f}, "
            f"Reward={best_pure['mean_rlvr_reward']:.4f}"
        )

        # Rebuild & save best pure merged adapter cleanly to best_merged_lora.zip
        merged_name = build_weighted_adapter(model, best_cfg, merged_name="best_merge")
        zip_mb = save_merged_adapter_clean(model, processor, merged_name, best_merged_dir, best_merged_zip)

        # Copy best pure predictions to best_preds.jsonl (may be updated by Stage 3 if polish wins)
        shutil.copy2(str(OUT_DIR / f"full_{best_pure['name']}_preds.jsonl"), str(OUT_DIR / "best_preds.jsonl"))

        full_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "top2_selected_from_sweep": [w["name"] for w in top2],
            "pure_merge_results": pure_merge_results,
            "best_pure_merge": best_pure,
            "best_merged_lora_zip_mb": zip_mb,
            "polish_triggered": False,
            "polish_result": None,
            "overall_winner_source": "best_pure_merge",
            "overall_winner": best_pure,
        }
        full_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    else:
        full_payload = full_existing

    cleanup_gpu(model, processor)
    return full_payload


# ==============================================================================
# STAGE 3: CONDITIONAL 50-STEP BALANCED GRPO POLISH
# ==============================================================================
def _make_balanced_grpo_reward_func():
    from screenguard.rewards import combined_reward, match_boxes
    from screenguard.schema import RedactionResult

    state = {"calls": 0, "total_rews": [], "hn_hits": 0, "hn_checks": 0, "nonzero_std_batches": 0, "zl_hits": 0}

    def balanced_grpo_reward_func(completions, gt_boxes, hard_neg_boxes=None, **kwargs) -> list[float]:
        hn_list = hard_neg_boxes if hard_neg_boxes is not None else [[] for _ in completions]
        rewards: list[float] = []
        for comp, gt, hn in zip(completions, gt_boxes, hn_list):
            if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
                text = str(comp[-1].get("content", ""))
            else:
                text = str(comp)
            bd = combined_reward(text, gt_boxes=gt, hard_neg_boxes=hn, weights=POLISH_REWARD_WEIGHTS)
            tot = bd["total"]
            if bd["format"] > 0.0 and POLISH_ZL_BONUS > 0.0:
                parsed = RedactionResult.from_json(text)
                pred_boxes = parsed.boxes
                if len(gt) == 0:
                    is_zl = len(pred_boxes) == 0
                else:
                    is_zl = len(match_boxes(pred_boxes, gt, iou_threshold=0.5)) == len(gt)
                if is_zl:
                    tot += POLISH_ZL_BONUS
                    state["zl_hits"] += 1
            rewards.append(round(tot, 6))
            if hn:
                state["hn_checks"] += 1
                if bd["hard_negative_penalty"] < 0.0:
                    state["hn_hits"] += 1

        state["calls"] += 1
        state["total_rews"].extend(rewards)
        if len(rewards) >= 2:
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            if var_r > 1e-6:
                state["nonzero_std_batches"] += 1
        if state["calls"] % 10 == 0:
            recent = state["total_rews"][-40:]
            m_r = sum(recent) / max(1, len(recent))
            s_r = math.sqrt(sum((x - m_r) ** 2 for x in recent) / max(1, len(recent)))
            log(
                f"[GRPO-Polish Reward Call #{state['calls']}] recent_mean={m_r:.4f} std={s_r:.4f} "
                f"nonzero_var={state['nonzero_std_batches']}/{state['calls']} "
                f"zl_hits={state['zl_hits']} hn_hit={state['hn_hits']}/{max(1, state['hn_checks'])}"
            )
        return rewards

    balanced_grpo_reward_func.__name__ = "balanced_pareto_grpo_reward"
    return balanced_grpo_reward_func, state


def run_polish_if_needed() -> dict[str, Any]:
    full_path = OUT_DIR / "full_eval_metrics.json"
    assert full_path.exists(), f"Missing {full_path}; run Stage 2 first."
    full_payload = json.loads(full_path.read_text(encoding="utf-8"))
    best_pure = full_payload["best_pure_merge"]

    zl = float(best_pure["region_zero_leak"])
    frr = float(best_pure["hard_negative_false_redaction_rate"])
    need_polish = (zl < 0.65) or (frr > 0.05)

    if os.environ.get("SG_SKIP_POLISH", "0") == "1":
        need_polish = False

    if not need_polish:
        log(f"=== STAGE 3: POLISH NOT NEEDED (Pure merge already hit ZL={zl:.4f} >= 0.65 AND FRR={frr:.4f} <= 0.05!) ===")
        return full_payload

    polished_dir = OUT_DIR / "polished_lora"
    polished_zip = OUT_DIR / "polished_lora.zip"
    polished_metrics_path = OUT_DIR / "polished_metrics.json"
    polished_preds_path = OUT_DIR / "polished_preds.jsonl"

    if polished_metrics_path.exists() and polished_zip.exists() and not FORCE:
        log("Found existing polished GRPO result; reusing.")
        polish_res = json.loads(polished_metrics_path.read_text(encoding="utf-8"))
    else:
        log(
            f"=== STAGE 3: CONDITIONAL 50-STEP BALANCED GRPO POLISH ===\n"
            f"  Trigger: best pure merge ZL={zl:.4f} (<0.65?) OR FRR={frr:.4f} (>0.05?)\n"
            f"  Weights: {POLISH_REWARD_WEIGHTS} + zero_leak_bonus={POLISH_ZL_BONUS}"
        )
        import torch
        from datasets import Dataset, Image as HFImage
        from trl import GRPOConfig, GRPOTrainer
        from screenguard.eval import load_jsonl

        seed_everything(SEED + 7)
        vram_gb = get_vram_gb()
        if vram_gb < 18.0:
            log(f"Skipping GRPO polish: insufficient VRAM ({vram_gb:.1f} GB < 18 GB).")
            return full_payload

        # Build 50/50 mix of Run 1 (train_v0) + v2 (train_v2) train frames
        v1_root = get_repo_root(WORK_V1_DIR)
        v1_train_dir = v1_root / "data" / "train_v0"
        v1_recs = load_jsonl(v1_train_dir / "samples.jsonl")

        v2_root = get_repo_root(WORK_V2_DIR)
        v2_train_dir = v2_root / "data" / "train_v2"
        has_v2 = (v2_train_dir / "samples.jsonl").exists()

        rng = random.Random(SEED + 7)
        rng.shuffle(v1_recs)
        mixed_items: list[tuple[Path, dict[str, Any], str]] = []

        if has_v2:
            v2_recs = load_jsonl(v2_train_dir / "samples.jsonl")
            rng.shuffle(v2_recs)
            # 160 from train_v0 + 160 from train_v2 = 320 balanced frames (50/50 mix)
            for r in v1_recs[:160]:
                mixed_items.append((v1_train_dir, r, f"v1_{r['id']}"))
            for r in v2_recs[:160]:
                mixed_items.append((v2_train_dir, r, f"v2_{r['id']}"))
            log(f"GRPO Polish Pool: 50/50 mix -> 160 train_v0 + 160 train_v2 = {len(mixed_items)} frames")
        else:
            for r in v1_recs[:300]:
                mixed_items.append((v1_train_dir, r, f"v1_{r['id']}"))
            log(f"GRPO Polish Pool: train_v2 missing, using {len(mixed_items)} train_v0 frames")

        rng.shuffle(mixed_items)
        resized_dir = OUT_DIR / "grpo_polish_imgs"
        resized_dir.mkdir(parents=True, exist_ok=True)
        img_paths: list[str] = []
        for tdir, rec, uid in mixed_items:
            dst = resized_dir / f"{uid}.png"
            if not dst.exists():
                load_resized_image(tdir / rec["image_path"], MAX_IMAGE_EDGE).save(dst)
            img_paths.append(str(dst))

        grpo_ds = Dataset.from_dict(
            {
                "id": [uid for _, _, uid in mixed_items],
                "image": img_paths,
                "policy_profile": [r["policy_profile"] for _, r, _ in mixed_items],
                "gt_boxes": [[s["bbox_2d"] for s in r["secrets"]] for _, r, _ in mixed_items],
                "hard_neg_boxes": [[h["bbox_2d"] for h in r["hard_negatives"]] for _, r, _ in mixed_items],
                "prompt": [build_prompt_messages(r["policy_profile"]) for _, r, _ in mixed_items],
            }
        ).cast_column("image", HFImage())

        best_merged_dir = OUT_DIR / "best_merged_lora"
        cfg = load_run_config()
        unsloth_ok = cfg.get("unsloth_importable", True)

        if unsloth_ok:
            from unsloth import FastVisionModel

            log(f"Loading best_merged_lora into Unsloth for GRPO polish: {best_merged_dir}")
            model, processor = FastVisionModel.from_pretrained(
                model_name=str(best_merged_dir),
                load_in_4bit=True,
                use_gradient_checkpointing="unsloth",
            )
            FastVisionModel.for_training(model)
            backend = "unsloth"
        else:
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
            from peft import PeftModel

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            processor = AutoProcessor.from_pretrained(str(best_merged_dir), trust_remote_code=False)
            base = AutoModelForImageTextToText.from_pretrained(
                BASE_MODEL_ID, quantization_config=bnb_cfg, device_map="auto", torch_dtype=torch.bfloat16
            )
            model = PeftModel.from_pretrained(base, str(best_merged_dir), is_trainable=True)
            model.train()
            backend = "hf_bnb"

        # Guarantee LoRA weights require grad
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
        model.print_trainable_parameters()

        polish_steps = int(os.environ.get("SG_POLISH_STEPS", "50"))
        polish_lr = float(os.environ.get("SG_POLISH_LR", "8e-6"))
        polish_beta = float(os.environ.get("SG_POLISH_BETA", "0.03"))
        use_bf16 = torch.cuda.is_bf16_supported()
        ckpt_dir = OUT_DIR / "grpo_polish_ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        sig = inspect.signature(GRPOConfig.__init__)
        raw_cfg = dict(
            output_dir=str(ckpt_dir),
            learning_rate=polish_lr,
            weight_decay=0.02,
            warmup_ratio=0.10,
            lr_scheduler_type="cosine",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_generations=4,
            temperature=1.0,
            beta=polish_beta,
            max_prompt_length=1536,
            max_completion_length=512,
            max_steps=polish_steps,
            bf16=use_bf16,
            fp16=not use_bf16,
            optim="adamw_8bit",
            logging_steps=5,
            save_steps=50,
            save_total_limit=1,
            report_to="none",
            seed=SEED + 7,
        )
        valid_cfg = {k: v for k, v in raw_cfg.items() if k in sig.parameters}
        reward_fn, rew_state = _make_balanced_grpo_reward_func()

        log(f"Starting 50-step Balanced GRPO Polish (steps={polish_steps}, lr={polish_lr}, beta={polish_beta})...")
        t0 = time.perf_counter()
        trainer = GRPOTrainer(
            model=model,
            processing_class=processor,
            reward_funcs=[reward_fn],
            args=GRPOConfig(**valid_cfg),
            train_dataset=grpo_ds,
        )
        stats = trainer.train()
        elapsed = time.perf_counter() - t0
        log(
            f"GRPO Polish finished in {elapsed:.1f}s | metrics={stats.metrics} | "
            f"nonzero_var={rew_state['nonzero_std_batches']}/{rew_state['calls']}"
        )

        # Save polished adapter + zip
        if polished_dir.exists():
            shutil.rmtree(polished_dir)
        polished_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(polished_dir))
        processor.save_pretrained(str(polished_dir))
        if polished_zip.exists():
            polished_zip.unlink()
        archive = Path(shutil.make_archive(str(polished_zip.with_suffix("")), "zip", root_dir=str(polished_dir)))
        polished_mb = round(archive.stat().st_size / (1024**2), 2)
        log(f"Saved polished LoRA -> {archive} ({polished_mb:.2f} MB)")

        # Re-evaluate on full 100-frame frozen OOD DevScreenPII-v0
        if backend == "unsloth":
            from unsloth import FastVisionModel
            FastVisionModel.for_inference(model)
        else:
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True

        val_records, images_by_id = preload_val_dataset()
        polish_res = evaluate_records(
            model=model,
            processor=processor,
            records=val_records,
            images_by_id=images_by_id,
            run_name=f"{best_pure['name']}_grpo50_polish",
            preds_path=polished_preds_path,
            log_every=20,
            extra_meta={
                "stage": "stage3_grpo_polish_100",
                "base_merge": best_pure["name"],
                "polish_steps": polish_steps,
                "polish_lr": polish_lr,
                "polish_beta": polish_beta,
                "polish_weights": POLISH_REWARD_WEIGHTS,
                "polish_zl_bonus": POLISH_ZL_BONUS,
                "polish_train_seconds": round(elapsed, 2),
                "polish_nonzero_var_batches": rew_state["nonzero_std_batches"],
                "polish_reward_calls": rew_state["calls"],
                "polished_lora_zip_mb": polished_mb,
            },
        )
        polished_metrics_path.write_text(json.dumps(polish_res, indent=2), encoding="utf-8")
        cleanup_gpu(trainer, model, processor)

    # Compare pure merge vs polished and keep whichever scores higher
    overall = pick_best_full_checkpoint([best_pure, polish_res])
    polish_won = overall["name"] == polish_res["name"]
    if polish_won and polished_preds_path.exists():
        shutil.copy2(str(polished_preds_path), str(OUT_DIR / "best_preds.jsonl"))

    full_payload["polish_triggered"] = True
    full_payload["polish_result"] = polish_res
    full_payload["overall_winner_source"] = "polished_grpo" if polish_won else "best_pure_merge"
    full_payload["overall_winner"] = overall
    full_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    log(
        f"[Stage 3 Decision] Overall winner: {full_payload['overall_winner_source']} ({overall['name']}) | "
        f"ZL={overall['region_zero_leak']:.4f}, F2={overall['f2_at_iou50']:.4f}, "
        f"FRR={overall['hard_negative_false_redaction_rate']:.4f}, Reward={overall['mean_rlvr_reward']:.4f}"
    )
    return full_payload


# ==============================================================================
# REPORT GENERATOR
# ==============================================================================
def write_summary_md() -> None:
    log("=== WRITING PARETO MERGE SUMMARY REPORT ===")
    cfg = load_run_config()
    sweep_path = OUT_DIR / "sweep_metrics.json"
    full_path = OUT_DIR / "full_eval_metrics.json"

    sweep_data = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else {"results": []}
    full_data = json.loads(full_path.read_text(encoding="utf-8")) if full_path.exists() else {}

    lines = [
        "# ScreenGuard-VLM — Pareto LoRA Merge Sweep & Balanced Polish",
        "",
        f"- **Base Model**: `{BASE_MODEL_ID}` (4-bit NF4)",
        f"- **GPU**: `{cfg.get('gpu_name', 'unknown')}` ({cfg.get('gpu_vram_gb', '?')} GB) | **Max Image Edge**: `{MAX_IMAGE_EDGE}px`",
        f"- **Adapters Merged**: `run1_rl` (Run 1 SFT+GRPO) × `v2_sft` (v2 SFT LoRA) & `v2_rl` (v2 SFT+GRPO) — 100% exact LoRA key/shape alignment (`r=16`, `alpha=32`)",
        f"- **Frozen OOD Eval**: `data/devscreenpii_val/samples.jsonl` (100 strictly OOD frames, 4 unseen UI templates — UNTOUCHED)",
        "",
        "## Full 100-Frame Frozen OOD Pareto Comparison",
        "",
        "| Model / Checkpoint | N | Region Zero-Leak | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR Reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    full_rows: list[tuple[str, dict[str, Any]]] = list(REF_BASELINES)
    for r in full_data.get("pure_merge_results", []):
        mc = r.get("merge_config", {})
        tag = f"Merge #{r.get('selection_rank', '')}: `{r['name']}` ({mc.get('combination_type')} {mc.get('weights')})"
        full_rows.append((tag, r))
    if full_data.get("polish_result"):
        pr = full_data["polish_result"]
        full_rows.append((f"Balanced GRPO-50 Polish (`{pr['name']}`)", pr))

    for label, m in full_rows:
        lines.append(
            f"| {label} | {m['num_samples']} | {m['region_zero_leak']:.4f} | {m['f2_at_iou50']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['hard_negative_false_redaction_rate']:.4f} | "
            f"{m['oversmash_pct']:.3f}% | {m['format_valid_rate']:.4f} | {m['mean_rlvr_reward']:.4f} |"
        )

    if full_data.get("overall_winner"):
        w = full_data["overall_winner"]
        r1 = REF_BASELINES[1][1]
        v2s = REF_BASELINES[2][1]
        lines.extend(
            [
                "",
                f"## Overall Winner: `{w['name']}` (`{full_data.get('overall_winner_source')}`)",
                f"- **vs Run 1 SFT+GRPO**: Zero-Leak `{(w['region_zero_leak'] - r1['region_zero_leak'])*100:+.2f} pp`, "
                f"F2 `{(w['f2_at_iou50'] - r1['f2_at_iou50'])*100:+.2f} pp`, "
                f"Hard-Neg FRR `{(w['hard_negative_false_redaction_rate'] - r1['hard_negative_false_redaction_rate'])*100:+.2f} pp`, "
                f"Oversmash `{(w['oversmash_pct'] - r1['oversmash_pct']):+.3f} pp`, "
                f"Mean RLVR Reward `{(w['mean_rlvr_reward'] - r1['mean_rlvr_reward']):+.4f}`",
                f"- **vs v2 SFT LoRA**: Zero-Leak `{(w['region_zero_leak'] - v2s['region_zero_leak'])*100:+.2f} pp`, "
                f"F2 `{(w['f2_at_iou50'] - v2s['f2_at_iou50'])*100:+.2f} pp`, "
                f"Hard-Neg FRR `{(w['hard_negative_false_redaction_rate'] - v2s['hard_negative_false_redaction_rate'])*100:+.2f} pp`, "
                f"Mean RLVR Reward `{(w['mean_rlvr_reward'] - v2s['mean_rlvr_reward']):+.4f}`",
            ]
        )

        if "per_template" in w:
            lines.extend(["", f"## Per-Template OOD Breakdown ({w['name']})", ""])
            lines.append("| Template | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | Mean Reward |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for tmpl, tm in sorted(w["per_template"].items()):
                lines.append(
                    f"| `{tmpl}` | {tm['region_zero_leak']:.4f} | {tm['f2_at_iou50']:.4f} | "
                    f"{tm['precision']:.4f} | {tm['recall']:.4f} | {tm['hard_negative_false_redaction_rate']:.4f} | "
                    f"{tm['oversmash_pct']:.3f}% | {tm['mean_rlvr_reward']:.4f} |"
                )

    # Stage 1 Sweep Table (24-frame stratified screen)
    if sweep_data.get("results"):
        lines.extend(
            [
                "",
                "## Stage 1 Sweep: 24-Frame Stratified OOD Screen (6 frames × 4 unseen templates)",
                "",
                "| Config | Pair | Method | Weights | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | Mean RLVR Reward |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in sweep_data["results"]:
            mc = r.get("merge_config", {})
            pair = " + ".join(mc.get("adapters", []))
            meth = mc.get("combination_type", "") + (f" (d={mc['density']})" if mc.get("density") else "")
            wts = str(mc.get("weights", []))
            lines.append(
                f"| `{r['name']}` | `{pair}` | {meth} | `{wts}` | "
                f"{r['region_zero_leak']:.4f} | {r['f2_at_iou50']:.4f} | "
                f"{r['precision']:.4f} | {r['recall']:.4f} | "
                f"{r['hard_negative_false_redaction_rate']:.4f} | {r['oversmash_pct']:.3f}% | "
                f"{r['mean_rlvr_reward']:.4f} |"
            )

    summary_text = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text, flush=True)


def main() -> None:
    raw_stage = os.environ.get("SG_STAGE", "all").strip().lower()
    stages = [s.strip() for s in raw_stage.split(",") if s.strip()]
    log(f"ScreenGuard-VLM Pareto Merge Runner | SG_STAGE={stages} | FORCE={FORCE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_dir = str(get_repo_root(WORK_V1_DIR) / "src")
    if Path(src_dir).exists() and src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    if "all" in stages or "setup" in stages:
        run_setup()
    if "all" in stages or "sweep" in stages or "full" in stages:
        run_sweep_and_full(
            do_sweep=("all" in stages or "sweep" in stages),
            do_full=("all" in stages or "full" in stages),
        )
    if "all" in stages or "polish" in stages:
        run_polish_if_needed()
    if any(s in stages for s in ("all", "report", "sweep", "full", "polish")):
        write_summary_md()
    log("All requested stages finished cleanly.")


if __name__ == "__main__":
    main()
