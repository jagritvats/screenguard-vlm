"""ScreenGuard-VLM v2 (Contextual Integrity & Hard-Negative Precision Upgrade) Colab Runner.

Stages (controlled via env var SG_STAGE, default 'all'):
  - setup  : Unzip screenguard_v2_colab_bundle.zip into /content/sg_v2_work and install deps.
  - sft    : Stage 1 lighter LoRA SFT on train_v2 (600 frames incl. HN-only empty frames) + OOD eval.
  - rl     : Stage 2 sharper Contextual-Integrity TRL Vision GRPO-RLVR (hn_weight=0.90) + OOD eval.
  - export : Stage 3 pack sft_lora.zip & rl_lora.zip + conditional Q4_K_M GGUF & Modelfile export.
  - report : Generate /content/sg_v2_out/summary.md comparing Zero-Shot vs Run 1 vs v2 SFT vs v2 RLVR.
  - all    : Run setup -> sft -> rl -> export -> report.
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

BUNDLE_ZIP = Path("/content/screenguard_v2_colab_bundle.zip")
WORK_DIR = Path("/content/sg_v2_work")
OUT_DIR = Path("/content/sg_v2_out")
RUN_CONFIG_PATH = OUT_DIR / "run_config.json"

MAX_IMAGE_EDGE = int(os.environ.get("SG_MAX_IMAGE_EDGE", "1024"))
SEED = int(os.environ.get("SG_SEED", "202602"))
FORCE = os.environ.get("SG_FORCE", "0") == "1"

# v2 Sharper Contextual-Integrity GRPO reward weights
HN_WEIGHT_V2 = float(os.environ.get("SG_HN_WEIGHT", "0.90"))
V2_REWARD_WEIGHTS: dict[str, float] = {
    "format": 0.20,
    "f2": 0.80,
    "hard_negative": HN_WEIGHT_V2,
    "overblur": 1.50,
}

# Frozen reference baselines on identical 100-frame OOD DevScreenPII-v0
REF_ZERO_SHOT = {
    "num_samples": 100,
    "region_zero_leak": 0.1800,
    "f2_at_iou50": 0.7038,
    "precision": 0.7061,
    "recall": 0.7032,
    "hard_negative_false_redaction_rate": 0.1360,
    "oversmash_pct": 1.178,
    "format_valid_rate": 1.0000,
    "mean_rlvr_reward": 0.6700,
}
REF_RUN1_RLVR = {
    "num_samples": 100,
    "region_zero_leak": 0.5700,
    "f2_at_iou50": 0.8874,
    "precision": 0.8439,
    "recall": 0.8989,
    "hard_negative_false_redaction_rate": 0.2107,
    "oversmash_pct": 0.503,
    "format_valid_rate": 1.0000,
    "mean_rlvr_reward": 0.7735,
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


def get_repo_root() -> Path:
    if (WORK_DIR / "pyproject.toml").exists():
        return WORK_DIR
    if WORK_DIR.exists():
        for p in WORK_DIR.iterdir():
            if p.is_dir() and (p / "pyproject.toml").exists():
                return p
    return WORK_DIR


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


# ==============================================================================
# STAGE: SETUP
# ==============================================================================
def run_setup() -> None:
    log("=== STAGE: SETUP (v2) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    repo_root = get_repo_root()
    if os.environ.get("SG_FORCE_UNZIP", "0") == "1" or not (repo_root / "data" / "train_v2" / "samples.jsonl").exists():
        if not BUNDLE_ZIP.exists():
            raise FileNotFoundError(f"Missing v2 bundle zip at {BUNDLE_ZIP}")
        log(f"Extracting {BUNDLE_ZIP} -> {WORK_DIR} ...")
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            zf.extractall(WORK_DIR)
        repo_root = get_repo_root()
    log(f"Repo root: {repo_root}")

    train_jsonl = repo_root / "data" / "train_v2" / "samples.jsonl"
    val_jsonl = repo_root / "data" / "devscreenpii_val" / "samples.jsonl"
    assert train_jsonl.exists(), f"Missing {train_jsonl}"
    assert val_jsonl.exists(), f"Missing {val_jsonl}"
    n_train = sum(1 for l in train_jsonl.open(encoding="utf-8") if l.strip())
    n_val = sum(1 for l in val_jsonl.open(encoding="utf-8") if l.strip())
    log(f"Verified datasets: train_v2={n_train}, devscreenpii_val(OOD)={n_val}")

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
    log(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {gpu_name} ({vram_gb:.1f} GB)")
    log(f"transformers={transformers.__version__} | trl={trl.__version__} | peft={peft.__version__} | bnb={bitsandbytes.__version__}")
    log(f"screenguard={screenguard.__file__}")

    unsloth_ok = False
    try:
        import unsloth  # noqa: F401
        from unsloth import FastVisionModel  # noqa: F401
        unsloth_ok = True
        log(f"unsloth imported successfully: {getattr(unsloth, '__version__', 'ok')}")
    except Exception as exc:
        log(f"unsloth unavailable ({type(exc).__name__}: {exc}); will use native HF backend.")

    cfg = load_run_config()
    cfg.update(
        {
            "version": "v2",
            "setup_done": True,
            "unsloth_importable": unsloth_ok,
            "max_image_edge": MAX_IMAGE_EDGE,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "trl_version": trl.__version__,
            "gpu_name": gpu_name,
            "gpu_vram_gb": round(vram_gb, 2),
            "v2_reward_weights": V2_REWARD_WEIGHTS,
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


def build_target_json(rec: dict[str, Any]) -> str:
    from screenguard.schema import RedactionBox, RedactionResult

    return RedactionResult(
        policy_profile=rec["policy_profile"],
        boxes=[
            RedactionBox(
                bbox_2d=s["bbox_2d"],
                label=s["label"],
                placeholder=s["placeholder"],
                confidence=1.0,
            )
            for s in rec["secrets"]
        ],
    ).to_json()


def build_prompt_messages(policy_profile: str, include_image_placeholder: bool = True) -> list[dict[str, Any]]:
    user_content: list[dict[str, Any]] = []
    if include_image_placeholder:
        user_content.append({"type": "image"})
    user_content.append({"type": "text", "text": build_user_text(policy_profile)})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def build_full_messages(policy_profile: str, target_json: str) -> list[dict[str, Any]]:
    return build_prompt_messages(policy_profile, include_image_placeholder=True) + [
        {"role": "assistant", "content": [{"type": "text", "text": target_json}]},
    ]


# ==============================================================================
# MODEL LOADING (AUTO BF16 ON A100/H100 >=38GB, 4-BIT ON L4 <38GB)
# ==============================================================================
def _get_candidate_models(vram_gb: float, unsloth_ok: bool) -> list[tuple[str, str, bool]]:
    """Return list of (backend, model_id, load_in_4bit)."""
    env_4bit = os.environ.get("SG_LOAD_4BIT")
    prefer_bf16 = (vram_gb >= 38.0) if env_4bit is None else (env_4bit == "0")

    cands: list[tuple[str, str, bool]] = []
    if prefer_bf16:
        if unsloth_ok:
            cands.append(("unsloth", "unsloth/Qwen3-VL-4B-Instruct", False))
            cands.append(("unsloth", "Qwen/Qwen3-VL-4B-Instruct", False))
            cands.append(("unsloth", "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit", True))
        cands.append(("hf_bf16", "Qwen/Qwen3-VL-4B-Instruct", False))
        cands.append(("hf_bnb", "Qwen/Qwen3-VL-4B-Instruct", True))
    else:
        if unsloth_ok:
            cands.append(("unsloth", "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit", True))
            cands.append(("unsloth", "Qwen/Qwen3-VL-4B-Instruct", True))
        cands.append(("hf_bnb", "Qwen/Qwen3-VL-4B-Instruct", True))
    return cands


def _load_one_candidate(backend: str, model_id: str, load_in_4bit: bool, adapter_path: Path | None = None):
    import torch

    if backend == "unsloth":
        from unsloth import FastVisionModel

        log(f"Loading via Unsloth FastVisionModel: {model_id} (4bit={load_in_4bit}, adapter={adapter_path})")
        load_target = str(adapter_path) if adapter_path is not None else model_id
        model, processor = FastVisionModel.from_pretrained(
            model_name=load_target,
            load_in_4bit=load_in_4bit,
            use_gradient_checkpointing="unsloth",
        )
        return model, processor, "unsloth", model_id, load_in_4bit

    if backend in ("hf_bf16", "hf_bnb"):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from peft import PeftModel

        log(f"Loading via HF AutoModelForImageTextToText: {model_id} (4bit={load_in_4bit}, adapter={adapter_path})")
        processor = AutoProcessor.from_pretrained(
            str(adapter_path) if (adapter_path and (adapter_path / "preprocessor_config.json").exists()) else model_id,
            trust_remote_code=False,
        )
        kwargs: dict[str, Any] = dict(device_map="auto", torch_dtype=torch.bfloat16)
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        return model, processor, backend, model_id, load_in_4bit

    raise ValueError(f"Unknown backend: {backend}")


def load_base_or_adapter_model(adapter_path: Path | None = None):
    cfg = load_run_config()
    if "model_id" in cfg and "backend" in cfg and "load_in_4bit" in cfg:
        candidates = [(cfg["backend"], cfg["model_id"], bool(cfg["load_in_4bit"]))]
    else:
        candidates = _get_candidate_models(get_vram_gb(), cfg.get("unsloth_importable", True))

    last_err: Exception | None = None
    for backend, model_id, load_in_4bit in candidates:
        try:
            model, processor, used_backend, used_model_id, used_4bit = _load_one_candidate(
                backend, model_id, load_in_4bit, adapter_path=adapter_path
            )
            _test_msgs = build_prompt_messages("strict_cua")
            _txt = processor.apply_chat_template(_test_msgs, tokenize=False, add_generation_prompt=True)
            assert isinstance(_txt, str) and len(_txt) > 10
            if "model_id" not in cfg:
                cfg["model_id"] = used_model_id
                cfg["backend"] = used_backend
                cfg["load_in_4bit"] = used_4bit
                save_run_config(cfg)
            log(f"Loaded model={used_model_id} backend={used_backend} load_in_4bit={used_4bit}")
            return model, processor, used_backend, used_model_id
        except Exception as exc:
            last_err = exc
            log(f"Candidate ({backend}, {model_id}, 4bit={load_in_4bit}) failed: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    raise RuntimeError(f"All model candidates failed! Last error: {last_err}") from last_err


def prepare_for_inference(model, backend: str) -> None:
    if backend == "unsloth":
        from unsloth import FastVisionModel
        FastVisionModel.for_inference(model)
    else:
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True


def prepare_for_training(model, backend: str) -> None:
    if backend == "unsloth":
        from unsloth import FastVisionModel
        FastVisionModel.for_training(model)
    else:
        model.train()
        if hasattr(model, "config"):
            model.config.use_cache = False
    has_grad = any(p.requires_grad for p in model.parameters())
    if not has_grad:
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)


def cleanup_gpu(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# INFERENCE & FROZEN OOD EVALUATION (STRICTLY APPLES-TO-APPLES)
# ==============================================================================
def prepare_single_inputs(processor, image, prompt_text: str, device):
    inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items()}


def generate_greedy(model, processor, image, policy_profile: str, max_new_tokens: int = 640) -> str:
    import torch

    msgs = build_prompt_messages(policy_profile)
    prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    inputs = prepare_single_inputs(processor, image, prompt_text, device)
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


def evaluate_ood(
    model,
    processor,
    backend: str,
    model_id: str,
    stage_name: str,
    metrics_path: Path,
    preds_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from screenguard.eval import evaluate_dataset, load_jsonl
    from screenguard.rewards import combined_reward, format_reward

    repo_root = get_repo_root()
    val_dir = repo_root / "data" / "devscreenpii_val"
    val_records = load_jsonl(val_dir / "samples.jsonl")
    assert len(val_records) == 100, f"Expected 100 OOD val frames, got {len(val_records)}"

    prepare_for_inference(model, backend)

    preds_by_id: dict[str, str] = {}
    if preds_path.exists() and not FORCE:
        for line in preds_path.open("r", encoding="utf-8"):
            line = line.strip()
            if line:
                row = json.loads(line)
                preds_by_id[str(row["id"])] = str(row["completion"])
        if preds_by_id:
            log(f"[{stage_name}] Resuming OOD eval with {len(preds_by_id)}/{len(val_records)} cached predictions.")

    t0 = time.perf_counter()
    new_count = 0
    for idx, rec in enumerate(val_records, start=1):
        sid = str(rec["id"])
        if sid in preds_by_id:
            continue
        img = load_resized_image(val_dir / rec["image_path"], MAX_IMAGE_EDGE)
        pred_text = generate_greedy(model, processor, img, rec["policy_profile"])
        preds_by_id[sid] = pred_text
        new_count += 1

        if new_count % 10 == 0 or idx == len(val_records):
            with preds_path.open("w", encoding="utf-8") as fh:
                for r in val_records:
                    rid = str(r["id"])
                    if rid in preds_by_id:
                        fh.write(json.dumps({"id": rid, "completion": preds_by_id[rid]}, ensure_ascii=False) + "\n")
            elapsed = time.perf_counter() - t0
            rate = new_count / max(1e-6, elapsed)
            gt = [s["bbox_2d"] for s in rec["secrets"]]
            hn = [h["bbox_2d"] for h in rec["hard_negatives"]]
            rew = combined_reward(pred_text, gt_boxes=gt, hard_neg_boxes=hn)
            log(
                f"[{stage_name}] Eval {idx}/{len(val_records)} ({rate:.2f} img/s) | "
                f"last_id={sid} fmt={rew['format']:.0f} f2={rew['f2']:.2f} "
                f"hn={rew['hard_negative_penalty']:.2f} tot={rew['total']:.2f}"
            )

    with preds_path.open("w", encoding="utf-8") as fh:
        for r in val_records:
            rid = str(r["id"])
            fh.write(json.dumps({"id": rid, "completion": preds_by_id[rid]}, ensure_ascii=False) + "\n")

    metrics = evaluate_dataset(val_records, preds_by_id, iou_threshold=0.5)
    fmt_scores = []
    reward_totals = []
    reward_totals_v2 = []
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in val_records:
        sid = str(rec["id"])
        pred_text = preds_by_id[sid]
        gt = [s["bbox_2d"] for s in rec["secrets"]]
        hn = [h["bbox_2d"] for h in rec["hard_negatives"]]
        fmt_scores.append(format_reward(pred_text))
        reward_totals.append(combined_reward(pred_text, gt_boxes=gt, hard_neg_boxes=hn)["total"])
        reward_totals_v2.append(
            combined_reward(pred_text, gt_boxes=gt, hard_neg_boxes=hn, weights=V2_REWARD_WEIGHTS)["total"]
        )
        by_template[rec["template"]].append(rec)

    per_template_metrics = {}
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
        per_template_metrics[tmpl] = {
            **tm.to_dict(),
            "mean_rlvr_reward": round(sum(t_rews) / len(t_rews), 6),
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v2",
        "stage": stage_name,
        "model_id": model_id,
        "backend": backend,
        "max_image_edge": MAX_IMAGE_EDGE,
        "split": "devscreenpii_val_ood",
        "eval_seconds": round(time.perf_counter() - t0, 2),
        "format_valid_rate": round(sum(fmt_scores) / len(fmt_scores), 6),
        "mean_rlvr_reward": round(sum(reward_totals) / len(reward_totals), 6),
        "mean_rlvr_reward_v2": round(sum(reward_totals_v2) / len(reward_totals_v2), 6),
        **metrics.to_dict(),
        "per_template": per_template_metrics,
        **(extra_meta or {}),
    }

    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(
        f"=== [{stage_name}] OOD SUMMARY (N={summary['num_samples']}) ===\n"
        f"  Region Zero-Leak : {summary['region_zero_leak']:.4f}\n"
        f"  F2@IoU>=0.5      : {summary['f2_at_iou50']:.4f} (Prec={summary['precision']:.4f}, Rec={summary['recall']:.4f})\n"
        f"  Hard-Neg FRR     : {summary['hard_negative_false_redaction_rate']:.4f} "
        f"({summary['total_hard_negative_hits']}/{summary['total_hard_negatives']})\n"
        f"  Oversmash %      : {summary['oversmash_pct']:.3f}%\n"
        f"  JSON Valid Rate  : {summary['format_valid_rate']:.4f}\n"
        f"  Mean RLVR Reward : {summary['mean_rlvr_reward']:.4f} (v2-weighted: {summary['mean_rlvr_reward_v2']:.4f})"
    )
    return summary


# ==============================================================================
# COMPLETION-MASKED VISION COLLATOR
# ==============================================================================
class VisionCompletionCollator:
    def __init__(self, processor):
        self.processor = processor
        self.tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.assist_marker_ids = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self._logged_sanity = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        texts = []
        images = []
        for f in features:
            img = load_resized_image(Path(f["image_path"]), MAX_IMAGE_EDGE)
            msgs = build_full_messages(f["policy_profile"], f["target_json"])
            text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            texts.append(text)
            images.append(img)

        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        m_len = len(self.assist_marker_ids)

        for i in range(input_ids.size(0)):
            ids_list = input_ids[i].tolist()
            assist_start = -1
            for j in range(len(ids_list) - m_len, -1, -1):
                if ids_list[j : j + m_len] == self.assist_marker_ids:
                    assist_start = j + m_len
                    break
            if assist_start > 0:
                labels[i, :assist_start] = -100
            else:
                labels[i, :-128] = -100
            if self.pad_id is not None:
                labels[i, input_ids[i] == self.pad_id] = -100

        batch["labels"] = labels

        if not self._logged_sanity:
            self._logged_sanity = True
            valid_mask = labels[0] != -100
            n_valid = int(valid_mask.sum().item())
            decoded = self.tok.decode(input_ids[0][valid_mask], skip_special_tokens=False)
            log(f"[SFT Collator Sanity] total_tokens={input_ids.shape[1]}, supervised_tokens={n_valid}")
            log(f"[SFT Collator Sanity] supervised_preview={decoded[:180]!r}")

        return batch


# ==============================================================================
# STAGE 1: LIGHTER LORA SFT ON TRAIN_V2 (600 FRAMES)
# ==============================================================================
def attach_lora(model, backend: str, r: int = 16, lora_alpha: int = 32):
    if backend == "unsloth":
        from unsloth import FastVisionModel

        return FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            random_state=SEED,
        )

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if backend == "hf_bnb":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    return get_peft_model(model, lora_cfg)


def run_sft() -> dict[str, Any]:
    log("=== STAGE 1: LIGHTER LORA SFT ON TRAIN_V2 ===")
    sft_lora_dir = OUT_DIR / "sft_lora"
    metrics_path = OUT_DIR / "sft_metrics.json"
    preds_path = OUT_DIR / "sft_preds.jsonl"

    if metrics_path.exists() and (sft_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found existing v2 SFT adapter & {metrics_path}; skipping Stage 1.")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    import torch
    from transformers import Trainer, TrainingArguments
    from screenguard.eval import load_jsonl

    seed_everything(SEED)
    repo_root = get_repo_root()
    train_dir = repo_root / "data" / "train_v2"
    train_records = load_jsonl(train_dir / "samples.jsonl")
    n_empty = sum(1 for r in train_records if not r["secrets"])
    log(f"Loaded train_v2: N={len(train_records)} (empty HN-only frames={n_empty})")

    sft_items = [
        {
            "id": rec["id"],
            "image_path": str(train_dir / rec["image_path"]),
            "policy_profile": rec["policy_profile"],
            "target_json": build_target_json(rec),
        }
        for rec in train_records
    ]

    if (sft_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found trained v2 SFT LoRA at {sft_lora_dir}; running OOD eval only.")
        model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=sft_lora_dir)
        summary = evaluate_ood(
            model, processor, backend, model_id,
            stage_name="v2_sft",
            metrics_path=metrics_path,
            preds_path=preds_path,
        )
        cleanup_gpu(model, processor)
        return summary

    model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=None)
    model = attach_lora(model, backend, r=16, lora_alpha=32)
    model.print_trainable_parameters()
    prepare_for_training(model, backend)

    sft_epochs = float(os.environ.get("SG_SFT_EPOCHS", "1.2"))
    sft_lr = float(os.environ.get("SG_SFT_LR", "1.2e-4"))
    sft_ckpt_dir = OUT_DIR / "sft_checkpoints"
    sft_ckpt_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.is_bf16_supported()
    collator = VisionCompletionCollator(processor)

    # Larger microbatch on A100/H100 for speed while keeping eff_batch=8
    vram_gb = get_vram_gb()
    bs = 4 if vram_gb >= 38.0 else 2
    grad_accum = max(1, 8 // bs)

    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(sft_ckpt_dir),
        num_train_epochs=sft_epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=sft_lr,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",
        logging_steps=5,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        seed=SEED,
    )
    if backend != "unsloth":
        ta_kwargs["gradient_checkpointing"] = True
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=sft_items,
        data_collator=collator,
    )

    log(f"Starting v2 SFT: N={len(sft_items)}, epochs={sft_epochs}, bs={bs}x{grad_accum}=8, lr={sft_lr}, bf16={use_bf16}")
    t0 = time.perf_counter()
    train_result = trainer.train()
    sft_time = time.perf_counter() - t0
    log(f"v2 SFT finished in {sft_time:.1f}s | metrics={train_result.metrics}")

    sft_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_lora_dir))
    processor.save_pretrained(str(sft_lora_dir))
    log(f"Saved v2 SFT LoRA adapter -> {sft_lora_dir}")

    summary = evaluate_ood(
        model, processor, backend, model_id,
        stage_name="v2_sft",
        metrics_path=metrics_path,
        preds_path=preds_path,
        extra_meta={
            "train_split": "train_v2",
            "train_count": len(sft_items),
            "train_empty_frames": n_empty,
            "sft_epochs": sft_epochs,
            "sft_lr": sft_lr,
            "sft_train_seconds": round(sft_time, 2),
            "sft_train_loss": round(float(train_result.metrics.get("train_loss", 0.0)), 6),
        },
    )
    cleanup_gpu(trainer, model, processor)
    return summary


# ==============================================================================
# STAGE 2: SHARPER CONTEXTUAL-INTEGRITY TRL VISION GRPO-RLVR
# ==============================================================================
def _make_v2_grpo_reward_func():
    from screenguard.rewards import combined_reward, match_boxes
    from screenguard.schema import RedactionResult

    zl_bonus = float(os.environ.get("SG_ZL_BONUS", "0.25"))
    state = {"calls": 0, "total_rews": [], "hn_hits": 0, "hn_checks": 0, "nonzero_std_batches": 0, "zl_hits": 0}

    def v2_grpo_reward_func(
        completions,
        gt_boxes,
        hard_neg_boxes=None,
        **kwargs,
    ) -> list[float]:
        hn_list = hard_neg_boxes if hard_neg_boxes is not None else [[] for _ in completions]
        rewards: list[float] = []
        for comp, gt, hn in zip(completions, gt_boxes, hn_list):
            if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
                text = str(comp[-1].get("content", ""))
            else:
                text = str(comp)
            bd = combined_reward(text, gt_boxes=gt, hard_neg_boxes=hn, weights=V2_REWARD_WEIGHTS)
            tot = bd["total"]
            if bd["format"] > 0.0 and zl_bonus > 0.0:
                parsed = RedactionResult.from_json(text)
                pred_boxes = parsed.boxes
                if len(gt) == 0:
                    is_zl = len(pred_boxes) == 0
                else:
                    is_zl = len(match_boxes(pred_boxes, gt, iou_threshold=0.5)) == len(gt)
                if is_zl:
                    tot += zl_bonus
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
        if state["calls"] % 15 == 0:
            recent = state["total_rews"][-60:]
            m_r = sum(recent) / max(1, len(recent))
            s_r = math.sqrt(sum((x - m_r) ** 2 for x in recent) / max(1, len(recent)))
            log(
                f"[GRPO-v2 Reward Call #{state['calls']}] recent_mean={m_r:.4f} recent_std={s_r:.4f} "
                f"nonzero_var_batches={state['nonzero_std_batches']}/{state['calls']} "
                f"zl_hits={state['zl_hits']} hn_hit_rate={state['hn_hits']}/{max(1, state['hn_checks'])}"
            )
        return rewards

    v2_grpo_reward_func.__name__ = "v2_contextual_integrity_reward"
    return v2_grpo_reward_func, state


def run_rl() -> dict[str, Any]:
    log("=== STAGE 2: SHARPER CONTEXTUAL-INTEGRITY TRL VISION GRPO-RLVR ===")
    sft_lora_dir = OUT_DIR / "sft_lora"
    rl_lora_dir = OUT_DIR / "rl_lora"
    metrics_path = OUT_DIR / "rl_metrics.json"
    preds_path = OUT_DIR / "rl_preds.jsonl"

    if metrics_path.exists() and (rl_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found existing v2 RL adapter & {metrics_path}; skipping Stage 2.")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    assert (sft_lora_dir / "adapter_config.json").exists(), f"Missing v2 SFT LoRA at {sft_lora_dir}"

    if (rl_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found trained v2 RL LoRA at {rl_lora_dir}; running OOD eval only.")
        model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=rl_lora_dir)
        summary = evaluate_ood(
            model, processor, backend, model_id,
            stage_name="v2_rl",
            metrics_path=metrics_path,
            preds_path=preds_path,
        )
        cleanup_gpu(model, processor)
        return summary

    import torch
    from datasets import Dataset, Image as HFImage
    from trl import GRPOConfig, GRPOTrainer
    from screenguard.eval import load_jsonl

    seed_everything(SEED + 1)
    repo_root = get_repo_root()
    train_dir = repo_root / "data" / "train_v2"
    train_records = load_jsonl(train_dir / "samples.jsonl")

    # Pre-save resized copies for GRPO HFImage loading so resolution matches SFT & Eval exactly
    resized_dir = OUT_DIR / "grpo_resized_imgs"
    resized_dir.mkdir(parents=True, exist_ok=True)
    for r in train_records:
        dst = resized_dir / f"{r['id']}.png"
        if not dst.exists():
            load_resized_image(train_dir / r["image_path"], MAX_IMAGE_EDGE).save(dst)

    # Balance prompt pool to emphasize contextual-integrity layouts & empty HN-only frames
    # (while retaining all 6 templates so nothing regresses)
    rng = random.Random(SEED + 1)
    hard_pool = [r for r in train_records if r["template"].startswith("train_")]
    base_pool = [r for r in train_records if not r["template"].startswith("train_")]
    rng.shuffle(hard_pool)
    rng.shuffle(base_pool)
    # 300 rich contextual-integrity frames + 180 classic frames = 480 high-signal GRPO pool
    grpo_records = hard_pool + base_pool[:180]
    rng.shuffle(grpo_records)
    log(
        f"GRPO-v2 dataset: N={len(grpo_records)} "
        f"(contextual_integrity={len(hard_pool)}, classic={len(grpo_records)-len(hard_pool)}, "
        f"empty_hn_only={sum(1 for r in grpo_records if not r['secrets'])})"
    )

    grpo_ds = Dataset.from_dict(
        {
            "id": [r["id"] for r in grpo_records],
            "image": [str(resized_dir / f"{r['id']}.png") for r in grpo_records],
            "policy_profile": [r["policy_profile"] for r in grpo_records],
            "gt_boxes": [[s["bbox_2d"] for s in r["secrets"]] for r in grpo_records],
            "hard_neg_boxes": [[h["bbox_2d"] for h in r["hard_negatives"]] for r in grpo_records],
            "prompt": [build_prompt_messages(r["policy_profile"]) for r in grpo_records],
        }
    ).cast_column("image", HFImage())

    model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=sft_lora_dir)
    prepare_for_training(model, backend)

    grpo_steps = int(os.environ.get("SG_GRPO_STEPS", "140"))
    grpo_lr = float(os.environ.get("SG_GRPO_LR", "1e-5"))
    grpo_beta = float(os.environ.get("SG_GRPO_BETA", "0.02"))
    grpo_temp = float(os.environ.get("SG_GRPO_TEMP", "1.0"))
    use_bf16 = torch.cuda.is_bf16_supported()
    grpo_out = OUT_DIR / "grpo_checkpoints"
    grpo_out.mkdir(parents=True, exist_ok=True)

    sig = inspect.signature(GRPOConfig.__init__)
    raw_cfg = dict(
        output_dir=str(grpo_out),
        learning_rate=grpo_lr,
        weight_decay=0.02,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=4,
        temperature=grpo_temp,
        beta=grpo_beta,
        max_prompt_length=1536,
        max_completion_length=512,
        max_steps=grpo_steps,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        seed=SEED + 1,
    )
    valid_cfg = {k: v for k, v in raw_cfg.items() if k in sig.parameters}
    grpo_args = GRPOConfig(**valid_cfg)

    reward_fn, rew_state = _make_v2_grpo_reward_func()
    log(
        f"Starting TRL Vision GRPOTrainer v2: max_steps={grpo_steps}, num_generations=4, "
        f"lr={grpo_lr}, beta={grpo_beta}, temp={grpo_temp}, weights={V2_REWARD_WEIGHTS}"
    )
    t0 = time.perf_counter()
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=grpo_ds,
    )
    stats = trainer.train()
    elapsed = time.perf_counter() - t0
    log(
        f"TRL Vision GRPO-v2 finished in {elapsed:.1f}s | metrics={stats.metrics} | "
        f"nonzero_var_batches={rew_state['nonzero_std_batches']}/{rew_state['calls']}"
    )

    rl_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(rl_lora_dir))
    processor.save_pretrained(str(rl_lora_dir))
    log(f"Saved v2 RLVR LoRA adapter -> {rl_lora_dir}")

    rl_meta = {
        "rl_method": "trl_vision_grpo_v2",
        "rl_steps": grpo_steps,
        "rl_lr": grpo_lr,
        "rl_beta": grpo_beta,
        "rl_temp": grpo_temp,
        "rl_reward_weights": V2_REWARD_WEIGHTS,
        "rl_train_seconds": round(elapsed, 2),
        "rl_train_metrics": stats.metrics,
        "rl_reward_calls": rew_state["calls"],
        "rl_nonzero_var_batches": rew_state["nonzero_std_batches"],
    }

    summary = evaluate_ood(
        model, processor, backend, model_id,
        stage_name="v2_rl",
        metrics_path=metrics_path,
        preds_path=preds_path,
        extra_meta=rl_meta,
    )
    cleanup_gpu(trainer, model, processor)
    return summary


# ==============================================================================
# STAGE 3: PACK LORAS + CONDITIONAL Q4_K_M GGUF & MODELFILE EXPORT
# ==============================================================================
def run_export() -> dict[str, Any]:
    log("=== STAGE 3: PACK ADAPTERS & CONDITIONAL GGUF EXPORT ===")
    status: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "packed_zips": {},
        "gguf_attempted": False,
        "gguf_succeeded": False,
        "gguf_files": [],
        "modelfile_created": False,
        "note": "",
    }

    # Always pack sft_lora.zip and rl_lora.zip
    for name in ("sft_lora", "rl_lora"):
        src = OUT_DIR / name
        if src.exists():
            archive = Path(shutil.make_archive(str(OUT_DIR / name), "zip", root_dir=str(src)))
            mb = round(archive.stat().st_size / (1024**2), 2)
            status["packed_zips"][f"{name}.zip"] = mb
            log(f"Packed {archive} ({mb:.2f} MB)")

    rl_metrics_path = OUT_DIR / "rl_metrics.json"
    sft_metrics_path = OUT_DIR / "sft_metrics.json"
    best_stage = "rl"
    best_metrics = json.loads(rl_metrics_path.read_text(encoding="utf-8")) if rl_metrics_path.exists() else None
    sft_metrics = json.loads(sft_metrics_path.read_text(encoding="utf-8")) if sft_metrics_path.exists() else None

    if best_metrics is None:
        status["note"] = "Missing rl_metrics.json; skipping GGUF export."
        (OUT_DIR / "export_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status

    # Check if v2 beats Run 1 on BOTH Region Zero-Leak and Hard-Neg FRR
    zl = float(best_metrics["region_zero_leak"])
    frr = float(best_metrics["hard_negative_false_redaction_rate"])
    beats_run1 = (zl > REF_RUN1_RLVR["region_zero_leak"]) and (frr < REF_RUN1_RLVR["hard_negative_false_redaction_rate"])
    force_export = os.environ.get("SG_FORCE_EXPORT", "0") == "1"

    # Also check if v2 SFT beat Run 1 even if RL didn't (for transparency, prefer RL adapter if RL beats Run 1)
    export_adapter = OUT_DIR / "rl_lora"
    if not beats_run1 and sft_metrics is not None:
        s_zl = float(sft_metrics["region_zero_leak"])
        s_frr = float(sft_metrics["hard_negative_false_redaction_rate"])
        if s_zl > REF_RUN1_RLVR["region_zero_leak"] and s_frr < REF_RUN1_RLVR["hard_negative_false_redaction_rate"]:
            beats_run1 = True
            best_stage = "sft"
            export_adapter = OUT_DIR / "sft_lora"
            zl, frr = s_zl, s_frr

    status["beats_run1_gate"] = beats_run1
    status["selected_adapter"] = best_stage
    status["selected_zero_leak"] = zl
    status["selected_hn_frr"] = frr

    if not beats_run1 and not force_export:
        status["note"] = (
            f"Export gate not met (ZL={zl:.4f} vs Run1={REF_RUN1_RLVR['region_zero_leak']:.4f}, "
            f"FRR={frr:.4f} vs Run1={REF_RUN1_RLVR['hard_negative_false_redaction_rate']:.4f}); keeping rl_lora.zip."
        )
        log(status["note"])
        (OUT_DIR / "export_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status

    status["gguf_attempted"] = True
    log(
        f"Export gate PASSED ({best_stage}: ZL={zl:.4f} > 0.57, FRR={frr:.4f} < 0.2107)! "
        f"Attempting Q4_K_M GGUF export from {export_adapter} ..."
    )

    gguf_dir = OUT_DIR / "gguf_export"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    model = processor = None
    try:
        model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=export_adapter)
        if backend == "unsloth" and hasattr(model, "save_pretrained_gguf"):
            model.save_pretrained_gguf(
                str(gguf_dir),
                processor,
                quantization_method="q4_k_m",
            )
            gguf_files = sorted(
                [p for p in gguf_dir.rglob("*.gguf")] + [p for p in OUT_DIR.glob("*.gguf")]
            )
            # Also check current working directory where unsloth sometimes drops GGUF files
            cwd_ggufs = [p for p in Path.cwd().glob("*q4_k_m*.gguf")] + [p for p in Path.cwd().glob("*mmproj*.gguf")]
            for p in cwd_ggufs:
                dst = gguf_dir / p.name
                if not dst.exists():
                    shutil.move(str(p), str(dst))
            gguf_files = sorted(gguf_dir.rglob("*.gguf"))

            if gguf_files:
                status["gguf_succeeded"] = True
                status["gguf_files"] = [
                    {"name": p.name, "path": str(p), "size_mb": round(p.stat().st_size / (1024**2), 2)}
                    for p in gguf_files
                ]
                main_gguf = next((p for p in gguf_files if "mmproj" not in p.name.lower()), gguf_files[0])
                modelfile_text = (
                    f"FROM ./{main_gguf.name}\n"
                    f'SYSTEM """{SYSTEM_PROMPT}"""\n'
                    "PARAMETER temperature 0.0\n"
                    "PARAMETER num_ctx 4096\n"
                )
                (gguf_dir / "Modelfile").write_text(modelfile_text, encoding="utf-8")
                status["modelfile_created"] = True
                status["note"] = f"Exported {len(gguf_files)} GGUF file(s) + Modelfile cleanly."
                log(status["note"])
            else:
                status["note"] = "save_pretrained_gguf completed without producing *.gguf files; keeping rl_lora.zip."
                log(status["note"])
        else:
            status["note"] = f"Backend {backend} does not expose save_pretrained_gguf; keeping rl_lora.zip."
            log(status["note"])
    except Exception as exc:
        status["note"] = (
            f"Unsloth Qwen3-VL vision GGUF export unavailable/unsupported ({type(exc).__name__}: {str(exc)[:350]}); "
            "gracefully preserving rl_lora.zip."
        )
        log(status["note"])
        traceback.print_exc(limit=3)
    finally:
        if model is not None:
            cleanup_gpu(model, processor)

    (OUT_DIR / "export_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


# ==============================================================================
# REPORT GENERATOR (ZERO-SHOT vs RUN 1 vs V2 SFT vs V2 SFT+GRPO)
# ==============================================================================
def write_summary_md() -> None:
    log("=== WRITING V2 SUMMARY REPORT ===")
    cfg = load_run_config()
    rows: list[tuple[str, dict[str, Any]]] = [
        ("Zero-Shot (Run 1 Ref)", REF_ZERO_SHOT),
        ("Run 1 SFT+GRPO (Ref)", REF_RUN1_RLVR),
    ]
    for label, path in [
        ("v2 SFT (LoRA)", OUT_DIR / "sft_metrics.json"),
        ("v2 SFT + GRPO-RLVR", OUT_DIR / "rl_metrics.json"),
    ]:
        if path.exists():
            rows.append((label, json.loads(path.read_text(encoding="utf-8"))))

    lines = [
        "# ScreenGuard-VLM v2 — Contextual Integrity & Hard-Negative Precision Upgrade",
        "",
        f"- **Base Model**: `{cfg.get('model_id', 'unknown')}` (`backend={cfg.get('backend', 'unknown')}`, `4bit={cfg.get('load_in_4bit', 'unknown')}`)",
        f"- **GPU**: `{cfg.get('gpu_name', 'unknown')}` ({cfg.get('gpu_vram_gb', '?')} GB) | **Max Image Edge**: `{cfg.get('max_image_edge', MAX_IMAGE_EDGE)}px`",
        f"- **Train Split**: `data/train_v2/samples.jsonl` (600 frames, 6 train-only templates, ~14% HN-only empty frames, 100% OOD-disjoint)",
        f"- **Frozen OOD Eval**: `data/devscreenpii_val/samples.jsonl` (100 strictly OOD frames, 4 unseen UI templates — UNTOUCHED)",
        f"- **v2 GRPO Weights**: `{cfg.get('v2_reward_weights', V2_REWARD_WEIGHTS)}`",
        "",
        "## Frozen OOD Comparison Table (Strictly Apples-to-Apples)",
        "",
        "| Stage | N | Region Zero-Leak | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR Reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in rows:
        lines.append(
            f"| {label} | {m['num_samples']} | {m['region_zero_leak']:.4f} | {m['f2_at_iou50']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['hard_negative_false_redaction_rate']:.4f} | "
            f"{m['oversmash_pct']:.3f}% | {m['format_valid_rate']:.4f} | {m['mean_rlvr_reward']:.4f} |"
        )

    if len(rows) >= 3:
        last_label, last = rows[-1]
        r1 = REF_RUN1_RLVR
        zs = REF_ZERO_SHOT
        lines.extend(
            [
                "",
                f"## Delta ({last_label} vs Run 1 SFT+GRPO)",
                f"- **Region Zero-Leak**: {(last['region_zero_leak'] - r1['region_zero_leak'])*100:+.2f} pp",
                f"- **F2@IoU>=0.5**: {(last['f2_at_iou50'] - r1['f2_at_iou50'])*100:+.2f} pp",
                f"- **Precision**: {(last['precision'] - r1['precision'])*100:+.2f} pp",
                f"- **Recall**: {(last['recall'] - r1['recall'])*100:+.2f} pp",
                f"- **Hard-Neg FRR**: {(last['hard_negative_false_redaction_rate'] - r1['hard_negative_false_redaction_rate'])*100:+.2f} pp",
                f"- **Oversmash %**: {(last['oversmash_pct'] - r1['oversmash_pct']):+.3f} pp",
                f"- **Mean RLVR Reward**: {(last['mean_rlvr_reward'] - r1['mean_rlvr_reward']):+.4f}",
                "",
                f"## Delta ({last_label} vs Zero-Shot)",
                f"- **Region Zero-Leak**: {(last['region_zero_leak'] - zs['region_zero_leak'])*100:+.2f} pp",
                f"- **F2@IoU>=0.5**: {(last['f2_at_iou50'] - zs['f2_at_iou50'])*100:+.2f} pp",
                f"- **Hard-Neg FRR**: {(last['hard_negative_false_redaction_rate'] - zs['hard_negative_false_redaction_rate'])*100:+.2f} pp",
                f"- **Oversmash %**: {(last['oversmash_pct'] - zs['oversmash_pct']):+.3f} pp",
                f"- **Mean RLVR Reward**: {(last['mean_rlvr_reward'] - zs['mean_rlvr_reward']):+.4f}",
            ]
        )

    # Per-template OOD breakdown for v2 stages
    for label, path in [
        ("v2 SFT (LoRA)", OUT_DIR / "sft_metrics.json"),
        ("v2 SFT + GRPO-RLVR", OUT_DIR / "rl_metrics.json"),
    ]:
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
            if "per_template" in m:
                lines.extend(["", f"## Per-Template OOD Breakdown ({label})", ""])
                lines.append("| Template | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|")
                for tmpl, tm in sorted(m["per_template"].items()):
                    lines.append(
                        f"| `{tmpl}` | {tm['region_zero_leak']:.4f} | {tm['f2_at_iou50']:.4f} | "
                        f"{tm['precision']:.4f} | {tm['recall']:.4f} | {tm['hard_negative_false_redaction_rate']:.4f} | "
                        f"{tm['oversmash_pct']:.3f}% |"
                    )

    export_path = OUT_DIR / "export_status.json"
    if export_path.exists():
        ex = json.loads(export_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "",
                "## Export Status",
                f"- Packed zips: `{ex.get('packed_zips', {})}`",
                f"- GGUF attempted: `{ex.get('gguf_attempted')}` | succeeded: `{ex.get('gguf_succeeded')}`",
                f"- Note: {ex.get('note', '')}",
            ]
        )

    summary_text = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text, flush=True)


def main() -> None:
    raw_stage = os.environ.get("SG_STAGE", "all").strip().lower()
    stages = [s.strip() for s in raw_stage.split(",") if s.strip()]
    log(f"ScreenGuard-VLM v2 Runner starting | SG_STAGE={stages} | FORCE={FORCE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_dir = str(get_repo_root() / "src")
    if Path(src_dir).exists() and src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    if "all" in stages or "setup" in stages:
        run_setup()
    if "all" in stages or "sft" in stages:
        run_sft()
    if "all" in stages or "rl" in stages:
        run_rl()
    if "all" in stages or "export" in stages:
        run_export()
    if any(s in stages for s in ("all", "report", "export", "rl", "sft")):
        write_summary_md()
    log("Done.")


if __name__ == "__main__":
    main()
