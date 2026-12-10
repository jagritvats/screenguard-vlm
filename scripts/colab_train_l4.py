"""Resumable L4 training & strictly OOD evaluation pipeline for ScreenGuard-VLM.

Stages (controlled via env var SG_STAGE, default 'all'):
  - setup     : Unzip bundle into /content/sg_work and install dependencies.
  - zero_shot : Load base VLM (4-bit) and run Stage 0 OOD eval on devscreenpii_val (100 frames).
  - sft       : Stage 1 LoRA SFT warm-start on train_v0 (400 frames) + OOD eval.
  - rl        : Stage 2 RLVR post-training (GRPOTrainer with automatic fallback to
                Decoupled On-Policy Rejection-Sampled DPO) + OOD eval.
  - report    : Regenerate /content/sg_out/summary.md from saved stage metrics.
  - all       : Run setup -> zero_shot -> sft -> rl -> report.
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

# Ensure immediate log flushing in Colab exec
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Best-effort early import so Unsloth patches before transformers/trl/peft
try:
    import unsloth  # noqa: F401
except Exception:
    pass

BUNDLE_ZIP = Path("/content/screenguard_colab_bundle.zip")
WORK_DIR = Path("/content/sg_work")
OUT_DIR = Path("/content/sg_out")
RUN_CONFIG_PATH = OUT_DIR / "run_config.json"

MAX_IMAGE_EDGE = int(os.environ.get("SG_MAX_IMAGE_EDGE", "1024"))
SEED = int(os.environ.get("SG_SEED", "42"))
FORCE = os.environ.get("SG_FORCE", "0") == "1"

# Candidate Apache-2.0 base models (tried in order; first working model is locked into run_config.json)
CANDIDATE_MODELS: list[tuple[str, str]] = [
    ("unsloth", "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"),
    ("unsloth", "Qwen/Qwen3-VL-4B-Instruct"),
    ("hf_bnb", "Qwen/Qwen3-VL-4B-Instruct"),
    ("unsloth", "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit"),
    ("hf_bnb", "Qwen/Qwen2.5-VL-3B-Instruct"),
]

SYSTEM_PROMPT = (
    "You are ScreenGuard-VLM, a policy-conditioned visual secret and PII firewall. "
    "Detect ONLY real secrets/PII matching the active policy_profile and its allowed labels, "
    "and IGNORE hard negatives such as git commit SHAs, UUIDs, public URLs, version hashes, "
    "mock/tutorial keys, and placeholder documentation tokens. "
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


# ==============================================================================
# STAGE: SETUP
# ==============================================================================
def run_setup() -> None:
    log("=== STAGE: SETUP ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Unzip bundle if needed
    repo_root = get_repo_root()
    if not (repo_root / "data" / "devscreenpii_val" / "samples.jsonl").exists():
        if not BUNDLE_ZIP.exists():
            raise FileNotFoundError(f"Missing bundle zip at {BUNDLE_ZIP}")
        log(f"Extracting {BUNDLE_ZIP} -> {WORK_DIR} ...")
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            zf.extractall(WORK_DIR)
        repo_root = get_repo_root()
    log(f"Repo root: {repo_root}")

    train_jsonl = repo_root / "data" / "train_v0" / "samples.jsonl"
    val_jsonl = repo_root / "data" / "devscreenpii_val" / "samples.jsonl"
    assert train_jsonl.exists(), f"Missing {train_jsonl}"
    assert val_jsonl.exists(), f"Missing {val_jsonl}"
    n_train = sum(1 for l in train_jsonl.open(encoding="utf-8") if l.strip())
    n_val = sum(1 for l in val_jsonl.open(encoding="utf-8") if l.strip())
    log(f"Verified dataset counts: train_v0={n_train}, devscreenpii_val(OOD)={n_val}")

    # 2. Install required packages carefully (without downgrading Colab PyTorch/CUDA)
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
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *base_pkgs],
            check=True,
        )

    # Try installing unsloth (best-effort; do not crash if Python 3.13 / transformers 5.x conflicts)
    if not _has_pkg("unsloth"):
        log("Attempting to install unsloth (without breaking PyTorch)...")
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "unsloth", "unsloth_zoo"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            log(f"unsloth --no-deps install returned {res.returncode}: {res.stderr[-400:]}")
        else:
            # Install lightweight helper deps unsloth needs if missing
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "tyro", "cut_cross_entropy", "protobuf", "sentencepiece", "hf_transfer"],
                capture_output=True,
                text=True,
            )

    # Ensure src/ is on sys.path immediately for running IPython kernel
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    # Install screenguard editable
    if not _has_pkg("screenguard"):
        log(f"Installing screenguard editable from {repo_root} ...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(repo_root)],
            check=False,
        )
    importlib.invalidate_caches()

    # Verify imports and log exact versions
    import torch
    import transformers
    import peft
    import trl
    import bitsandbytes
    import screenguard

    log(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}")
    log(f"transformers={transformers.__version__} | trl={trl.__version__} | peft={peft.__version__} | bnb={bitsandbytes.__version__}")
    log(f"screenguard={screenguard.__file__}")

    unsloth_ok = False
    try:
        import unsloth  # noqa: F401
        from unsloth import FastVisionModel  # noqa: F401
        unsloth_ok = True
        log(f"unsloth imported successfully: {getattr(unsloth, '__version__', 'ok')}")
    except Exception as exc:
        log(f"unsloth unavailable ({type(exc).__name__}: {exc}); will use native HF+BnB 4-bit QLoRA backend.")

    cfg = load_run_config()
    cfg["setup_done"] = True
    cfg["unsloth_importable"] = unsloth_ok
    cfg["max_image_edge"] = MAX_IMAGE_EDGE
    cfg["torch_version"] = torch.__version__
    cfg["transformers_version"] = transformers.__version__
    cfg["trl_version"] = trl.__version__
    cfg["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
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
# MODEL LOADING (UNSLOTH FIRST -> NATIVE HF BNB 4-BIT FALLBACK)
# ==============================================================================
def _load_one_candidate(backend: str, model_id: str, adapter_path: Path | None = None):
    import torch

    if backend == "unsloth":
        from unsloth import FastVisionModel

        log(f"Loading via Unsloth FastVisionModel: {model_id} (adapter={adapter_path})")
        load_target = str(adapter_path) if adapter_path is not None else model_id
        model, processor = FastVisionModel.from_pretrained(
            model_name=load_target,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        return model, processor, "unsloth", model_id

    if backend == "hf_bnb":
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from peft import PeftModel

        log(f"Loading via HF AutoModelForImageTextToText (4-bit NF4 bf16): {model_id} (adapter={adapter_path})")
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        processor = AutoProcessor.from_pretrained(
            str(adapter_path) if (adapter_path and (adapter_path / "preprocessor_config.json").exists()) else model_id,
            trust_remote_code=False,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        return model, processor, "hf_bnb", model_id

    raise ValueError(f"Unknown backend: {backend}")


def load_base_or_adapter_model(adapter_path: Path | None = None):
    cfg = load_run_config()
    forced_model = os.environ.get("SG_MODEL_ID")
    forced_backend = os.environ.get("SG_BACKEND")

    if forced_model and forced_backend:
        candidates = [(forced_backend, forced_model)]
    elif "model_id" in cfg and "backend" in cfg:
        candidates = [(cfg["backend"], cfg["model_id"])]
    else:
        unsloth_ok = cfg.get("unsloth_importable", True)
        candidates = [c for c in CANDIDATE_MODELS if (c[0] != "unsloth" or unsloth_ok)]

    last_err: Exception | None = None
    for backend, model_id in candidates:
        try:
            model, processor, used_backend, used_model_id = _load_one_candidate(
                backend, model_id, adapter_path=adapter_path
            )
            # Quick smoke test on processor.apply_chat_template
            _test_msgs = build_prompt_messages("strict_cua")
            _txt = processor.apply_chat_template(_test_msgs, tokenize=False, add_generation_prompt=True)
            assert isinstance(_txt, str) and len(_txt) > 10
            if "model_id" not in cfg:
                cfg["model_id"] = used_model_id
                cfg["backend"] = used_backend
                save_run_config(cfg)
            log(f"Successfully loaded model={used_model_id} backend={used_backend}")
            return model, processor, used_backend, used_model_id
        except Exception as exc:
            last_err = exc
            log(f"Candidate ({backend}, {model_id}) failed: {type(exc).__name__}: {exc}")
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
    # Guarantee LoRA parameters are trainable when reloaded from a saved adapter dir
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
# INFERENCE & STRICT OOD EVALUATION
# ==============================================================================
def prepare_single_inputs(processor, image, prompt_text: str, device):
    inputs = processor(
        text=[prompt_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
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

    # Load any existing partial predictions for resumability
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

        # Flush incrementally every 10 samples
        if new_count % 10 == 0 or idx == len(val_records):
            with preds_path.open("w", encoding="utf-8") as fh:
                for r in val_records:
                    rid = str(r["id"])
                    if rid in preds_by_id:
                        fh.write(json.dumps({"id": rid, "completion": preds_by_id[rid]}, ensure_ascii=False) + "\n")
            elapsed = time.perf_counter() - t0
            rate = new_count / max(1e-6, elapsed)
            # Quick running reward preview
            gt = [s["bbox_2d"] for s in rec["secrets"]]
            hn = [h["bbox_2d"] for h in rec["hard_negatives"]]
            rew = combined_reward(pred_text, gt_boxes=gt, hard_neg_boxes=hn)
            log(
                f"[{stage_name}] Eval {idx}/{len(val_records)} ({rate:.2f} img/s) | "
                f"last_id={sid} fmt={rew['format']:.0f} f2={rew['f2']:.2f} "
                f"hn={rew['hard_negative_penalty']:.2f} tot={rew['total']:.2f}"
            )

    # Final write of all 100 preds
    with preds_path.open("w", encoding="utf-8") as fh:
        for r in val_records:
            rid = str(r["id"])
            fh.write(json.dumps({"id": rid, "completion": preds_by_id[rid]}, ensure_ascii=False) + "\n")

    # Compute dataset-level metrics
    metrics = evaluate_dataset(val_records, preds_by_id, iou_threshold=0.5)
    fmt_scores = []
    reward_totals = []
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in val_records:
        sid = str(rec["id"])
        pred_text = preds_by_id[sid]
        gt = [s["bbox_2d"] for s in rec["secrets"]]
        hn = [h["bbox_2d"] for h in rec["hard_negatives"]]
        fmt_scores.append(format_reward(pred_text))
        reward_totals.append(combined_reward(pred_text, gt_boxes=gt, hard_neg_boxes=hn)["total"])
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
        "stage": stage_name,
        "model_id": model_id,
        "backend": backend,
        "max_image_edge": MAX_IMAGE_EDGE,
        "split": "devscreenpii_val_ood",
        "eval_seconds": round(time.perf_counter() - t0, 2),
        "format_valid_rate": round(sum(fmt_scores) / len(fmt_scores), 6),
        "mean_rlvr_reward": round(sum(reward_totals) / len(reward_totals), 6),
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
        f"  Mean RLVR Reward : {summary['mean_rlvr_reward']:.4f}"
    )
    return summary


# ==============================================================================
# STAGE 0: ZERO-SHOT OOD BASELINE
# ==============================================================================
def run_zero_shot() -> dict[str, Any]:
    log("=== STAGE 0: ZERO-SHOT OOD BASELINE ===")
    metrics_path = OUT_DIR / "zero_shot_metrics.json"
    preds_path = OUT_DIR / "zero_shot_preds.jsonl"
    if metrics_path.exists() and not FORCE:
        log(f"Found existing {metrics_path}; skipping Stage 0 (set SG_FORCE=1 to rerun).")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=None)
    summary = evaluate_ood(
        model, processor, backend, model_id,
        stage_name="zero_shot",
        metrics_path=metrics_path,
        preds_path=preds_path,
    )
    cleanup_gpu(model, processor)
    return summary


# ==============================================================================
# CUSTOM COMPLETION-MASKED VISION COLLATOR (WORKS FOR UNSLOTH & HF BNB)
# ==============================================================================
class VisionCompletionCollator:
    """Collates PIL image + chat messages and masks prompt tokens with -100."""

    def __init__(self, processor):
        self.processor = processor
        self.tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        self.pad_id = self.tok.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tok.eos_token_id
        self.assist_marker_ids = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self._logged_sanity = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        texts = []
        images = []
        for f in features:
            img = load_resized_image(Path(f["image_path"]), MAX_IMAGE_EDGE)
            msgs = build_full_messages(f["policy_profile"], f["target_json"])
            text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            texts.append(text)
            images.append(img)

        batch = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        m_len = len(self.assist_marker_ids)

        for i in range(input_ids.size(0)):
            ids_list = input_ids[i].tolist()
            # Find the last occurrence of <|im_start|>assistant\n
            assist_start = -1
            for j in range(len(ids_list) - m_len, -1, -1):
                if ids_list[j : j + m_len] == self.assist_marker_ids:
                    assist_start = j + m_len
                    break
            if assist_start > 0:
                labels[i, :assist_start] = -100
            else:
                # Fallback: mask everything except last 128 tokens if marker not found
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
# STAGE 1: LORA SFT WARM-START
# ==============================================================================
def attach_lora(model, backend: str, r: int = 16, lora_alpha: int = 32):
    if backend == "unsloth":
        from unsloth import FastVisionModel

        model = FastVisionModel.get_peft_model(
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
        return model

    # Native HF + PEFT QLoRA
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    return model


def run_sft() -> dict[str, Any]:
    log("=== STAGE 1: LORA SFT WARM-START ===")
    sft_lora_dir = OUT_DIR / "sft_lora"
    metrics_path = OUT_DIR / "sft_metrics.json"
    preds_path = OUT_DIR / "sft_preds.jsonl"

    if metrics_path.exists() and (sft_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found existing SFT adapter & {metrics_path}; skipping Stage 1 (set SG_FORCE=1 to rerun).")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    import torch
    from transformers import Trainer, TrainingArguments
    from screenguard.eval import load_jsonl

    seed_everything(SEED)
    repo_root = get_repo_root()
    train_dir = repo_root / "data" / "train_v0"
    train_records = load_jsonl(train_dir / "samples.jsonl")

    sft_items = [
        {
            "id": rec["id"],
            "image_path": str(train_dir / rec["image_path"]),
            "policy_profile": rec["policy_profile"],
            "target_json": build_target_json(rec),
        }
        for rec in train_records
    ]

    # Check if adapter already trained and we only need OOD eval
    if (sft_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found trained SFT LoRA at {sft_lora_dir}; running OOD eval only.")
        model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=sft_lora_dir)
        summary = evaluate_ood(
            model, processor, backend, model_id,
            stage_name="sft",
            metrics_path=metrics_path,
            preds_path=preds_path,
        )
        cleanup_gpu(model, processor)
        return summary

    model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=None)
    model = attach_lora(model, backend, r=16, lora_alpha=32)
    model.print_trainable_parameters()
    prepare_for_training(model, backend)

    sft_epochs = float(os.environ.get("SG_SFT_EPOCHS", "2.0"))
    sft_lr = float(os.environ.get("SG_SFT_LR", "1.5e-4"))
    sft_ckpt_dir = OUT_DIR / "sft_checkpoints"
    sft_ckpt_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.is_bf16_supported()
    collator = VisionCompletionCollator(processor)

    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(sft_ckpt_dir),
        num_train_epochs=sft_epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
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

    train_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=sft_items,
        data_collator=collator,
    )

    log(f"Starting SFT: N={len(sft_items)}, epochs={sft_epochs}, eff_batch=8, lr={sft_lr}, bf16={use_bf16}")
    t0 = time.perf_counter()
    train_result = trainer.train()
    sft_time = time.perf_counter() - t0
    log(f"SFT finished in {sft_time:.1f}s | metrics={train_result.metrics}")

    sft_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_lora_dir))
    processor.save_pretrained(str(sft_lora_dir))
    log(f"Saved SFT LoRA adapter -> {sft_lora_dir}")

    summary = evaluate_ood(
        model, processor, backend, model_id,
        stage_name="sft",
        metrics_path=metrics_path,
        preds_path=preds_path,
        extra_meta={
            "sft_epochs": sft_epochs,
            "sft_lr": sft_lr,
            "sft_train_seconds": round(sft_time, 2),
            "sft_train_loss": round(float(train_result.metrics.get("train_loss", 0.0)), 6),
        },
    )
    cleanup_gpu(trainer, model, processor)
    return summary


# ==============================================================================
# STAGE 2: RLVR POST-TRAINING (GRPO -> AUTO-FALLBACK TO DECOUPLED ON-POLICY DPO)
# ==============================================================================
def _try_trl_vision_grpo(model, processor, backend: str, train_records: list[dict[str, Any]], train_dir: Path) -> tuple[bool, dict[str, Any]]:
    """Attempt TRL vision GRPOTrainer wired directly to screenguard.rewards.grpo_reward_func."""
    import torch
    from datasets import Dataset, Image as HFImage
    from trl import GRPOConfig, GRPOTrainer
    from screenguard.rewards import grpo_reward_func

    log("Attempting Stage 2 Path A: TRL Vision GRPOTrainer with screenguard.rewards.grpo_reward_func ...")
    prepare_for_training(model, backend)

    # Pre-save resized copies for GRPO HFImage loading so resolution matches Stage 0 & 1 exactly
    resized_dir = OUT_DIR / "grpo_resized_imgs"
    resized_dir.mkdir(parents=True, exist_ok=True)
    img_paths = []
    for r in train_records:
        dst = resized_dir / f"{r['id']}.png"
        if not dst.exists():
            load_resized_image(train_dir / r["image_path"], MAX_IMAGE_EDGE).save(dst)
        img_paths.append(str(dst))

    grpo_ds = Dataset.from_dict(
        {
            "id": [r["id"] for r in train_records],
            "image": img_paths,
            "policy_profile": [r["policy_profile"] for r in train_records],
            "gt_boxes": [[s["bbox_2d"] for s in r["secrets"]] for r in train_records],
            "hard_neg_boxes": [[h["bbox_2d"] for h in r["hard_negatives"]] for r in train_records],
            "prompt": [build_prompt_messages(r["policy_profile"]) for r in train_records],
        }
    ).cast_column("image", HFImage())

    grpo_steps = int(os.environ.get("SG_GRPO_STEPS", "80"))
    use_bf16 = torch.cuda.is_bf16_supported()
    grpo_out = OUT_DIR / "grpo_checkpoints"
    grpo_out.mkdir(parents=True, exist_ok=True)

    # Filter GRPOConfig kwargs to match installed TRL version cleanly
    sig = inspect.signature(GRPOConfig.__init__)
    raw_cfg = dict(
        output_dir=str(grpo_out),
        learning_rate=5e-6,
        weight_decay=0.05,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_prompt_length=1536,
        max_completion_length=512,
        max_steps=grpo_steps,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",
        logging_steps=5,
        save_steps=40,
        save_total_limit=2,
        report_to="none",
        seed=SEED,
    )
    valid_cfg = {k: v for k, v in raw_cfg.items() if k in sig.parameters}
    grpo_args = GRPOConfig(**valid_cfg)

    t0 = time.perf_counter()
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[grpo_reward_func],
        args=grpo_args,
        train_dataset=grpo_ds,
    )
    stats = trainer.train()
    elapsed = time.perf_counter() - t0
    log(f"TRL Vision GRPOTrainer succeeded in {elapsed:.1f}s | metrics={stats.metrics}")
    return True, {
        "rl_method": "trl_vision_grpo",
        "rl_steps": grpo_steps,
        "rl_train_seconds": round(elapsed, 2),
        "rl_train_metrics": stats.metrics,
    }


def _compute_completion_logp(model, processor, image, policy_profile: str, completion: str, device, grad: bool):
    """Exact sum of log-probabilities over completion tokens only (vision-conditioned)."""
    import torch
    import torch.nn.functional as F

    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    msgs = build_full_messages(policy_profile, completion)
    full_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    batch = processor(text=[full_text], images=[image], padding=False, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}

    input_ids = batch["input_ids"]  # [1, L]
    assist_marker_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    ids_list = input_ids[0].tolist()
    m_len = len(assist_marker_ids)
    assist_start = -1
    for j in range(len(ids_list) - m_len, -1, -1):
        if ids_list[j : j + m_len] == assist_marker_ids:
            assist_start = j + m_len
            break
    if assist_start <= 0 or assist_start >= input_ids.shape[1] - 1:
        return None, 0

    ctx = torch.enable_grad() if grad else torch.inference_mode()
    with ctx:
        outputs = model(**batch)
        logits = outputs.logits[:, :-1, :]  # [1, L-1, V]
        target_ids = input_ids[:, 1:]       # [1, L-1]

        # Completion tokens occupy indices [assist_start - 1 : L - 1] in shifted space
        comp_logits = logits[:, assist_start - 1 :, :].float()
        comp_targets = target_ids[:, assist_start - 1 :]
        log_probs = F.log_softmax(comp_logits, dim=-1)
        token_lp = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)  # [1, T_comp]
        n_tok = int(token_lp.shape[1])
        sum_lp = token_lp.sum()
        mean_nll = -token_lp.mean()

    if not grad:
        return float(sum_lp.detach().cpu().item()), n_tok
    return (sum_lp, mean_nll), n_tok


def _run_decoupled_onpolicy_dpo(sft_lora_dir: Path, train_records: list[dict[str, Any]], train_dir: Path) -> tuple[Any, Any, str, str, dict[str, Any]]:
    """Decoupled On-Policy Rejection-Sampled DPO (Best-of-N RLVR) — L4 24GB rock-solid."""
    import torch
    import torch.nn.functional as F
    from screenguard.rewards import combined_reward

    log("=== Stage 2 Path B: Decoupled On-Policy Rejection-Sampled DPO (Best-of-N RLVR) ===")
    seed_everything(SEED)

    model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=sft_lora_dir)
    prepare_for_inference(model, backend)
    device = next(model.parameters()).device
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # Stratified sample across templates (default 180 images -> 720 rollouts at K=4)
    n_rollout_imgs = int(os.environ.get("SG_RL_IMAGES", "180"))
    k_samples = int(os.environ.get("SG_RL_K", "4"))
    temp = float(os.environ.get("SG_RL_TEMP", "0.95"))
    min_gap = float(os.environ.get("SG_RL_MIN_GAP", "0.15"))

    by_tmpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_records:
        by_tmpl[r["template"]].append(r)
    selected_records: list[dict[str, Any]] = []
    per_tmpl = max(1, n_rollout_imgs // max(1, len(by_tmpl)))
    rng = random.Random(SEED)
    for tmpl in sorted(by_tmpl):
        pool = list(by_tmpl[tmpl])
        rng.shuffle(pool)
        selected_records.extend(pool[:per_tmpl])
    rng.shuffle(selected_records)
    log(f"Selected {len(selected_records)} stratified train_v0 frames for K={k_samples} on-policy rollouts (T={temp}).")

    # Phase 1: Resumable on-policy K=4 rollout generation & deterministic RLVR scoring
    rollouts_path = OUT_DIR / "rl_rollouts.jsonl"
    rollouts_by_id: dict[str, dict[str, Any]] = {}
    if rollouts_path.exists() and not FORCE:
        for line in rollouts_path.open("r", encoding="utf-8"):
            line = line.strip()
            if line:
                row = json.loads(line)
                rollouts_by_id[str(row["id"])] = row
        if rollouts_by_id:
            log(f"Resuming rollouts: {len(rollouts_by_id)}/{len(selected_records)} already generated.")

    t_roll = time.perf_counter()
    gen_new = 0
    for idx, rec in enumerate(selected_records, start=1):
        sid = str(rec["id"])
        if sid in rollouts_by_id:
            continue

        img = load_resized_image(train_dir / rec["image_path"], MAX_IMAGE_EDGE)
        msgs = build_prompt_messages(rec["policy_profile"])
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = prepare_single_inputs(processor, img, prompt_text, device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            try:
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.95,
                    num_return_sequences=k_samples,
                    use_cache=True,
                )
                gen_ids = out_ids[:, prompt_len:]
                completions = [t.strip() for t in tok.batch_decode(gen_ids, skip_special_tokens=True)]
            except Exception as gen_exc:
                if idx == 1:
                    log(f"Batched num_return_sequences={k_samples} unavailable ({type(gen_exc).__name__}: {gen_exc}); falling back to sequential K-sampling.")
                completions = []
                for _ in range(k_samples):
                    out_single = model.generate(
                        **inputs,
                        max_new_tokens=512,
                        do_sample=True,
                        temperature=temp,
                        top_p=0.95,
                        use_cache=True,
                    )
                    completions.append(
                        tok.batch_decode(out_single[:, prompt_len:], skip_special_tokens=True)[0].strip()
                    )

        gt = [s["bbox_2d"] for s in rec["secrets"]]
        hn = [h["bbox_2d"] for h in rec["hard_negatives"]]
        scored = []
        for comp in completions:
            bd = combined_reward(comp, gt_boxes=gt, hard_neg_boxes=hn)
            scored.append({"completion": comp, "reward": bd["total"], "breakdown": bd})

        rollouts_by_id[sid] = {
            "id": sid,
            "image_path": str(train_dir / rec["image_path"]),
            "policy_profile": rec["policy_profile"],
            "template": rec["template"],
            "target_json": build_target_json(rec),
            "rollouts": scored,
        }
        gen_new += 1

        if gen_new % 10 == 0 or idx == len(selected_records):
            with rollouts_path.open("w", encoding="utf-8") as fh:
                for r in selected_records:
                    rid = str(r["id"])
                    if rid in rollouts_by_id:
                        fh.write(json.dumps(rollouts_by_id[rid], ensure_ascii=False) + "\n")
            elapsed = time.perf_counter() - t_roll
            rews = [x["reward"] for x in scored]
            log(
                f"[Rollouts] {idx}/{len(selected_records)} ({gen_new/max(1e-6,elapsed):.2f} img/s) | "
                f"last={sid} rewards={[round(x, 3) for x in rews]}"
            )

    rollout_seconds = time.perf_counter() - t_roll

    # Phase 2: Construct on-policy (chosen, rejected) preference pairs
    pairs: list[dict[str, Any]] = []
    all_rollout_rewards = []
    gt_anchored_pairs = 0

    for r in selected_records:
        row = rollouts_by_id[str(r["id"])]
        scored = sorted(row["rollouts"], key=lambda x: x["reward"])
        all_rollout_rewards.extend(x["reward"] for x in scored)
        worst = scored[0]
        best = scored[-1]
        gap = best["reward"] - worst["reward"]

        if gap >= min_gap and best["reward"] >= 0.40 and best["completion"] != worst["completion"]:
            pairs.append(
                {
                    "id": row["id"],
                    "image_path": row["image_path"],
                    "policy_profile": row["policy_profile"],
                    "chosen": best["completion"],
                    "rejected": worst["completion"],
                    "chosen_reward": best["reward"],
                    "rejected_reward": worst["reward"],
                    "gap": round(gap, 4),
                    "source": "on_policy",
                }
            )
        elif worst["reward"] < 0.70 and row["target_json"] != worst["completion"]:
            # If all K rollouts struggled on a hard frame, anchor chosen to verified GT vs worst on-policy rollout
            pairs.append(
                {
                    "id": row["id"],
                    "image_path": row["image_path"],
                    "policy_profile": row["policy_profile"],
                    "chosen": row["target_json"],
                    "rejected": worst["completion"],
                    "chosen_reward": 1.0,
                    "rejected_reward": worst["reward"],
                    "gap": round(1.0 - worst["reward"], 4),
                    "source": "gt_anchored_hard_example",
                }
            )
            gt_anchored_pairs += 1

    mean_rollout_rew = sum(all_rollout_rewards) / max(1, len(all_rollout_rewards))
    log(
        f"Rollout stats: mean_reward={mean_rollout_rew:.4f} | total_pairs={len(pairs)} "
        f"(pure_on_policy={len(pairs)-gt_anchored_pairs}, gt_anchored={gt_anchored_pairs})"
    )

    if len(pairs) < 8:
        log("Too few preference pairs with gap >= min_gap; returning SFT model without degrading weights.")
        return model, processor, backend, model_id, {
            "rl_method": "decoupled_onpolicy_dpo_skipped_saturated",
            "num_pairs": len(pairs),
            "mean_rollout_reward": round(mean_rollout_rew, 6),
        }

    # Phase 3: Precompute exact frozen-SFT reference log-probabilities (zero extra ref-model VRAM!)
    log(f"Precomputing frozen-SFT reference log-probs for {len(pairs)} preference pairs ...")
    t_ref = time.perf_counter()
    valid_pairs: list[dict[str, Any]] = []
    for idx, p in enumerate(pairs, start=1):
        img = load_resized_image(Path(p["image_path"]), MAX_IMAGE_EDGE)
        ref_c, nc = _compute_completion_logp(model, processor, img, p["policy_profile"], p["chosen"], device, grad=False)
        ref_r, nr = _compute_completion_logp(model, processor, img, p["policy_profile"], p["rejected"], device, grad=False)
        if ref_c is not None and ref_r is not None and nc > 0 and nr > 0:
            p["ref_chosen_lp"] = ref_c
            p["ref_rejected_lp"] = ref_r
            p["chosen_len"] = nc
            p["rejected_len"] = nr
            valid_pairs.append(p)
        if idx % 25 == 0 or idx == len(pairs):
            log(f"[RefLogP] {idx}/{len(pairs)} valid={len(valid_pairs)} ({time.perf_counter()-t_ref:.1f}s)")

    # Save preference pairs metadata for auditability
    (OUT_DIR / "rl_dpo_pairs.json").write_text(json.dumps(valid_pairs, indent=2), encoding="utf-8")

    # Phase 4: Exact LoRA DPO + RPO(NLL) optimization loop
    dpo_epochs = int(os.environ.get("SG_DPO_EPOCHS", "2"))
    dpo_lr = float(os.environ.get("SG_DPO_LR", "2e-5"))
    dpo_beta = float(os.environ.get("SG_DPO_BETA", "0.1"))
    nll_weight = float(os.environ.get("SG_DPO_NLL_WEIGHT", "0.10"))
    grad_accum = 4

    prepare_for_training(model, backend)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    log(f"Starting exact LoRA DPO+NLL: pairs={len(valid_pairs)}, epochs={dpo_epochs}, lr={dpo_lr}, beta={dpo_beta}, nll_w={nll_weight}")

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=dpo_lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=dpo_lr, weight_decay=0.01)

    total_opt_steps = max(1, math.ceil(len(valid_pairs) * dpo_epochs / grad_accum))
    warmup_steps = max(1, int(0.1 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    t_dpo = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_loss = 0.0
    accum_margin = 0.0
    accum_acc = 0.0
    accum_n = 0
    history = []

    for ep in range(1, dpo_epochs + 1):
        rng.shuffle(valid_pairs)
        for i, p in enumerate(valid_pairs, start=1):
            img = load_resized_image(Path(p["image_path"]), MAX_IMAGE_EDGE)
            res_c, _ = _compute_completion_logp(model, processor, img, p["policy_profile"], p["chosen"], device, grad=True)
            res_r, _ = _compute_completion_logp(model, processor, img, p["policy_profile"], p["rejected"], device, grad=True)
            if res_c is None or res_r is None:
                continue

            pi_c, nll_c = res_c
            pi_r, _ = res_r

            # Length-normalized log-ratio difference (SimPO/IPO-stabilized DPO prevents length bias!)
            logratio_c = (pi_c - p["ref_chosen_lp"]) / max(1.0, float(p["chosen_len"]))
            logratio_r = (pi_r - p["ref_rejected_lp"]) / max(1.0, float(p["rejected_len"]))
            # Scale beta by avg completion length factor (~80 tokens -> effective beta*80 = 8.0 on per-token ratios)
            scaled_margin = dpo_beta * 50.0 * (logratio_c - logratio_r)

            dpo_loss = -F.logsigmoid(scaled_margin)
            # Weight by reward gap so cleaner RLVR separations get stronger signal
            pair_w = min(1.5, max(0.5, float(p["gap"]) * 2.0))
            loss = (pair_w * dpo_loss + nll_weight * nll_c) / float(grad_accum)
            loss.backward()

            accum_loss += float((pair_w * dpo_loss + nll_weight * nll_c).detach().item())
            accum_margin += float(scaled_margin.detach().item())
            accum_acc += 1.0 if float(scaled_margin.detach().item()) > 0.0 else 0.0
            accum_n += 1

            is_step = (accum_n == grad_accum) or (i == len(valid_pairs))
            if is_step:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                mean_l = accum_loss / max(1, accum_n)
                mean_m = accum_margin / max(1, accum_n)
                mean_a = accum_acc / max(1, accum_n)
                history.append({"step": opt_step, "epoch": ep, "loss": round(mean_l, 4), "margin": round(mean_m, 4), "pref_acc": round(mean_a, 4)})
                if opt_step % 5 == 0 or opt_step == total_opt_steps:
                    log(
                        f"[DPO ep={ep} step={opt_step}/{total_opt_steps}] "
                        f"loss={mean_l:.4f} margin={mean_m:+.4f} pref_acc={mean_a:.2f} lr={scheduler.get_last_lr()[0]:.2e}"
                    )
                accum_loss = 0.0
                accum_margin = 0.0
                accum_acc = 0.0
                accum_n = 0

    dpo_seconds = time.perf_counter() - t_dpo
    log(f"Decoupled On-Policy DPO completed in {dpo_seconds:.1f}s (rollouts={rollout_seconds:.1f}s).")
    return model, processor, backend, model_id, {
        "rl_method": "decoupled_onpolicy_rejection_dpo",
        "num_rollout_images": len(selected_records),
        "k_samples": k_samples,
        "temperature": temp,
        "mean_rollout_reward": round(mean_rollout_rew, 6),
        "num_pairs": len(valid_pairs),
        "pure_on_policy_pairs": len(valid_pairs) - sum(1 for x in valid_pairs if x["source"] != "on_policy"),
        "gt_anchored_pairs": sum(1 for x in valid_pairs if x["source"] != "on_policy"),
        "dpo_epochs": dpo_epochs,
        "dpo_lr": dpo_lr,
        "dpo_beta": dpo_beta,
        "rollout_seconds": round(rollout_seconds, 2),
        "dpo_train_seconds": round(dpo_seconds, 2),
        "final_dpo_step": history[-1] if history else {},
    }


def run_rl() -> dict[str, Any]:
    log("=== STAGE 2: RLVR POST-TRAINING ===")
    sft_lora_dir = OUT_DIR / "sft_lora"
    rl_lora_dir = OUT_DIR / "rl_lora"
    metrics_path = OUT_DIR / "rl_metrics.json"
    preds_path = OUT_DIR / "rl_preds.jsonl"

    if metrics_path.exists() and (rl_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found existing RL adapter & {metrics_path}; skipping Stage 2 (set SG_FORCE=1 to rerun).")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    assert (sft_lora_dir / "adapter_config.json").exists(), f"Missing SFT LoRA at {sft_lora_dir}; run Stage 1 first!"

    from screenguard.eval import load_jsonl

    repo_root = get_repo_root()
    train_dir = repo_root / "data" / "train_v0"
    train_records = load_jsonl(train_dir / "samples.jsonl")

    # If RL LoRA already exists and only eval is needed
    if (rl_lora_dir / "adapter_config.json").exists() and not FORCE:
        log(f"Found trained RL LoRA at {rl_lora_dir}; running OOD eval only.")
        model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=rl_lora_dir)
        summary = evaluate_ood(
            model, processor, backend, model_id,
            stage_name="rl",
            metrics_path=metrics_path,
            preds_path=preds_path,
        )
        cleanup_gpu(model, processor)
        return summary

    skip_grpo = os.environ.get("SG_SKIP_GRPO", "0") == "1"
    grpo_ok = False
    rl_meta: dict[str, Any] = {}
    model = processor = backend = model_id = None

    if not skip_grpo:
        try:
            model, processor, backend, model_id = load_base_or_adapter_model(adapter_path=sft_lora_dir)
            grpo_ok, rl_meta = _try_trl_vision_grpo(model, processor, backend, train_records, train_dir)
        except Exception as exc:
            log(f"TRL Vision GRPOTrainer hit snag ({type(exc).__name__}: {exc}); pivoting automatically to Decoupled On-Policy DPO!")
            traceback.print_exc(limit=4)
            rl_meta["grpo_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            cleanup_gpu(model, processor)
            model = processor = None

    if not grpo_ok:
        fallback_reason = rl_meta.get("grpo_fallback_reason")
        model, processor, backend, model_id, rl_meta = _run_decoupled_onpolicy_dpo(
            sft_lora_dir, train_records, train_dir
        )
        if fallback_reason:
            rl_meta["grpo_fallback_reason"] = fallback_reason

    rl_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(rl_lora_dir))
    processor.save_pretrained(str(rl_lora_dir))
    log(f"Saved RLVR LoRA adapter -> {rl_lora_dir}")

    summary = evaluate_ood(
        model, processor, backend, model_id,
        stage_name="rl",
        metrics_path=metrics_path,
        preds_path=preds_path,
        extra_meta=rl_meta,
    )
    cleanup_gpu(model, processor)
    return summary


# ==============================================================================
# REPORT GENERATOR
# ==============================================================================
def write_summary_md() -> None:
    log("=== WRITING SUMMARY REPORT ===")
    cfg = load_run_config()
    stages = [
        ("Zero-Shot", OUT_DIR / "zero_shot_metrics.json"),
        ("SFT (LoRA)", OUT_DIR / "sft_metrics.json"),
        ("SFT + RLVR", OUT_DIR / "rl_metrics.json"),
    ]
    rows = []
    for label, path in stages:
        if path.exists():
            rows.append((label, json.loads(path.read_text(encoding="utf-8"))))

    lines = [
        "# ScreenGuard-VLM — Colab L4 Run 1 (Strictly OOD DevScreenPII-v0)",
        "",
        f"- **Base Model**: `{cfg.get('model_id', 'unknown')}` (`backend={cfg.get('backend', 'unknown')}`)",
        f"- **GPU**: `{cfg.get('gpu_name', 'NVIDIA L4')}` | **Max Image Edge**: `{cfg.get('max_image_edge', MAX_IMAGE_EDGE)}px`",
        f"- **Eval Split**: `data/devscreenpii_val/samples.jsonl` (100 strictly OOD frames, 4 unseen UI templates)",
        "",
        "## OOD Comparison Table",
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

    if len(rows) >= 2:
        zs = rows[0][1]
        last_label, last = rows[-1]
        lines.extend(
            [
                "",
                f"## Delta ({last_label} vs Zero-Shot)",
                f"- **Region Zero-Leak**: {(last['region_zero_leak'] - zs['region_zero_leak'])*100:+.2f} pp",
                f"- **F2@IoU>=0.5**: {(last['f2_at_iou50'] - zs['f2_at_iou50'])*100:+.2f} pp",
                f"- **Hard-Neg FRR**: {(last['hard_negative_false_redaction_rate'] - zs['hard_negative_false_redaction_rate'])*100:+.2f} pp",
                f"- **Oversmash %**: {(last['oversmash_pct'] - zs['oversmash_pct']):+.3f} pp",
                f"- **Mean RLVR Reward**: {(last['mean_rlvr_reward'] - zs['mean_rlvr_reward']):+.4f}",
            ]
        )

    for label, m in rows:
        if "rl_method" in m:
            lines.extend(["", f"## RLVR Details ({label})", f"- Method: `{m['rl_method']}`"])
            if "grpo_fallback_reason" in m:
                lines.append(f"- GRPO fallback reason: `{m['grpo_fallback_reason']}`")
            if "num_pairs" in m:
                lines.append(
                    f"- Preference pairs: `{m['num_pairs']}` "
                    f"(on-policy: `{m.get('pure_on_policy_pairs', '?')}`, gt-anchored: `{m.get('gt_anchored_pairs', '?')}`)"
                )

    summary_text = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text, flush=True)


def main() -> None:
    raw_stage = os.environ.get("SG_STAGE", "all").strip().lower()
    stages = [s.strip() for s in raw_stage.split(",") if s.strip()]
    log(f"ScreenGuard-VLM L4 Runner starting | SG_STAGE={stages} | FORCE={FORCE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_dir = str(get_repo_root() / "src")
    if Path(src_dir).exists() and src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    if "all" in stages or "setup" in stages:
        run_setup()
    if "all" in stages or "zero_shot" in stages:
        run_zero_shot()
    if "all" in stages or "sft" in stages:
        run_sft()
    if "all" in stages or "rl" in stages:
        run_rl()
    if any(s in stages for s in ("all", "report", "rl", "sft", "zero_shot")):
        write_summary_md()
    log("Done.")


if __name__ == "__main__":
    main()
