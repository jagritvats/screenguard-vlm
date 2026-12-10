"""Zero-Shot Third-Party Benchmark of ScreenGuard-VLM on screenpipe/screenleak.

Evaluates strictly zero-shot (zero training on ScreenLeak!) on the public
`screenpipe/screenleak` Image-PII Sample-30 corpus (25 PII-bearing + 5 clean
negatives, 133 gold spans across 8 desktop app templates), scoring with
ScreenLeak's exact official metrics:
  - Region Zero-Leak @ IoU >= 0.30 / union area coverage >= 0.50 (primary leaderboard metric)
  - Pure Region Zero-Leak @ IoU >= 0.30 (greedy 1-to-1, no union relaxation)
  - Strict Per-Class Zero-Leak @ IoU >= 0.30 (exact `image/src/score.py` matcher)
  - Region Span Recall, Precision, Recall, F1, F2 (@ IoU >= 0.30 and @ IoU >= 0.50)
  - ScreenLeak Negative Oversmash Rate & Avg Neg FP Boxes + ScreenGuard Area Oversmash %
  - Per-category recall (all 9 present categories + in-taxonomy vs out-of-taxonomy split)
  - Per-template breakdown, honest failure taxonomy, and p50/p95/mean latency (ms/frame)

Arms evaluated:
  1. base_native                  : Base Qwen3-VL-4B (Zero-Shot, ScreenGuard strict_cua prompt, 1024px)
  2. base_screenleak_prompt       : Base Qwen3-VL-4B (Zero-Shot, Official ScreenLeak 12-label prompt, 1024px)
  3. ties_champion_native         : ScreenGuard-VLM TIES Champion r1rl_v2sft_ties_40_60 (strict_cua, 1024px)
  4. ties_champion_native_1536    : ScreenGuard-VLM TIES Champion r1rl_v2sft_ties_40_60 (strict_cua, 1536px)
  5. ties_champion_screenleak_prompt : ScreenGuard-VLM TIES Champion (Official ScreenLeak 12-label prompt, 1024px)
  6. run1_rl_native               : ScreenGuard-VLM Run 1 High-Recall run1_rl (strict_cua, 1024px)
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Best-effort early import so Unsloth patches before transformers/peft
try:
    import unsloth  # noqa: F401
except Exception:
    pass

BUNDLE_ZIP = Path("/content/screenguard_colab_bundle.zip")
WORK_DIR = Path("/content/sg_work")
ADAPTERS_DIR = Path("/content/adapters")
SCREENLEAK_DIR = Path("/content/screenleak")
OUT_DIR = Path("/content/screenleak_out")

ADAPTER_ZIPS: dict[str, Path] = {
    "ties_champion": Path("/content/best_merged_lora.zip"),
    "run1_rl": Path("/content/run1_rl_lora.zip"),
}

BASE_MODEL_ID = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
DEFAULT_MAX_EDGE = int(os.environ.get("SG_MAX_IMAGE_EDGE", "1024"))
HIGHRES_MAX_EDGE = int(os.environ.get("SG_HIGHRES_EDGE", "1536"))
MAX_NEW_TOKENS = int(os.environ.get("SG_MAX_NEW_TOKENS", "1024"))
FORCE = os.environ.get("SG_FORCE", "0") == "1"

# Native ScreenGuard-VLM strict_cua prompt (exact match to training & Pareto merge eval)
SCREENGUARD_SYSTEM_PROMPT = (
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

# Official ScreenLeak 12-label vision prompt (verbatim from image/src/adapters/_vision_common.py)
SCREENLEAK_LABELS: list[str] = [
    "private_person",
    "private_email",
    "private_phone",
    "private_address",
    "private_url",
    "private_company",
    "private_repo",
    "private_handle",
    "private_channel",
    "private_id",
    "private_date",
    "secret",
]

SCREENLEAK_SYSTEM_PROMPT = """You are a PII redactor for screenshots of desktop apps.
Identify EVERY pixel region in the image that contains personally identifying information.
Return one tight bounding box per PII span using explicit 0-1000 normalized coordinates:
  x0 = left edge (0..1000 along image width)
  y0 = top edge (0..1000 along image height)
  x1 = right edge (0..1000 along image width)
  y1 = bottom edge (0..1000 along image height)

Use these label names exactly:

- private_person: human names
- private_email: email addresses
- private_phone: phone numbers
- private_address: street/postal addresses
- private_url: URLs identifying a private resource
- private_company: private company / customer names (NOT public brands like Slack/GitHub)
- private_repo: private GitHub/GitLab org/repo references
- private_handle: social handles (@username)
- private_channel: slack channels (#x), subreddits (r/x)
- private_id: UUIDs, customer/order IDs, license keys
- private_date: identifying dates (DOB)
- secret: API keys, bearer tokens, passwords

Do NOT redact: app chrome, button labels, public brand names, generic UI text.
Each bbox should tightly hug the PII text — don't include surrounding whitespace or other elements.
Return ONLY a raw JSON object (no markdown fences, no commentary) with schema:
{"spans": [{"x0": 0, "y0": 0, "x1": 100, "y1": 50, "label": "private_person", "text": "..."}]}"""

SCREENLEAK_USER_PROMPT = (
    "Identify every PII region in this screenshot. Return JSON with key \"spans\" containing "
    "objects with x0, y0, x1, y1 (0-1000 normalized), label, and text. "
    "If there is no PII, return {\"spans\": []}."
)

# Exact mapping from ScreenGuard-VLM 13 labels -> ScreenLeak 12 canonical labels
SCREENGUARD_TO_SCREENLEAK_LABEL: dict[str, str] = {
    "PII_NAME": "private_person",
    "EMAIL": "private_email",
    "PHONE": "private_phone",
    "ADDRESS": "private_address",
    "API_KEY": "secret",
    "SECRET_TOKEN": "secret",
    "PRIVATE_KEY": "secret",
    "PASSWORD": "secret",
    "CHAT_SECRET": "secret",
    "QR_SECRET": "secret",
    "SSN": "private_id",
    "CREDIT_CARD": "private_id",
    "INVOICE_ID": "private_id",
}

# Categories present in Sample-30 that overlap ScreenGuard's training taxonomy
IN_TAXONOMY_CATEGORIES: frozenset[str] = frozenset(
    {"private_person", "private_email", "private_phone", "private_address", "secret", "private_id"}
)

OUT_OF_TAXONOMY_CATEGORIES: frozenset[str] = frozenset(
    {"private_company", "private_url", "private_repo", "private_channel", "private_handle", "private_date"}
)

# Official published ScreenLeak Sample-30 leaderboard (from image/results/leaderboard.md, updated 2026-12-04)
PUBLISHED_SAMPLE30_LEADERBOARD: list[dict[str, Any]] = [
    {"adapter": "gemini (gemini-4-neon)", "local": False, "region_zl": 0.560, "strict_zl": 0.520, "span_recall": 0.835, "oversmash_neg": 0.000, "avg_neg_fp": 0.00, "p50_ms": 10723, "cost_1k": "$22.73"},
    {"adapter": "claude (claude-opus-5-5)", "local": False, "region_zl": 0.520, "strict_zl": 0.440, "span_recall": 0.850, "oversmash_neg": 0.000, "avg_neg_fp": 0.00, "p50_ms": 8018, "cost_1k": "~$20"},
    {"adapter": "gpt5 (gpt-6.2-astra)", "local": False, "region_zl": 0.520, "strict_zl": 0.200, "span_recall": 0.797, "oversmash_neg": 0.000, "avg_neg_fp": 0.00, "p50_ms": 6380, "cost_1k": "$61.38"},
    {"adapter": "gpt_6_2_sol", "local": False, "region_zl": 0.480, "strict_zl": 0.200, "span_recall": 0.752, "oversmash_neg": 0.400, "avg_neg_fp": 1.60, "p50_ms": 5435, "cost_1k": "$18.74"},
    {"adapter": "gemma_4_31b", "local": True, "region_zl": 0.440, "strict_zl": 0.280, "span_recall": 0.737, "oversmash_neg": 0.000, "avg_neg_fp": 0.00, "p50_ms": 50435, "cost_1k": "$0"},
    {"adapter": "gemini_3_8_flash", "local": False, "region_zl": 0.400, "strict_zl": 0.240, "span_recall": 0.790, "oversmash_neg": 0.400, "avg_neg_fp": 1.00, "p50_ms": 5674, "cost_1k": "$2.66"},
    {"adapter": "rfdetr (screenpipe/pii-image-redactor tiled)", "local": True, "region_zl": 0.360, "strict_zl": 0.240, "span_recall": 0.797, "oversmash_neg": 0.600, "avg_neg_fp": 1.80, "p50_ms": 3351, "cost_1k": "$0"},
    {"adapter": "gpt_6_luna", "local": False, "region_zl": 0.360, "strict_zl": 0.200, "span_recall": 0.692, "oversmash_neg": 0.200, "avg_neg_fp": 0.80, "p50_ms": 4747, "cost_1k": "$0.90"},
    {"adapter": "rfdetr_1pass (screenpipe/pii-image-redactor 1-pass)", "local": True, "region_zl": 0.320, "strict_zl": 0.240, "span_recall": 0.782, "oversmash_neg": 0.200, "avg_neg_fp": 0.60, "p50_ms": 701, "cost_1k": "$0"},
    {"adapter": "ocr_gliner2", "local": True, "region_zl": 0.280, "strict_zl": 0.240, "span_recall": 0.669, "oversmash_neg": 1.000, "avg_neg_fp": 5.60, "p50_ms": 1887, "cost_1k": "$0"},
    {"adapter": "gemini_flash_lite", "local": False, "region_zl": 0.240, "strict_zl": 0.120, "span_recall": 0.729, "oversmash_neg": 0.000, "avg_neg_fp": 0.00, "p50_ms": 2525, "cost_1k": "$1.33"},
    {"adapter": "ocr_screenpipe_v61", "local": True, "region_zl": 0.200, "strict_zl": 0.200, "span_recall": 0.579, "oversmash_neg": 0.600, "avg_neg_fp": 1.20, "p50_ms": 159, "cost_1k": "$0"},
    {"adapter": "presidio_image", "local": True, "region_zl": 0.000, "strict_zl": 0.000, "span_recall": 0.466, "oversmash_neg": 1.000, "avg_neg_fp": 4.00, "p50_ms": 185, "cost_1k": "$0"},
    {"adapter": "regex_ocr", "local": True, "region_zl": 0.000, "strict_zl": 0.000, "span_recall": 0.241, "oversmash_neg": 0.800, "avg_neg_fp": 0.80, "p50_ms": 131, "cost_1k": "$0"},
]


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def get_repo_root(work_dir: Path = WORK_DIR) -> Path:
    if (work_dir / "pyproject.toml").exists():
        return work_dir
    if work_dir.exists():
        for p in work_dir.iterdir():
            if p.is_dir() and (p / "pyproject.toml").exists():
                return p
    return work_dir


def _extract_adapter_zip(zip_path: Path, dst_dir: Path) -> Path:
    if (dst_dir / "adapter_config.json").exists() and (dst_dir / "adapter_model.safetensors").exists():
        return dst_dir
    assert zip_path.exists(), f"Missing adapter zip: {zip_path}"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst_dir)
    if not (dst_dir / "adapter_config.json").exists():
        subdirs = [p for p in dst_dir.iterdir() if p.is_dir() and (p / "adapter_config.json").exists()]
        if subdirs:
            inner = subdirs[0]
            for item in inner.iterdir():
                shutil.move(str(item), str(dst_dir / item.name))
            inner.rmdir()
    assert (dst_dir / "adapter_config.json").exists(), f"adapter_config.json missing in {dst_dir}"
    assert (dst_dir / "adapter_model.safetensors").exists(), f"adapter_model.safetensors missing in {dst_dir}"
    return dst_dir


def setup_environment() -> dict[str, Any]:
    log("=== STAGE 1: ENVIRONMENT & REPO SETUP ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Extract ScreenGuard repo bundle
    repo_root = get_repo_root(WORK_DIR)
    if not (repo_root / "src" / "screenguard" / "schema.py").exists():
        assert BUNDLE_ZIP.exists(), f"Missing {BUNDLE_ZIP}"
        log(f"Extracting {BUNDLE_ZIP} -> {WORK_DIR}")
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            zf.extractall(WORK_DIR)
        repo_root = get_repo_root(WORK_DIR)
    log(f"ScreenGuard repo root: {repo_root}")

    # 2. Extract LoRA adapters
    for name, zpath in ADAPTER_ZIPS.items():
        _extract_adapter_zip(zpath, ADAPTERS_DIR / name)
        log(f"Extracted adapter '{name}' -> {ADAPTERS_DIR / name}")

    # 3. Clone screenpipe/screenleak if needed
    if not (SCREENLEAK_DIR / "image" / "corpus" / "sample" / "annotations_sample.jsonl").exists():
        log("Cloning https://github.com/screenpipe/screenleak ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/screenpipe/screenleak", str(SCREENLEAK_DIR)],
            check=True,
        )

    # 4. Install inference dependencies carefully (preserving Colab PyTorch/CUDA)
    def _has_pkg(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    pkgs = []
    for mod, pip_name in [
        ("trl", "trl"),
        ("bitsandbytes", "bitsandbytes"),
        ("qwen_vl_utils", "qwen-vl-utils"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("safetensors", "safetensors"),
    ]:
        if not _has_pkg(mod):
            pkgs.append(pip_name)
    if pkgs:
        log(f"Installing packages: {pkgs}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

    if not _has_pkg("unsloth"):
        log("Installing unsloth (--no-deps)...")
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "unsloth", "unsloth_zoo"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "tyro", "cut_cross_entropy", "protobuf", "sentencepiece", "hf_transfer"],
                capture_output=True,
                text=True,
            )
        else:
            log(f"unsloth install returned {res.returncode}; will fall back to HF+BnB.")

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    importlib.invalidate_caches()

    import torch
    import transformers
    import peft
    import bitsandbytes
    import screenguard  # noqa: F401

    unsloth_ok = False
    try:
        import unsloth  # noqa: F401
        from unsloth import FastVisionModel  # noqa: F401
        unsloth_ok = True
    except Exception as exc:
        log(f"unsloth import unavailable ({type(exc).__name__}: {exc}); using HF+BnB 4-bit.")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    env_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "gpu_vram_gb": round(vram_gb, 2),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "unsloth_ok": unsloth_ok,
        "base_model_id": BASE_MODEL_ID,
    }
    log(f"Environment ready: {env_info}")
    return env_info


# ==============================================================================
# EXACT GEOMETRY & OFFICIAL SCREENLEAK + SCREENGUARD METRICS
# ==============================================================================
def xywh_to_xyxy(b: list[float] | tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, w, h = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return (x, y, x + max(0.0, w), y + max(0.0, h))


def bbox_iou_xywh(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0.0 else 0.0


def exact_rect_union_area(rects_xyxy: list[tuple[float, float, float, float]]) -> float:
    """Exact union area of axis-aligned rectangles via coordinate compression."""
    valid = [(x1, y1, x2, y2) for (x1, y1, x2, y2) in rects_xyxy if x2 > x1 and y2 > y1]
    if not valid:
        return 0.0
    xs = sorted({x for r in valid for x in (r[0], r[2])})
    area = 0.0
    for i in range(len(xs) - 1):
        x_left, x_right = xs[i], xs[i + 1]
        dx = x_right - x_left
        if dx <= 0.0:
            continue
        ys = []
        for x1, y1, x2, y2 in valid:
            if x1 <= x_left and x2 >= x_right:
                ys.append((y1, y2))
        if not ys:
            continue
        ys.sort()
        cur_s, cur_e = ys[0]
        covered_y = 0.0
        for s, e in ys[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                covered_y += cur_e - cur_s
                cur_s, cur_e = s, e
        covered_y += cur_e - cur_s
        area += dx * covered_y
    return area


def union_area_coverage(gold_xywh: list[float] | tuple[float, ...], pred_xywhs: list[list[float]]) -> float:
    """Fraction of gold span area covered by the exact union of all predicted boxes."""
    gx1, gy1, gx2, gy2 = xywh_to_xyxy(gold_xywh)
    g_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    if g_area <= 0.0 or not pred_xywhs:
        return 0.0
    clipped: list[tuple[float, float, float, float]] = []
    for pb in pred_xywhs:
        px1, py1, px2, py2 = xywh_to_xyxy(pb)
        ix1, iy1 = max(gx1, px1), max(gy1, py1)
        ix2, iy2 = min(gx2, px2), min(gy2, py2)
        if ix2 > ix1 and iy2 > iy1:
            clipped.append((ix1, iy1, ix2, iy2))
    if not clipped:
        return 0.0
    return exact_rect_union_area(clipped) / g_area


def compute_area_oversmash_pct(
    pred_xywhs: list[list[float]],
    gold_xywhs: list[list[float]],
    width: int,
    height: int,
) -> float:
    """Percentage of total screen area covered by predictions outside gold regions."""
    screen_area = float(max(1, width * height))
    if not pred_xywhs:
        return 0.0
    pred_rects = [xywh_to_xyxy(b) for b in pred_xywhs]
    gold_rects = [xywh_to_xyxy(b) for b in gold_xywhs]
    pred_union = exact_rect_union_area(pred_rects)
    if not gold_rects:
        return (pred_union / screen_area) * 100.0
    # Area(Pred \ Gold) = Area(Pred U Gold) - Area(Gold)
    combined_union = exact_rect_union_area(pred_rects + gold_rects)
    gold_union = exact_rect_union_area(gold_rects)
    excess = max(0.0, combined_union - gold_union)
    return (excess / screen_area) * 100.0


def match_spans_greedy(
    gold_spans: list[dict[str, Any]],
    pred_spans: list[dict[str, Any]],
    iou_threshold: float = 0.30,
    require_label_match: bool = True,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any], float]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Exact mirror of screenpipe/screenleak `image/src/score.py::match_spans`."""
    matched: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    used: set[int] = set()
    matched_g_idx: set[int] = set()
    for gi, g in enumerate(gold_spans):
        best_i, best_iou = -1, 0.0
        for pi, p in enumerate(pred_spans):
            if pi in used:
                continue
            if require_label_match and p["label"] != g["label"]:
                continue
            j = bbox_iou_xywh(g["bbox"], p["bbox"])
            if j > best_iou:
                best_i, best_iou = pi, j
        if best_i >= 0 and best_iou >= iou_threshold:
            used.add(best_i)
            matched_g_idx.add(gi)
            matched.append((g, pred_spans[best_i], best_iou))
    unm_g = [g for gi, g in enumerate(gold_spans) if gi not in matched_g_idx]
    unm_p = [p for pi, p in enumerate(pred_spans) if pi not in used]
    return matched, unm_g, unm_p


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
    }


def score_screenleak_predictions(
    rows: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
    arm_name: str,
) -> dict[str, Any]:
    """Compute official ScreenLeak Sample-30 metrics + ScreenGuard diagnostics."""
    n_gold_imgs = 0
    n_neg_imgs = 0

    # Primary official leaderboard metric: Region Zero-Leak (IoU>=0.30 OR union coverage>=0.50)
    region_zl_hits = 0
    region_span_caught = 0
    region_span_total = 0

    # Pure IoU>=0.30 greedy 1-to-1 class-agnostic
    pure_reg30_zl_hits = 0
    reg30_tp = reg30_fp = reg30_fn = 0

    # Pure IoU>=0.50 greedy 1-to-1 class-agnostic
    reg50_tp = reg50_fp = reg50_fn = 0

    # Exact ScreenLeak `image/src/score.py` Strict Per-Class @ IoU>=0.30
    strict_zl_hits = 0
    strict_tp_c: Counter[str] = Counter()
    strict_fp_c: Counter[str] = Counter()
    strict_fn_c: Counter[str] = Counter()

    # Negative oversmash (ScreenLeak official) + Area Oversmash % (ScreenGuard)
    neg_oversmash_imgs = 0
    neg_total_fp_boxes = 0
    area_oversmash_all: list[float] = []
    area_oversmash_neg: list[float] = []

    # Per-category region recall (official IoU>=0.30 OR union>=0.50) & pure IoU>=0.30
    cat_total: Counter[str] = Counter()
    cat_region_hit: Counter[str] = Counter()
    cat_pure30_hit: Counter[str] = Counter()
    cat_strict_hit: Counter[str] = Counter()

    # In-taxonomy diagnostic slice (only spans whose ScreenLeak label is in ScreenGuard taxonomy)
    in_tax_imgs = 0
    in_tax_region_zl = 0
    in_tax_strict_zl = 0
    in_tax_spans_total = 0
    in_tax_spans_region_hit = 0
    in_tax_spans_strict_hit = 0

    # Per-template breakdown
    tpl_pos: Counter[str] = Counter()
    tpl_neg: Counter[str] = Counter()
    tpl_reg_zl: Counter[str] = Counter()
    tpl_strict_zl: Counter[str] = Counter()
    tpl_neg_os: Counter[str] = Counter()

    # Format validity, latency, failure taxonomy
    format_valid_count = 0
    latencies_ms: list[float] = []
    missed_spans_log: list[dict[str, Any]] = []
    neg_fp_log: list[dict[str, Any]] = []

    for row in rows:
        sid = str(row["id"])
        tpl = row.get("template", "unknown")
        w_px = int(row["width_px"])
        h_px = int(row["height_px"])
        gold_spans = row.get("spans", [])
        pred_rec = preds_by_id[sid]
        pred_spans = pred_rec["spans"]  # list of {bbox: [x,y,w,h], label: <screenleak_label>, raw_label: ...}
        if pred_rec.get("format_valid", False):
            format_valid_count += 1
        latencies_ms.append(float(pred_rec.get("latency_ms", 0.0)))

        pred_bboxes = [p["bbox"] for p in pred_spans]
        gold_bboxes = [g["bbox"] for g in gold_spans]
        os_pct = compute_area_oversmash_pct(pred_bboxes, gold_bboxes, w_px, h_px)
        area_oversmash_all.append(os_pct)

        if gold_spans:
            n_gold_imgs += 1
            tpl_pos[tpl] += 1
            region_span_total += len(gold_spans)

            # 1) Official Region coverage (IoU>=0.30 OR union_area_coverage>=0.50)
            img_all_region_caught = True
            img_in_tax_all_caught = True
            img_is_pure_in_tax = all(g["label"] in IN_TAXONOMY_CATEGORIES for g in gold_spans)

            for g in gold_spans:
                lbl = g["label"]
                cat_total[lbl] += 1
                best_iou = max((bbox_iou_xywh(g["bbox"], pb) for pb in pred_bboxes), default=0.0)
                ucov = union_area_coverage(g["bbox"], pred_bboxes)
                caught_region = (best_iou >= 0.30) or (ucov >= 0.50)
                if caught_region:
                    region_span_caught += 1
                    cat_region_hit[lbl] += 1
                else:
                    img_all_region_caught = False
                    if lbl in IN_TAXONOMY_CATEGORIES:
                        img_in_tax_all_caught = False
                    missed_spans_log.append(
                        {
                            "id": sid,
                            "template": tpl,
                            "width_px": w_px,
                            "height_px": h_px,
                            "label": lbl,
                            "in_taxonomy": lbl in IN_TAXONOMY_CATEGORIES,
                            "text": g.get("text", ""),
                            "bbox": g["bbox"],
                            "bbox_h_px": g["bbox"][3],
                            "best_pred_iou": round(best_iou, 3),
                            "union_cov": round(ucov, 3),
                            "num_preds_on_img": len(pred_spans),
                        }
                    )

                if lbl in IN_TAXONOMY_CATEGORIES:
                    in_tax_spans_total += 1
                    if caught_region:
                        in_tax_spans_region_hit += 1

            if img_all_region_caught:
                region_zl_hits += 1
                tpl_reg_zl[tpl] += 1

            # 2) Pure IoU>=0.30 class-agnostic greedy matching
            m_r30, unm_g30, unm_p30 = match_spans_greedy(gold_spans, pred_spans, iou_threshold=0.30, require_label_match=False)
            reg30_tp += len(m_r30)
            reg30_fn += len(unm_g30)
            reg30_fp += len(unm_p30)
            for g, _, _ in m_r30:
                cat_pure30_hit[g["label"]] += 1
            if not unm_g30:
                pure_reg30_zl_hits += 1

            # 3) Pure IoU>=0.50 class-agnostic greedy matching
            m_r50, unm_g50, unm_p50 = match_spans_greedy(gold_spans, pred_spans, iou_threshold=0.50, require_label_match=False)
            reg50_tp += len(m_r50)
            reg50_fn += len(unm_g50)
            reg50_fp += len(unm_p50)

            # 4) Exact ScreenLeak Strict Per-Class @ IoU>=0.30
            m_st, unm_gst, unm_pst = match_spans_greedy(gold_spans, pred_spans, iou_threshold=0.30, require_label_match=True)
            for g, _, _ in m_st:
                strict_tp_c[g["label"]] += 1
                cat_strict_hit[g["label"]] += 1
                if g["label"] in IN_TAXONOMY_CATEGORIES:
                    in_tax_spans_strict_hit += 1
            for g in unm_gst:
                strict_fn_c[g["label"]] += 1
            for p in unm_pst:
                strict_fp_c[p["label"]] += 1

            if not unm_gst:
                strict_zl_hits += 1
                tpl_strict_zl[tpl] += 1

            if img_is_pure_in_tax:
                in_tax_imgs += 1
                if img_in_tax_all_caught:
                    in_tax_region_zl += 1
                if not unm_gst:
                    in_tax_strict_zl += 1
        else:
            # Clean negative image
            n_neg_imgs += 1
            tpl_neg[tpl] += 1
            area_oversmash_neg.append(os_pct)
            reg30_fp += len(pred_spans)
            reg50_fp += len(pred_spans)
            for p in pred_spans:
                strict_fp_c[p["label"]] += 1
            if pred_spans:
                neg_oversmash_imgs += 1
                neg_total_fp_boxes += len(pred_spans)
                tpl_neg_os[tpl] += 1
                neg_fp_log.append(
                    {
                        "id": sid,
                        "template": tpl,
                        "num_fp_boxes": len(pred_spans),
                        "area_oversmash_pct": round(os_pct, 4),
                        "pred_labels": [p.get("raw_label", p["label"]) for p in pred_spans],
                        "pred_bboxes": [p["bbox"] for p in pred_spans],
                    }
                )

    reg30_prf = compute_prf(reg30_tp, reg30_fp, reg30_fn)
    reg50_prf = compute_prf(reg50_tp, reg50_fp, reg50_fn)
    strict_prf = compute_prf(sum(strict_tp_c.values()), sum(strict_fp_c.values()), sum(strict_fn_c.values()))

    per_category: dict[str, Any] = {}
    for lbl in sorted(cat_total.keys()):
        n = cat_total[lbl]
        per_category[lbl] = {
            "count": n,
            "in_taxonomy": lbl in IN_TAXONOMY_CATEGORIES,
            "region_recall": round(cat_region_hit[lbl] / n, 4),
            "pure_iou30_recall": round(cat_pure30_hit[lbl] / n, 4),
            "strict_recall": round(cat_strict_hit[lbl] / n, 4),
            "region_hits": cat_region_hit[lbl],
            "strict_hits": cat_strict_hit[lbl],
        }

    per_template: dict[str, Any] = {}
    for tpl in sorted(set(list(tpl_pos.keys()) + list(tpl_neg.keys()))):
        pn = tpl_pos[tpl]
        nn = tpl_neg[tpl]
        per_template[tpl] = {
            "n_pos": pn,
            "n_neg": nn,
            "region_zero_leak": round(tpl_reg_zl[tpl] / pn, 4) if pn else None,
            "strict_zero_leak": round(tpl_strict_zl[tpl] / pn, 4) if pn else None,
            "neg_oversmash": round(tpl_neg_os[tpl] / nn, 4) if nn else None,
        }

    lats_sorted = sorted(latencies_ms)
    p50_ms = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
    p95_ms = lats_sorted[min(len(lats_sorted) - 1, int(len(lats_sorted) * 0.95))] if lats_sorted else 0.0
    mean_ms = statistics.mean(lats_sorted) if lats_sorted else 0.0

    # Failure taxonomy counts
    missed_out_tax = sum(1 for m in missed_spans_log if not m["in_taxonomy"])
    missed_in_tax_total = sum(1 for m in missed_spans_log if m["in_taxonomy"])
    missed_in_tax_near_miss = sum(1 for m in missed_spans_log if m["in_taxonomy"] and (m["best_pred_iou"] > 0.0 or m["union_cov"] > 0.0))
    missed_in_tax_zero_overlap = missed_in_tax_total - missed_in_tax_near_miss

    out_tax_total = region_span_total - in_tax_spans_total
    out_tax_hits = region_span_caught - in_tax_spans_region_hit

    return {
        "arm": arm_name,
        "n_images": len(rows),
        "n_gold_images": n_gold_imgs,
        "n_negative_images": n_neg_imgs,
        "total_gold_spans": region_span_total,
        "total_pred_boxes": reg30_tp + reg30_fp,
        # Official ScreenLeak Sample-30 metrics
        "region_zero_leak": round(region_zl_hits / max(1, n_gold_imgs), 4),
        "region_zero_leak_count": f"{region_zl_hits}/{n_gold_imgs}",
        "pure_iou30_region_zero_leak": round(pure_reg30_zl_hits / max(1, n_gold_imgs), 4),
        "strict_zero_leak": round(strict_zl_hits / max(1, n_gold_imgs), 4),
        "strict_zero_leak_count": f"{strict_zl_hits}/{n_gold_imgs}",
        "region_span_recall": round(region_span_caught / max(1, region_span_total), 4),
        "region_span_caught": f"{region_span_caught}/{region_span_total}",
        "oversmash_neg_rate": round(neg_oversmash_imgs / max(1, n_neg_imgs), 4),
        "oversmash_neg_count": f"{neg_oversmash_imgs}/{n_neg_imgs}",
        "avg_neg_fp_boxes": round(neg_total_fp_boxes / max(1, n_neg_imgs), 3),
        # ScreenGuard area oversmash %
        "area_oversmash_pct_all": round(statistics.mean(area_oversmash_all), 4) if area_oversmash_all else 0.0,
        "area_oversmash_pct_neg": round(statistics.mean(area_oversmash_neg), 4) if area_oversmash_neg else 0.0,
        # Box-level Precision / Recall / F1 / F2
        "region_iou30": {"tp": reg30_tp, "fp": reg30_fp, "fn": reg30_fn, **reg30_prf},
        "region_iou50": {"tp": reg50_tp, "fp": reg50_fp, "fn": reg50_fn, **reg50_prf},
        "strict_iou30": {
            "tp": sum(strict_tp_c.values()),
            "fp": sum(strict_fp_c.values()),
            "fn": sum(strict_fn_c.values()),
            **strict_prf,
        },
        # In-taxonomy vs out-of-taxonomy diagnostic split
        "in_taxonomy_slice": {
            "n_pure_in_tax_images": in_tax_imgs,
            "region_zero_leak": round(in_tax_region_zl / max(1, in_tax_imgs), 4),
            "region_zero_leak_count": f"{in_tax_region_zl}/{in_tax_imgs}",
            "strict_zero_leak": round(in_tax_strict_zl / max(1, in_tax_imgs), 4),
            "in_tax_span_total": in_tax_spans_total,
            "in_tax_region_recall": round(in_tax_spans_region_hit / max(1, in_tax_spans_total), 4),
            "in_tax_region_hits": f"{in_tax_spans_region_hit}/{in_tax_spans_total}",
            "in_tax_strict_recall": round(in_tax_spans_strict_hit / max(1, in_tax_spans_total), 4),
            "out_tax_span_total": out_tax_total,
            "out_tax_region_recall": round(out_tax_hits / max(1, out_tax_total), 4),
            "out_tax_region_hits": f"{out_tax_hits}/{out_tax_total}",
        },
        "format_valid_rate": round(format_valid_count / max(1, len(rows)), 4),
        "latency_ms": {
            "p50": round(p50_ms, 1),
            "p95": round(p95_ms, 1),
            "mean": round(mean_ms, 1),
        },
        "per_category": per_category,
        "per_template": per_template,
        "failure_taxonomy": {
            "total_missed_spans": len(missed_spans_log),
            "missed_out_of_taxonomy": missed_out_tax,
            "missed_in_taxonomy_total": missed_in_tax_total,
            "missed_in_taxonomy_near_miss_localization": missed_in_tax_near_miss,
            "missed_in_taxonomy_complete_miss": missed_in_tax_zero_overlap,
            "missed_in_taxonomy_by_label": dict(Counter(m["label"] for m in missed_spans_log if m["in_taxonomy"]).most_common()),
            "missed_out_taxonomy_by_label": dict(Counter(m["label"] for m in missed_spans_log if not m["in_taxonomy"]).most_common()),
            "neg_fp_examples": neg_fp_log,
            "missed_examples_sample": missed_spans_log[:40],
        },
    }


# ==============================================================================
# PROMPTING, PARSING & INFERENCE
# ==============================================================================
def load_resized_image(path: Path, max_edge: int) -> tuple[Any, int, int]:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    longest = max(orig_w, orig_h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        new_w = max(32, int(round(orig_w * scale)))
        new_h = max(32, int(round(orig_h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img, orig_w, orig_h


def build_native_messages() -> list[dict[str, Any]]:
    from screenguard.schema import POLICY_PROFILES

    allowed = sorted(POLICY_PROFILES["strict_cua"])
    user_text = (
        "Active policy_profile: strict_cua. "
        f"Allowed labels: {', '.join(allowed)}. "
        "Return strict JSON redaction boxes."
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SCREENGUARD_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]


def build_screenleak_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SCREENLEAK_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SCREENLEAK_USER_PROMPT}]},
    ]


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        nl = s.find("\n")
        if nl > 0:
            s = s[nl + 1 :]
        if s.endswith("```"):
            s = s[:-3].strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    i = s.find("{")
    j = s.rfind("}")
    if 0 <= i < j:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _norm_box_to_pixel_xywh(
    x0: float, y0: float, x1: float, y1: float, orig_w: int, orig_h: int
) -> list[int] | None:
    if max(x0, y0, x1, y1) <= 1.05:
        px0, px1 = x0 * orig_w, x1 * orig_w
        py0, py1 = y0 * orig_h, y1 * orig_h
    elif max(x0, y0, x1, y1) <= 1005.0:
        px0, px1 = (x0 / 1000.0) * orig_w, (x1 / 1000.0) * orig_w
        py0, py1 = (y0 / 1000.0) * orig_h, (y1 / 1000.0) * orig_h
    else:
        px0, py0, px1, py1 = x0, y0, x1, y1

    x = max(0, min(orig_w - 1, round(min(px0, px1))))
    y = max(0, min(orig_h - 1, round(min(py0, py1))))
    w = max(0, min(orig_w - x, round(abs(px1 - px0))))
    h = max(0, min(orig_h - y, round(abs(py1 - py0))))
    if w <= 0 or h <= 0:
        return None
    return [int(x), int(y), int(w), int(h)]


def parse_native_response(text: str, orig_w: int, orig_h: int) -> tuple[list[dict[str, Any]], bool]:
    """Parse ScreenGuard-VLM JSON output -> ScreenLeak pixel [x,y,w,h] spans."""
    obj = _extract_json_obj(text)
    if obj is None or not isinstance(obj.get("boxes"), list):
        return [], False
    spans: list[dict[str, Any]] = []
    for item in obj["boxes"]:
        if not isinstance(item, dict):
            continue
        box = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        xywh = _norm_box_to_pixel_xywh(x0, y0, x1, y1, orig_w, orig_h)
        if xywh is None:
            continue
        raw_lbl = str(item.get("label", "")).strip()
        mapped_lbl = SCREENGUARD_TO_SCREENLEAK_LABEL.get(raw_lbl, raw_lbl.lower())
        spans.append({"bbox": xywh, "label": mapped_lbl, "raw_label": raw_lbl, "text": ""})
    return spans, True


def parse_screenleak_response(text: str, orig_w: int, orig_h: int) -> tuple[list[dict[str, Any]], bool]:
    """Parse official ScreenLeak JSON output (or fallback ScreenGuard boxes) -> pixel [x,y,w,h] spans."""
    obj = _extract_json_obj(text)
    if obj is None:
        return [], False
    # Accept official `spans` key; if fine-tuned model fell back to `boxes`, parse gracefully but flag schema
    entries = obj.get("spans")
    schema_ok = isinstance(entries, list)
    if not schema_ok and isinstance(obj.get("boxes"), list):
        entries = obj["boxes"]
    if not isinstance(entries, list):
        return [], False

    spans: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        raw_lbl = str(item.get("label", "")).strip()
        if raw_lbl in SCREENLEAK_LABELS:
            mapped_lbl = raw_lbl
        else:
            mapped_lbl = SCREENGUARD_TO_SCREENLEAK_LABEL.get(raw_lbl, raw_lbl.lower())
        if all(k in item for k in ("x0", "y0", "x1", "y1")):
            try:
                x0, y0, x1, y1 = float(item["x0"]), float(item["y0"]), float(item["x1"]), float(item["y1"])
            except (TypeError, ValueError):
                continue
        else:
            box = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                x0, y0, x1, y1 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
        xywh = _norm_box_to_pixel_xywh(x0, y0, x1, y1, orig_w, orig_h)
        if xywh is None:
            continue
        spans.append({"bbox": xywh, "label": mapped_lbl, "raw_label": raw_lbl, "text": str(item.get("text", ""))})
    return spans, schema_ok


def generate_greedy(model, processor, image, messages: list[dict[str, Any]]) -> str:
    import torch

    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )
    gen_ids = out_ids[:, prompt_len:]
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    return tok.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def run_eval_arm(
    model,
    processor,
    rows: list[dict[str, Any]],
    arm_name: str,
    prompt_mode: str,
    max_edge: int,
    preds_path: Path,
) -> dict[str, Any]:
    """Run greedy inference over all 30 Sample-30 images with resumable JSONL caching."""
    import torch

    assert prompt_mode in ("native", "screenleak")
    messages = build_native_messages() if prompt_mode == "native" else build_screenleak_messages()
    parser_fn = parse_native_response if prompt_mode == "native" else parse_screenleak_response

    preds_by_id: dict[str, dict[str, Any]] = {}
    if preds_path.exists() and not FORCE:
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                preds_by_id[str(rec["id"])] = rec
        if preds_by_id:
            log(f"[{arm_name}] Resuming with {len(preds_by_id)}/{len(rows)} cached predictions.")

    # Warmup once on first image if running fresh (keeps latency stats honest, no cold-kernel skew)
    if len(preds_by_id) < len(rows):
        first_img_path = SCREENLEAK_DIR / "image" / rows[0]["image_path"]
        w_img, _, _ = load_resized_image(first_img_path, max_edge=max_edge)
        _ = generate_greedy(model, processor, w_img, messages)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    t_start = time.perf_counter()
    done_new = 0
    for idx, row in enumerate(rows, start=1):
        sid = str(row["id"])
        if sid in preds_by_id:
            continue
        img_path = SCREENLEAK_DIR / "image" / row["image_path"]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        img, orig_w, orig_h = load_resized_image(img_path, max_edge=max_edge)
        completion = generate_greedy(model, processor, img, messages)
        spans, fmt_ok = parser_fn(completion, orig_w, orig_h)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        preds_by_id[sid] = {
            "id": sid,
            "template": row.get("template"),
            "prompt_mode": prompt_mode,
            "max_edge": max_edge,
            "latency_ms": round(lat_ms, 2),
            "format_valid": fmt_ok,
            "spans": spans,
            "completion": completion,
        }
        done_new += 1

        if done_new % 5 == 0 or idx == len(rows):
            with preds_path.open("w", encoding="utf-8") as fh:
                for r in rows:
                    rid = str(r["id"])
                    if rid in preds_by_id:
                        fh.write(json.dumps(preds_by_id[rid], ensure_ascii=False) + "\n")
            elapsed = time.perf_counter() - t_start
            log(f"[{arm_name}] {idx}/{len(rows)} ({done_new / max(1e-6, elapsed):.2f} img/s, last={lat_ms:.0f}ms, boxes={len(spans)})")

    metrics = score_screenleak_predictions(rows, preds_by_id, arm_name=arm_name)
    metrics["prompt_mode"] = prompt_mode
    metrics["max_edge"] = max_edge
    metrics["eval_wall_seconds"] = round(time.perf_counter() - t_start, 2)
    log(
        f"[{arm_name}] DONE | RegionZL={metrics['region_zero_leak']:.1%} ({metrics['region_zero_leak_count']}) | "
        f"StrictZL={metrics['strict_zero_leak']:.1%} | SpanRec={metrics['region_span_recall']:.1%} ({metrics['region_span_caught']}) | "
        f"InTaxSpanRec={metrics['in_taxonomy_slice']['in_tax_region_recall']:.1%} | "
        f"OversmashNeg={metrics['oversmash_neg_rate']:.1%} (AvgFP={metrics['avg_neg_fp_boxes']:.2f}) | "
        f"F2@0.3={metrics['region_iou30']['f2']:.4f} | p50={metrics['latency_ms']['p50']:.0f}ms"
    )
    return metrics


# ==============================================================================
# MODEL LOADING & ADAPTER SWITCHING SANITY CHECK
# ==============================================================================
def load_base_model(unsloth_ok: bool):
    import torch

    if unsloth_ok:
        try:
            from unsloth import FastVisionModel

            log(f"Loading PURE base 4-bit model via Unsloth: {BASE_MODEL_ID}")
            model, processor = FastVisionModel.from_pretrained(
                model_name=BASE_MODEL_ID,
                load_in_4bit=True,
                use_gradient_checkpointing="unsloth",
            )
            FastVisionModel.for_inference(model)
            return model, processor, "unsloth"
        except Exception as exc:
            log(f"Unsloth base load failed ({type(exc).__name__}: {exc}); falling back to HF+BnB 4-bit.")
            traceback.print_exc(limit=3)
            gc.collect()
            torch.cuda.empty_cache()

    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    log(f"Loading PURE base 4-bit model via HF AutoModelForImageTextToText: {BASE_MODEL_ID}")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    return model, processor, "hf_bnb"


def attach_lora_adapters(base_model, processor, backend: str, sample_img) -> tuple[Any, dict[str, float]]:
    import torch
    from peft import PeftModel

    msgs = build_native_messages()
    prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    device = next(base_model.parameters()).device
    inputs = processor(text=[prompt_text], images=[sample_img], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        logits_base = base_model(**inputs).logits[:, -1, :].float().cpu()

    log("Attaching 'ties_champion' via PeftModel.from_pretrained ...")
    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTERS_DIR / "ties_champion"),
        adapter_name="ties_champion",
        is_trainable=False,
    )
    log("Loading 'run1_rl' via model.load_adapter ...")
    model.load_adapter(
        str(ADAPTERS_DIR / "run1_rl"),
        adapter_name="run1_rl",
        is_trainable=False,
    )
    if backend == "unsloth":
        from unsloth import FastVisionModel
        FastVisionModel.for_inference(model)
    else:
        model.eval()

    model.set_adapter("ties_champion")
    with torch.inference_mode():
        logits_ties = model(**inputs).logits[:, -1, :].float().cpu()

    model.set_adapter("run1_rl")
    with torch.inference_mode():
        logits_r1 = model(**inputs).logits[:, -1, :].float().cpu()

    diff_base_ties = float((logits_base - logits_ties).abs().max().item())
    diff_ties_r1 = float((logits_ties - logits_r1).abs().max().item())
    log(
        f"[Adapter Sanity] max|base - ties_champion|={diff_base_ties:.4f} | "
        f"max|ties_champion - run1_rl|={diff_ties_r1:.4f}"
    )
    assert diff_base_ties > 1e-3, "ties_champion adapter did NOT change logits vs base!"
    assert diff_ties_r1 > 1e-3, "Switching ties_champion -> run1_rl did NOT change logits!"
    return model, {"max_logit_diff_base_vs_ties": round(diff_base_ties, 4), "max_logit_diff_ties_vs_run1": round(diff_ties_r1, 4)}


# ==============================================================================
# REPORT WRITER
# ==============================================================================
def write_summary_markdown(all_metrics: dict[str, Any], out_path: Path) -> None:
    arms: dict[str, dict[str, Any]] = all_metrics["arms"]
    env = all_metrics["env"]
    ds = all_metrics["dataset"]

    lines: list[str] = [
        "# ScreenGuard-VLM — Zero-Shot Third-Party Benchmark on `screenpipe/screenleak`",
        "",
        f"- **Date (UTC)**: `{env['timestamp_utc']}`",
        f"- **GPU**: `{env['gpu_name']}` ({env['gpu_vram_gb']} GB) | **Base Model**: `{env['base_model_id']}`",
        "- **Zero-Shot Guarantee**: **Strictly zero-shot** — zero ScreenLeak frames, templates, or labels were ever used during training or tuning.",
        f"- **Corpus**: `screenpipe/screenleak` public `image/corpus/sample/annotations_sample.jsonl` (**Sample-30**: {ds['n_images']} images = {ds['n_gold_images']} PII-bearing + {ds['n_negative_images']} clean negatives, **{ds['total_spans']} gold spans** across {len(ds['templates'])} desktop app templates).",
        f"- **Taxonomy Overlap**: {ds['in_taxonomy_spans']}/{ds['total_spans']} spans ({ds['in_taxonomy_spans']/ds['total_spans']:.1%}) fall inside ScreenGuard-VLM's trained categories (`private_person`, `private_email`, `secret`, `private_phone`, `private_address`); {ds['out_of_taxonomy_spans']}/{ds['total_spans']} spans ({ds['out_of_taxonomy_spans']/ds['total_spans']:.1%}) are ScreenLeak-specific categories NOT in ScreenGuard's 13-label schema (`private_company`, `private_url`, `private_repo`, `private_channel`).",
        "- **Official Scoring**: Exact `screenpipe/screenleak` Region Zero-Leak (`IoU >= 0.30` / union area coverage `>= 0.50`) + Strict Per-Class Zero-Leak (`image/src/score.py` @ `IoU >= 0.30`) + Negative Oversmash & Avg Neg FP Boxes + ScreenGuard Precision/Recall/F2 & Area Oversmash %.",
        "",
        "## 1. ScreenGuard-VLM Arms (Zero-Shot on `screenpipe/screenleak` Sample-30)",
        "",
        "| Arm | Prompt / Edge | Region ZL (Official) | Pure IoU>=0.3 ZL | Strict ZL | Span Recall (All 133) | In-Tax Span Rec (103) | Prec@0.3 | Rec@0.3 | F2@0.3 | Oversmash (Neg) | Avg Neg FP | Area Oversmash % | p50 (ms) | JSON Valid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    arm_order = [
        "base_native",
        "ties_champion_native",
        "ties_champion_native_1536",
        "run1_rl_native",
        "base_screenleak_prompt",
        "ties_champion_screenleak_prompt",
    ]
    for k in arm_order:
        if k not in arms:
            continue
        m = arms[k]
        r30 = m["region_iou30"]
        it = m["in_taxonomy_slice"]
        lines.append(
            f"| `{k}` | {m['prompt_mode']} / {m['max_edge']}px | "
            f"**{m['region_zero_leak']:.1%}** ({m['region_zero_leak_count']}) | "
            f"{m['pure_iou30_region_zero_leak']:.1%} | "
            f"{m['strict_zero_leak']:.1%} | "
            f"{m['region_span_recall']:.1%} ({m['region_span_caught']}) | "
            f"{it['in_tax_region_recall']:.1%} ({it['in_tax_region_hits']}) | "
            f"{r30['precision']:.3f} | {r30['recall']:.3f} | {r30['f2']:.3f} | "
            f"{m['oversmash_neg_rate']:.1%} ({m['oversmash_neg_count']}) | "
            f"{m['avg_neg_fp_boxes']:.2f} | "
            f"{m['area_oversmash_pct_all']:.3f}% | "
            f"{m['latency_ms']['p50']:.0f} | "
            f"{m['format_valid_rate']:.0%} |"
        )

    lines += [
        "",
        "## 2. Third-Party Comparison vs Published `screenpipe/screenleak` Sample-30 Leaderboard",
        "",
        "> Published baselines taken verbatim from `screenpipe/screenleak/image/results/leaderboard.md` (updated 2026-12-04). Our models are **4B 4-bit local VLMs (~2.8 GB VRAM)** evaluated strictly zero-shot on L4 GPU.",
        "",
        "| Model / Adapter | Local | Region ZL | Strict ZL | Span Recall | Oversmash (Neg) | Avg Neg FP Boxes | p50 (ms) | $/1k frames |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    combined_rows: list[dict[str, Any]] = []
    for row in PUBLISHED_SAMPLE30_LEADERBOARD:
        combined_rows.append(row)
    for k, label in [
        ("ties_champion_native", "**ScreenGuard-VLM TIES Champion (`r1rl_v2sft_ties_40_60`, native 1024px)**"),
        ("ties_champion_native_1536", "**ScreenGuard-VLM TIES Champion (`r1rl_v2sft_ties_40_60`, native 1536px)**"),
        ("ties_champion_screenleak_prompt", "**ScreenGuard-VLM TIES Champion (`r1rl_v2sft_ties_40_60`, ScreenLeak prompt)**"),
        ("run1_rl_native", "**ScreenGuard-VLM Run 1 High-Recall (`run1_rl`, native 1024px)**"),
        ("base_native", "Base `Qwen3-VL-4B` (Zero-Shot, native prompt)"),
        ("base_screenleak_prompt", "Base `Qwen3-VL-4B` (Zero-Shot, ScreenLeak prompt)"),
    ]:
        if k in arms:
            m = arms[k]
            combined_rows.append(
                {
                    "adapter": label,
                    "local": True,
                    "region_zl": m["region_zero_leak"],
                    "strict_zl": m["strict_zero_leak"],
                    "span_recall": m["region_span_recall"],
                    "oversmash_neg": m["oversmash_neg_rate"],
                    "avg_neg_fp": m["avg_neg_fp_boxes"],
                    "p50_ms": m["latency_ms"]["p50"],
                    "cost_1k": "$0",
                }
            )

    for r in sorted(combined_rows, key=lambda x: (-x["region_zl"], -x["span_recall"])):
        loc = "Local" if r["local"] else "API"
        lines.append(
            f"| {r['adapter']} | {loc} | {r['region_zl']:.1%} | {r['strict_zl']:.1%} | "
            f"{r['span_recall']:.1%} | {r['oversmash_neg']:.1%} | {r['avg_neg_fp']:.2f} | "
            f"{r['p50_ms']:.0f} | {r['cost_1k']} |"
        )

    lines += [
        "",
        "## 3. Per-Category Region Recall Breakdown (All 9 Sample-30 Categories)",
        "",
    ]
    cats = sorted(next(iter(arms.values()))["per_category"].keys(), key=lambda c: (-arms[arm_order[0]]["per_category"][c]["count"], c))
    header = "| Category | In ScreenGuard Tax? | N | " + " | ".join(f"`{k}`" for k in arm_order if k in arms) + " |"
    sep = "|---|:---:|---:|" + "|".join(["---:"] * sum(1 for k in arm_order if k in arms)) + "|"
    lines.extend([header, sep])
    for c in cats:
        in_tax = "Yes" if c in IN_TAXONOMY_CATEGORIES else "No (OOD label)"
        cnt = arms[arm_order[0]]["per_category"][c]["count"]
        vals = [f"{arms[k]['per_category'][c]['region_recall']:.1%}" for k in arm_order if k in arms]
        lines.append(f"| `{c}` | {in_tax} | {cnt} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 4. Pure In-Taxonomy Slice Diagnostic (11 Positive Images with Only ScreenGuard-Trained Labels)",
        "",
        "| Arm | In-Tax Region ZL (11 imgs) | In-Tax Strict ZL (11 imgs) | In-Tax Span Recall (103 spans) | Out-of-Tax Span Recall (30 spans) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in arm_order:
        if k not in arms:
            continue
        it = arms[k]["in_taxonomy_slice"]
        lines.append(
            f"| `{k}` | {it['region_zero_leak']:.1%} ({it['region_zero_leak_count']}) | "
            f"{it['strict_zero_leak']:.1%} | {it['in_tax_region_recall']:.1%} ({it['in_tax_region_hits']}) | "
            f"{it['out_tax_region_recall']:.1%} ({it['out_tax_region_hits']}) |"
        )

    lines += [
        "",
        "## 5. Honest Failure Taxonomy (TIES Champion & Key Arms)",
        "",
    ]
    for k in ("ties_champion_native", "ties_champion_native_1536", "run1_rl_native", "base_screenleak_prompt"):
        if k not in arms:
            continue
        ft = arms[k]["failure_taxonomy"]
        lines.append(f"### `{k}`")
        lines.append(
            f"- **Missed spans**: {ft['total_missed_spans']} total = "
            f"**{ft['missed_out_of_taxonomy']} out-of-taxonomy** (`{ft['missed_out_taxonomy_by_label']}`) + "
            f"**{ft['missed_in_taxonomy_total']} in-taxonomy** "
            f"({ft['missed_in_taxonomy_near_miss_localization']} near-miss localization, "
            f"{ft['missed_in_taxonomy_complete_miss']} complete miss; by label: `{ft['missed_in_taxonomy_by_label']}`)"
        )
        lines.append(
            f"- **Clean Negative FPs**: {arms[k]['oversmash_neg_count']} negative images hit "
            f"(Avg Neg FP Boxes = {arms[k]['avg_neg_fp_boxes']:.2f}): "
            f"{[(x['id'], x['template'], x['num_fp_boxes'], x['pred_labels'][:4]) for x in ft['neg_fp_examples']]}"
        )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote summary report -> {out_path}")


# ==============================================================================
# MAIN
# ==============================================================================
def main() -> int:
    env_info = setup_environment()

    ann_path = SCREENLEAK_DIR / "image" / "corpus" / "sample" / "annotations_sample.jsonl"
    rows = [json.loads(l) for l in ann_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    span_counts = Counter(s["label"] for r in rows for s in r.get("spans", []))
    dataset_info = {
        "path": str(ann_path),
        "n_images": len(rows),
        "n_gold_images": sum(1 for r in rows if r.get("spans")),
        "n_negative_images": sum(1 for r in rows if not r.get("spans")),
        "total_spans": sum(span_counts.values()),
        "in_taxonomy_spans": sum(v for k, v in span_counts.items() if k in IN_TAXONOMY_CATEGORIES),
        "out_of_taxonomy_spans": sum(v for k, v in span_counts.items() if k not in IN_TAXONOMY_CATEGORIES),
        "spans_by_label": dict(span_counts.most_common()),
        "templates": dict(Counter(r["template"] for r in rows).most_common()),
    }
    log(f"Loaded ScreenLeak Sample-30: {dataset_info}")

    all_arms: dict[str, dict[str, Any]] = {}

    # --- PHASE A: PURE BASE MODEL (zero adapter contamination!) ---
    log("=== STAGE 2: PURE BASE Qwen3-VL-4B ZERO-SHOT EVALUATION ===")
    base_model, processor, backend = load_base_model(env_info["unsloth_ok"])
    all_arms["base_native"] = run_eval_arm(
        base_model,
        processor,
        rows,
        arm_name="base_native",
        prompt_mode="native",
        max_edge=DEFAULT_MAX_EDGE,
        preds_path=OUT_DIR / "preds_base_native.jsonl",
    )
    all_arms["base_screenleak_prompt"] = run_eval_arm(
        base_model,
        processor,
        rows,
        arm_name="base_screenleak_prompt",
        prompt_mode="screenleak",
        max_edge=DEFAULT_MAX_EDGE,
        preds_path=OUT_DIR / "preds_base_screenleak_prompt.jsonl",
    )

    # --- PHASE B: ATTACH LORA ADAPTERS + LOGIT SANITY CHECK ---
    log("=== STAGE 3: ATTACH LORA ADAPTERS & EVALUATE SCREENGUARD-VLM ARMS ===")
    sample_img, _, _ = load_resized_image(SCREENLEAK_DIR / "image" / rows[0]["image_path"], max_edge=DEFAULT_MAX_EDGE)
    model, sanity_info = attach_lora_adapters(base_model, processor, backend, sample_img)
    env_info["adapter_sanity"] = sanity_info
    env_info["backend"] = backend

    # Arm 2: TIES Champion (native 1024px, native 1536px Retina check, and ScreenLeak 12-label prompt)
    model.set_adapter("ties_champion")
    all_arms["ties_champion_native"] = run_eval_arm(
        model,
        processor,
        rows,
        arm_name="ties_champion_native",
        prompt_mode="native",
        max_edge=DEFAULT_MAX_EDGE,
        preds_path=OUT_DIR / "preds_ties_champion_native.jsonl",
    )
    all_arms["ties_champion_native_1536"] = run_eval_arm(
        model,
        processor,
        rows,
        arm_name="ties_champion_native_1536",
        prompt_mode="native",
        max_edge=HIGHRES_MAX_EDGE,
        preds_path=OUT_DIR / "preds_ties_champion_native_1536.jsonl",
    )
    all_arms["ties_champion_screenleak_prompt"] = run_eval_arm(
        model,
        processor,
        rows,
        arm_name="ties_champion_screenleak_prompt",
        prompt_mode="screenleak",
        max_edge=DEFAULT_MAX_EDGE,
        preds_path=OUT_DIR / "preds_ties_champion_screenleak_prompt.jsonl",
    )

    # Arm 3: Run 1 High-Recall (native 1024px)
    model.set_adapter("run1_rl")
    all_arms["run1_rl_native"] = run_eval_arm(
        model,
        processor,
        rows,
        arm_name="run1_rl_native",
        prompt_mode="native",
        max_edge=DEFAULT_MAX_EDGE,
        preds_path=OUT_DIR / "preds_run1_rl_native.jsonl",
    )

    # Save master JSON and Markdown report
    master = {
        "env": env_info,
        "dataset": dataset_info,
        "published_leaderboard_sample30": PUBLISHED_SAMPLE30_LEADERBOARD,
        "arms": all_arms,
    }
    metrics_path = OUT_DIR / "screenleak_metrics.json"
    metrics_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    log(f"Wrote metrics JSON -> {metrics_path}")

    summary_path = OUT_DIR / "summary.md"
    write_summary_markdown(master, summary_path)

    print("\n" + summary_path.read_text(encoding="utf-8"), flush=True)
    log("=== ALL SCREENLEAK ZERO-SHOT EVALUATIONS COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
