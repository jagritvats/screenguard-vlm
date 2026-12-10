"""Gate 1A + Gate 1B: Merge ScreenGuard-VLM-4B-v3 LoRA into BF16, export GGUF + fine-tuned mmproj,
and run real production serving latency + screenpipe/screenleak Sample-30 parity benchmarks on Colab L4.

Stages (controlled via env var SG_STAGE, default 'all'):
  - merge       : Losslessly merge v3_rl_lora (finetune_vision_layers=True) into BF16 Qwen/Qwen3-VL-4B-Instruct.
  - gguf        : Build llama.cpp (CUDA) and export Q4_K_M, Q8_0, and fine-tuned mmproj-F16.gguf.
  - bench_llama : Benchmark llama-server (Q4_K_M @ 1536px & 1024px, Q8_0 @ 1536px) on ScreenLeak Sample-30.
  - bench_vllm  : Benchmark vLLM BF16 (@ 1536px & 1024px) on ScreenLeak Sample-30.
  - pack        : Generate SHA256SUMS.txt and split >1.4 GB GGUFs into 1400M chunks for safe Colab download.
  - report      : Write benchmark_results.json and summary.md.
  - all         : merge -> gguf -> bench_llama -> bench_vllm -> pack -> report.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import io
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

# Paths on Colab
LORA_ZIP = Path("/content/v3_rl_lora.zip")
LORA_DIR = Path("/content/v3_rl_lora")
MERGED_DIR = Path("/content/ScreenGuard-VLM-4B-v3")
LLAMA_CPP_DIR = Path("/content/llama.cpp")
GGUF_DIR = Path("/content/gguf")
GGUF_DL_DIR = Path("/content/gguf_download")
SCREENLEAK_DIR = Path("/content/screenleak")
OUT_DIR = Path("/content/v3_export_bench")

BASE_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
Q4_GGUF = GGUF_DIR / "ScreenGuard-VLM-4B-v3-Q4_K_M.gguf"
Q8_GGUF = GGUF_DIR / "ScreenGuard-VLM-4B-v3-Q8_0.gguf"
F16_GGUF = GGUF_DIR / "ScreenGuard-VLM-4B-v3-F16.gguf"
MMPROJ_GGUF = GGUF_DIR / "ScreenGuard-VLM-4B-v3-mmproj-F16.gguf"

POLICY_PROFILE = "desktop_privacy"
MAX_NEW_TOKENS = int(os.environ.get("SG_MAX_NEW_TOKENS", "1280"))
WARMUP_FRAMES = int(os.environ.get("SG_WARMUP_FRAMES", "3"))
FORCE = os.environ.get("SG_FORCE", "0") == "1"

# Exact v3 training/eval prompt (verbatim from colab_train_v3.py)
SYSTEM_PROMPT = (
    "You are ScreenGuard-VLM, a policy-conditioned visual secret and PII firewall. "
    "Detect ONLY real secrets/PII matching the active policy_profile and its allowed labels, "
    "and IGNORE hard negatives such as git commit SHAs, UUIDs, public URLs, version hashes, "
    "mock/tutorial keys, placeholder documentation tokens, public brand names, and generic UI chrome. "
    "If no real secrets/PII matching the active policy_profile appear on screen, return an empty boxes list. "
    "Return ONLY a single raw JSON object (no markdown fences, no commentary) with schema: "
    '{"policy_profile": "<profile>", "boxes": [{"bbox_2d": [x1, y1, x2, y2], '
    '"label": "<ALLOWED_LABEL>", "placeholder": "[[<ALLOWED_LABEL>#<N>]]", "confidence": 1.0}]} '
    "where bbox_2d coordinates are tightly cropped around each secret value and normalized to [0, 1000], "
    "and placeholder counters N start at 1 per label."
)

DESKTOP_PRIVACY_LABELS = [
    "ADDRESS",
    "API_KEY",
    "CHAT_SECRET",
    "CREDIT_CARD",
    "EMAIL",
    "INVOICE_ID",
    "PASSWORD",
    "PHONE",
    "PII_NAME",
    "PRIVATE_CHANNEL",
    "PRIVATE_KEY",
    "PRIVATE_ORG",
    "PRIVATE_REPO",
    "PRIVATE_URL",
    "QR_SECRET",
    "SECRET_TOKEN",
    "SSN",
]

USER_PROMPT_TEXT = (
    f"Active policy_profile: {POLICY_PROFILE}. "
    f"Allowed labels: {', '.join(DESKTOP_PRIVACY_LABELS)}. "
    "Return strict JSON redaction boxes."
)

SCREENGUARD_TO_SCREENLEAK_LABEL: dict[str, str] = {
    "PII_NAME": "private_person",
    "EMAIL": "private_email",
    "PHONE": "private_phone",
    "ADDRESS": "private_address",
    "PRIVATE_ORG": "private_company",
    "PRIVATE_URL": "private_url",
    "PRIVATE_REPO": "private_repo",
    "PRIVATE_CHANNEL": "private_channel",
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

# Reference PyTorch Unsloth 4-bit eval baseline from v3_generalist/v3_rl_screenleak_metrics.json
PYTORCH_V3_REF = {
    "arm": "pytorch_unsloth_4bit_1536_ref",
    "engine": "PyTorch/Unsloth (4-bit LoRA)",
    "quant": "BnB NF4 + LoRA",
    "max_edge": 1536,
    "region_zero_leak": 0.48,
    "region_zero_leak_count": "12/25",
    "strict_zero_leak": 0.32,
    "strict_zero_leak_count": "8/25",
    "region_span_recall": 0.8045,
    "region_span_caught": "107/133",
    "oversmash_neg_rate": 0.0,
    "oversmash_neg_count": "0/5",
    "avg_neg_fp_boxes": 0.0,
    "format_valid_rate": 1.0,
    "latency_ms": {"p50": 14926.7, "p95": None, "mean": 12258.2},
    "peak_vram_mb": None,
}


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, env=env)


def get_gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def get_proc_rss_mb(pid: int) -> float:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        for line in status.splitlines():
            if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(float(parts[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# OFFICIAL SCREENLEAK SAMPLE-30 SCORER (EXACT MIRROR OF colab_train_v3.py)
# ==============================================================================
def _xywh_to_xyxy(b: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    x, y, w, h = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return (x, y, x + max(0.0, w), y + max(0.0, h))


def _bbox_iou_xywh(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = _xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = _xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0.0 else 0.0


def _exact_rect_union_area(rects_xyxy: list[tuple[float, float, float, float]]) -> float:
    valid = [(x1, y1, x2, y2) for (x1, y1, x2, y2) in rects_xyxy if x2 > x1 and y2 > y1]
    if not valid:
        return 0.0
    xs = sorted({x for r in valid for x in (r[0], r[2])})
    area = 0.0
    for i in range(len(xs) - 1):
        xl, xr = xs[i], xs[i + 1]
        dx = xr - xl
        if dx <= 0.0:
            continue
        ys = sorted((y1, y2) for x1, y1, x2, y2 in valid if x1 <= xl and x2 >= xr)
        if not ys:
            continue
        cs, ce = ys[0]
        cov = 0.0
        for s, e in ys[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                cov += ce - cs
                cs, ce = s, e
        cov += ce - cs
        area += dx * cov
    return area


def _union_area_coverage(gold_xywh: list[float], pred_xywhs: list[list[float]]) -> float:
    gx1, gy1, gx2, gy2 = _xywh_to_xyxy(gold_xywh)
    g_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    if g_area <= 0.0 or not pred_xywhs:
        return 0.0
    clipped = []
    for pb in pred_xywhs:
        px1, py1, px2, py2 = _xywh_to_xyxy(pb)
        ix1, iy1 = max(gx1, px1), max(gy1, py1)
        ix2, iy2 = min(gx2, px2), min(gy2, py2)
        if ix2 > ix1 and iy2 > iy1:
            clipped.append((ix1, iy1, ix2, iy2))
    return _exact_rect_union_area(clipped) / g_area if clipped else 0.0


def _compute_area_oversmash_pct(pred_xywhs: list[list[float]], gold_xywhs: list[list[float]], width: int, height: int) -> float:
    screen_area = float(max(1, width * height))
    if not pred_xywhs:
        return 0.0
    pred_rects = [_xywh_to_xyxy(b) for b in pred_xywhs]
    gold_rects = [_xywh_to_xyxy(b) for b in gold_xywhs]
    if not gold_rects:
        return (_exact_rect_union_area(pred_rects) / screen_area) * 100.0
    comb = _exact_rect_union_area(pred_rects + gold_rects)
    gold_u = _exact_rect_union_area(gold_rects)
    return (max(0.0, comb - gold_u) / screen_area) * 100.0


def _match_spans_greedy(gold_spans: list[dict[str, Any]], pred_spans: list[dict[str, Any]], iou_threshold: float, require_label: bool):
    matched, used, matched_g = [], set(), set()
    for gi, g in enumerate(gold_spans):
        best_i, best_iou = -1, 0.0
        for pi, p in enumerate(pred_spans):
            if pi in used:
                continue
            if require_label and p["label"] != g["label"]:
                continue
            j = _bbox_iou_xywh(g["bbox"], p["bbox"])
            if j > best_iou:
                best_i, best_iou = pi, j
        if best_i >= 0 and best_iou >= iou_threshold:
            used.add(best_i)
            matched_g.add(gi)
            matched.append((g, pred_spans[best_i], best_iou))
    unm_g = [g for gi, g in enumerate(gold_spans) if gi not in matched_g]
    unm_p = [p for pi, p in enumerate(pred_spans) if pi not in used]
    return matched, unm_g, unm_p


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
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _parse_native_to_screenleak_spans(text: str, orig_w: int, orig_h: int) -> tuple[list[dict[str, Any]], bool]:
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
        if max(x0, y0, x1, y1) <= 1.05:
            px0, px1, py0, py1 = x0 * orig_w, x1 * orig_w, y0 * orig_h, y1 * orig_h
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
            continue
        raw_lbl = str(item.get("label", "")).strip()
        mapped_lbl = SCREENGUARD_TO_SCREENLEAK_LABEL.get(raw_lbl, raw_lbl.lower())
        spans.append({"bbox": [int(x), int(y), int(w), int(h)], "label": mapped_lbl, "raw_label": raw_lbl})
    return spans, True


def score_screenleak(
    rows: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
    arm_name: str,
    engine: str,
    quant: str,
    max_edge: int,
    peak_vram_mb: float,
    peak_rss_mb: float,
    eval_wall_s: float,
) -> dict[str, Any]:
    n_gold = n_neg = 0
    reg_zl = pure_reg30_zl = strict_zl = 0
    span_caught = span_total = 0
    reg30_tp = reg30_fp = reg30_fn = 0
    reg50_tp = reg50_fp = reg50_fn = 0
    st_tp = st_fp = st_fn = 0
    neg_os = neg_fp_boxes = 0
    area_os_all: list[float] = []
    area_os_neg: list[float] = []
    cat_tot: Counter[str] = Counter()
    cat_reg: Counter[str] = Counter()
    cat_strict: Counter[str] = Counter()
    fmt_ok_n = 0
    lats: list[float] = []
    prompt_toks: list[int] = []
    comp_toks: list[int] = []
    neg_fp_examples: list[dict[str, Any]] = []

    for row in rows:
        sid = str(row["id"])
        w_px, h_px = int(row["width_px"]), int(row["height_px"])
        gold_spans = row.get("spans", [])
        pred_rec = preds_by_id[sid]
        pred_spans = pred_rec["spans"]
        if pred_rec.get("format_valid"):
            fmt_ok_n += 1
        lats.append(float(pred_rec.get("latency_ms", 0.0)))
        if pred_rec.get("prompt_tokens"):
            prompt_toks.append(int(pred_rec["prompt_tokens"]))
        if pred_rec.get("completion_tokens"):
            comp_toks.append(int(pred_rec["completion_tokens"]))

        p_boxes = [p["bbox"] for p in pred_spans]
        g_boxes = [g["bbox"] for g in gold_spans]
        os_pct = _compute_area_oversmash_pct(p_boxes, g_boxes, w_px, h_px)
        area_os_all.append(os_pct)

        if gold_spans:
            n_gold += 1
            span_total += len(gold_spans)
            all_caught = True
            for g in gold_spans:
                lbl = g["label"]
                cat_tot[lbl] += 1
                best_iou = max((_bbox_iou_xywh(g["bbox"], pb) for pb in p_boxes), default=0.0)
                ucov = _union_area_coverage(g["bbox"], p_boxes)
                if best_iou >= 0.30 or ucov >= 0.50:
                    span_caught += 1
                    cat_reg[lbl] += 1
                else:
                    all_caught = False
            if all_caught:
                reg_zl += 1

            m30, ug30, up30 = _match_spans_greedy(gold_spans, pred_spans, 0.30, False)
            reg30_tp += len(m30)
            reg30_fn += len(ug30)
            reg30_fp += len(up30)
            if not ug30:
                pure_reg30_zl += 1

            m50, ug50, up50 = _match_spans_greedy(gold_spans, pred_spans, 0.50, False)
            reg50_tp += len(m50)
            reg50_fn += len(ug50)
            reg50_fp += len(up50)

            mst, ugst, upst = _match_spans_greedy(gold_spans, pred_spans, 0.30, True)
            st_tp += len(mst)
            st_fn += len(ugst)
            st_fp += len(upst)
            for g, _, _ in mst:
                cat_strict[g["label"]] += 1
            if not ugst:
                strict_zl += 1
        else:
            n_neg += 1
            area_os_neg.append(os_pct)
            reg30_fp += len(pred_spans)
            reg50_fp += len(pred_spans)
            st_fp += len(pred_spans)
            if pred_spans:
                neg_os += 1
                neg_fp_boxes += len(pred_spans)
                neg_fp_examples.append(
                    {"id": sid, "template": row.get("template"), "n_fp": len(pred_spans), "labels": [p.get("raw_label", p["label"]) for p in pred_spans]}
                )

    def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        f2 = (5 * p * r / (4 * p + r)) if (4 * p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "f2": round(f2, 4)}

    lats_s = sorted(lats)
    p50_ms = lats_s[len(lats_s) // 2] if lats_s else 0.0
    p95_idx = min(len(lats_s) - 1, int(round(0.95 * (len(lats_s) - 1)))) if lats_s else 0
    p95_ms = lats_s[p95_idx] if lats_s else 0.0
    mean_ms = statistics.mean(lats_s) if lats_s else 0.0

    per_cat = {
        lbl: {
            "count": cat_tot[lbl],
            "region_recall": round(cat_reg[lbl] / cat_tot[lbl], 4),
            "strict_recall": round(cat_strict[lbl] / cat_tot[lbl], 4),
            "region_hits": cat_reg[lbl],
            "strict_hits": cat_strict[lbl],
        }
        for lbl in sorted(cat_tot.keys(), key=lambda c: (-cat_tot[c], c))
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": arm_name,
        "engine": engine,
        "quant": quant,
        "policy_profile": POLICY_PROFILE,
        "max_edge": max_edge,
        "n_images": len(rows),
        "n_gold_images": n_gold,
        "n_negative_images": n_neg,
        "total_gold_spans": span_total,
        "total_pred_boxes": reg30_tp + reg30_fp,
        "region_zero_leak": round(reg_zl / max(1, n_gold), 4),
        "region_zero_leak_count": f"{reg_zl}/{n_gold}",
        "pure_iou30_region_zero_leak": round(pure_reg30_zl / max(1, n_gold), 4),
        "strict_zero_leak": round(strict_zl / max(1, n_gold), 4),
        "strict_zero_leak_count": f"{strict_zl}/{n_gold}",
        "region_span_recall": round(span_caught / max(1, span_total), 4),
        "region_span_caught": f"{span_caught}/{span_total}",
        "oversmash_neg_rate": round(neg_os / max(1, n_neg), 4),
        "oversmash_neg_count": f"{neg_os}/{n_neg}",
        "avg_neg_fp_boxes": round(neg_fp_boxes / max(1, n_neg), 3),
        "area_oversmash_pct_all": round(statistics.mean(area_os_all), 4) if area_os_all else 0.0,
        "area_oversmash_pct_neg": round(statistics.mean(area_os_neg), 4) if area_os_neg else 0.0,
        "region_iou30": {"tp": reg30_tp, "fp": reg30_fp, "fn": reg30_fn, **_prf(reg30_tp, reg30_fp, reg30_fn)},
        "region_iou50": {"tp": reg50_tp, "fp": reg50_fp, "fn": reg50_fn, **_prf(reg50_tp, reg50_fp, reg50_fn)},
        "strict_iou30": {"tp": st_tp, "fp": st_fp, "fn": st_fn, **_prf(st_tp, st_fp, st_fn)},
        "format_valid_rate": round(fmt_ok_n / max(1, len(rows)), 4),
        "latency_ms": {
            "p50": round(p50_ms, 1),
            "p95": round(p95_ms, 1),
            "mean": round(mean_ms, 1),
            "min": round(lats_s[0], 1) if lats_s else 0.0,
            "max": round(lats_s[-1], 1) if lats_s else 0.0,
        },
        "tokens": {
            "mean_prompt_tokens": round(statistics.mean(prompt_toks), 1) if prompt_toks else None,
            "mean_completion_tokens": round(statistics.mean(comp_toks), 1) if comp_toks else None,
        },
        "peak_vram_mb": round(peak_vram_mb, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "per_category": per_cat,
        "neg_fp_examples": neg_fp_examples,
        "eval_wall_seconds": round(eval_wall_s, 2),
    }


def load_resized_png_b64(path: Path, max_edge: int) -> tuple[str, int, int, int, int]:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    longest = max(orig_w, orig_h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        new_w = max(32, int(round(orig_w * scale)))
        new_h = max(32, int(round(orig_h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        new_w, new_h = orig_w, orig_h
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, orig_w, orig_h, new_w, new_h


def ensure_screenleak() -> list[dict[str, Any]]:
    ann_path = SCREENLEAK_DIR / "image" / "corpus" / "sample" / "annotations_sample.jsonl"
    if not ann_path.exists():
        log("Cloning https://github.com/screenpipe/screenleak (strictly eval-only)...")
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/screenpipe/screenleak", str(SCREENLEAK_DIR)])
    rows = [json.loads(l) for l in ann_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 30, f"Expected 30 Sample-30 rows, got {len(rows)}"
    return rows


# ==============================================================================
# STAGE 1: LOSSLESS BF16 MERGE (VERIFYING BOTH VISION + LANGUAGE DELTAS!)
# ==============================================================================
def stage_merge() -> dict[str, Any]:
    log("=== STAGE 1: LOSSLESS BF16 LORA MERGE (VISION + LANGUAGE) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "merge_report.json"

    if report_path.exists() and (MERGED_DIR / "config.json").exists() and not FORCE:
        log(f"Merged BF16 model already verified at {MERGED_DIR}; skipping merge.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    assert LORA_ZIP.exists(), f"Missing {LORA_ZIP}"
    if LORA_DIR.exists():
        shutil.rmtree(LORA_DIR)
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(LORA_ZIP, "r") as zf:
        zf.extractall(LORA_DIR)
    if not (LORA_DIR / "adapter_config.json").exists():
        subdirs = [p for p in LORA_DIR.iterdir() if p.is_dir() and (p / "adapter_config.json").exists()]
        if subdirs:
            for item in subdirs[0].iterdir():
                shutil.move(str(item), str(LORA_DIR / item.name))
            subdirs[0].rmdir()
    assert (LORA_DIR / "adapter_config.json").exists()
    assert (LORA_DIR / "adapter_model.safetensors").exists()

    # Ensure required HF libs
    def _has(m: str) -> bool:
        try:
            __import__(m)
            return True
        except Exception:
            return False

    pkgs = []
    for mod, pip_name in [
        ("peft", "peft"),
        ("accelerate", "accelerate"),
        ("safetensors", "safetensors"),
        ("hf_transfer", "hf_transfer"),
        ("qwen_vl_utils", "qwen-vl-utils"),
        ("sentencepiece", "sentencepiece"),
        ("protobuf", "protobuf"),
    ]:
        if not _has(mod):
            pkgs.append(pip_name)
    if pkgs:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *pkgs])

    import torch
    import transformers
    import peft
    from safetensors import safe_open
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    log(f"torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__}")
    log(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Inspect adapter safetensors keys first
    with safe_open(str(LORA_DIR / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        adapter_keys = list(f.keys())
    vis_adapter_keys = [k for k in adapter_keys if "visual" in k or "vision" in k]
    lang_adapter_keys = [k for k in adapter_keys if k not in vis_adapter_keys]
    log(f"Adapter safetensors: total_keys={len(adapter_keys)}, vision_keys={len(vis_adapter_keys)}, lang_keys={len(lang_adapter_keys)}")
    log(f"Sample vision keys: {vis_adapter_keys[:4]}")
    log(f"Sample lang keys:   {lang_adapter_keys[:4]}")
    assert len(vis_adapter_keys) > 0, "Expected fine-tuned vision keys in v3_rl_lora!"
    assert len(lang_adapter_keys) > 0, "Expected fine-tuned language keys in v3_rl_lora!"

    t0 = time.perf_counter()
    # Keep BF16 weights on GPU (15.6GB+ VRAM) with low_cpu_mem_usage so 12GB CPU RAM never OOMs!
    merge_device = {"": 0} if torch.cuda.is_available() else "cpu"
    log(f"Loading base BF16 model: {BASE_MODEL_ID} (device_map={merge_device}, low_cpu_mem_usage=True) ...")
    base = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=merge_device,
        low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

    # Snapshot a few base vision and language weights BEFORE merging
    probe_names: list[str] = []
    for name, _ in base.named_parameters():
        if ("visual.blocks.0.attn.qkv.weight" in name or "visual.blocks.0.mlp.linear_fc1.weight" in name
                or "visual.merger.linear_fc1.weight" in name or "layers.0.self_attn.q_proj.weight" in name
                or "layers.0.mlp.gate_proj.weight" in name):
            probe_names.append(name)
    base_probes = {n: dict(base.named_parameters())[n].detach().float().cpu().clone() for n in probe_names}
    log(f"Captured {len(base_probes)} pre-merge probe tensors: {probe_names}")

    log(f"Attaching PEFT LoRA from {LORA_DIR} ...")
    peft_model = PeftModel.from_pretrained(base, str(LORA_DIR), is_trainable=False)

    # Verify LoRA parameter match counts
    lora_param_names = [n for n, _ in peft_model.named_parameters() if "lora_A" in n or "lora_B" in n]
    vis_lora_params = [n for n in lora_param_names if "visual" in n or "vision" in n]
    lang_lora_params = [n for n in lora_param_names if n not in vis_lora_params]
    log(f"Attached PEFT LoRA params: total={len(lora_param_names)}, vision={len(vis_lora_params)}, lang={len(lang_lora_params)}")
    if len(lora_param_names) != len(adapter_keys):
        log(f"WARNING: attached lora_params ({len(lora_param_names)}) != adapter_keys ({len(adapter_keys)})!")
    assert len(vis_lora_params) >= len(vis_adapter_keys) * 0.9, (
        f"Vision LoRA keys did NOT attach! attached={len(vis_lora_params)} vs file={len(vis_adapter_keys)}"
    )

    log("Merging LoRA into BF16 base weights (merge_and_unload)...")
    merged = peft_model.merge_and_unload()
    merged.eval()

    # Verify BOTH vision and language tensors actually changed after merge
    merged_param_map = dict(merged.named_parameters())
    probe_diffs: dict[str, float] = {}
    for n, old_t in base_probes.items():
        new_t = merged_param_map[n].detach().float().cpu()
        diff_l2 = float(torch.norm(new_t - old_t).item())
        probe_diffs[n] = round(diff_l2, 6)
        log(f"  Post-merge L2 diff [{n}]: {diff_l2:.6f}")

    vis_diffs = [v for k, v in probe_diffs.items() if "visual" in k]
    lang_diffs = [v for k, v in probe_diffs.items() if "layers." in k]
    assert any(d > 1e-4 for d in vis_diffs), f"Vision weights did not change after merge! diffs={probe_diffs}"
    assert any(d > 1e-4 for d in lang_diffs), f"Language weights did not change after merge! diffs={probe_diffs}"

    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Saving merged BF16 model + processor -> {MERGED_DIR} ...")
    merged.save_pretrained(str(MERGED_DIR), safe_serialization=True, max_shard_size="2GB")
    processor.save_pretrained(str(MERGED_DIR))

    # Free GPU memory completely before reload verification
    del merged, peft_model, base, base_probes, merged_param_map
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Quick clean reload verification from MERGED_DIR (on GPU to avoid 12GB CPU RAM OOM)
    log(f"Verifying clean reload of merged BF16 model from {MERGED_DIR} (device_map={merge_device}) ...")
    reloaded = AutoModelForImageTextToText.from_pretrained(
        str(MERGED_DIR), torch_dtype=torch.bfloat16, device_map=merge_device, low_cpu_mem_usage=True
    )
    reloaded_proc = AutoProcessor.from_pretrained(str(MERGED_DIR))
    n_params = sum(p.numel() for p in reloaded.parameters())
    assert reloaded.dtype == torch.bfloat16
    del reloaded, reloaded_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    saved_files = sorted(f.name for f in MERGED_DIR.iterdir())
    total_gb = sum(f.stat().st_size for f in MERGED_DIR.iterdir() if f.is_file()) / (1024**3)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_id": BASE_MODEL_ID,
        "merged_dir": str(MERGED_DIR),
        "total_params": n_params,
        "total_size_gb": round(total_gb, 3),
        "adapter_total_keys": len(adapter_keys),
        "adapter_vision_keys": len(vis_adapter_keys),
        "adapter_lang_keys": len(lang_adapter_keys),
        "attached_lora_params": len(lora_param_names),
        "attached_vision_lora_params": len(vis_lora_params),
        "attached_lang_lora_params": len(lang_lora_params),
        "probe_l2_diffs": probe_diffs,
        "saved_files": saved_files,
        "merge_seconds": round(time.perf_counter() - t0, 2),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"Merge verified in {report['merge_seconds']}s! Size={total_gb:.2f} GB, params={n_params:,}")
    return report


# ==============================================================================
# STAGE 2: BUILD LLAMA.CPP + EXPORT Q4_K_M, Q8_0, AND FINE-TUNED MMPROJ-F16
# ==============================================================================
def stage_gguf() -> dict[str, Any]:
    log("=== STAGE 2: BUILD LLAMA.CPP (CUDA) + EXPORT GGUF (Q4_K_M, Q8_0, MMPROJ-F16) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "gguf_report.json"

    quantize_bin = LLAMA_CPP_DIR / "build" / "bin" / "llama-quantize"
    server_bin = LLAMA_CPP_DIR / "build" / "bin" / "llama-server"

    if (
        report_path.exists()
        and Q4_GGUF.exists()
        and Q8_GGUF.exists()
        and MMPROJ_GGUF.exists()
        and server_bin.exists()
        and not FORCE
    ):
        log("GGUF artifacts + llama-server already built; skipping Stage 2.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    if not (LLAMA_CPP_DIR / "convert_hf_to_gguf.py").exists():
        if LLAMA_CPP_DIR.exists():
            shutil.rmtree(LLAMA_CPP_DIR)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(LLAMA_CPP_DIR)])

    llama_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(LLAMA_CPP_DIR), text=True).strip()
    log(f"llama.cpp commit: {llama_rev}")

    # Install python requirements for convert_hf_to_gguf.py (gguf package from repo + sentencepiece)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", str(LLAMA_CPP_DIR / "gguf-py")])

    # Detect GPU compute capability to speed up CUDA compilation (L4 = 89, T4 = 75, A100 = 80)
    cuda_arch = "89"
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            cuda_arch = f"{major}{minor}"
    except Exception:
        pass
    log(f"Building llama-quantize & llama-server with GGML_CUDA=ON, CUDA_ARCH={cuda_arch} ...")

    if not (quantize_bin.exists() and server_bin.exists()) or FORCE:
        build_dir = LLAMA_CPP_DIR / "build"
        run_cmd([
            "cmake",
            "-B", str(build_dir),
            "-S", str(LLAMA_CPP_DIR),
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DGGML_NATIVE=OFF",
        ])
        # Cap parallel CUDA nvcc jobs to avoid OOM on 12 GB RAM VMs
        ncpu = str(min(os.cpu_count() or 2, 2))
        run_cmd([
            "cmake",
            "--build", str(build_dir),
            "--target", "llama-quantize", "llama-server",
            "-j", ncpu,
        ])

    assert quantize_bin.exists(), f"Missing {quantize_bin}"
    assert server_bin.exists(), f"Missing {server_bin}"
    build_s = time.perf_counter() - t0
    log(f"llama.cpp built in {build_s:.1f}s")

    # 1. Convert language backbone -> F16 -> Q4_K_M & Q8_0
    if not (Q4_GGUF.exists() and Q8_GGUF.exists()) or FORCE:
        run_cmd([
            sys.executable,
            str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"),
            str(MERGED_DIR),
            "--outfile", str(F16_GGUF),
            "--outtype", "f16",
        ])
        assert F16_GGUF.exists()
        run_cmd([str(quantize_bin), str(F16_GGUF), str(Q4_GGUF), "Q4_K_M"])
        run_cmd([str(quantize_bin), str(F16_GGUF), str(Q8_GGUF), "Q8_0"])
        # Remove huge intermediate F16 GGUF to free disk space
        if F16_GGUF.exists():
            F16_GGUF.unlink()
            log("Deleted intermediate F16 GGUF to save disk space.")

    # 2. Convert fine-tuned vision projector (--mmproj) -> F16
    if not MMPROJ_GGUF.exists() or FORCE:
        run_cmd([
            sys.executable,
            str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"),
            str(MERGED_DIR),
            "--outfile", str(MMPROJ_GGUF),
            "--outtype", "f16",
            "--mmproj",
        ])

    assert Q4_GGUF.exists() and Q4_GGUF.stat().st_size > 1_000_000_000
    assert Q8_GGUF.exists() and Q8_GGUF.stat().st_size > 2_000_000_000
    assert MMPROJ_GGUF.exists() and MMPROJ_GGUF.stat().st_size > 100_000_000

    # Inspect mmproj GGUF metadata (sanity check vision projector type & image size)
    mmproj_meta: dict[str, Any] = {}
    try:
        from gguf import GGUFReader
        reader = GGUFReader(str(MMPROJ_GGUF))
        for k, field in reader.fields.items():
            if any(tok in k for tok in ("projector", "vision", "clip", "image", "arch", "name", "patch")):
                try:
                    val = field.contents()
                    if isinstance(val, (str, int, float, bool)):
                        mmproj_meta[k] = val
                except Exception:
                    pass
    except Exception as exc:
        mmproj_meta["inspect_error"] = str(exc)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llama_cpp_rev": llama_rev,
        "cuda_arch": cuda_arch,
        "build_seconds": round(build_s, 1),
        "total_stage_seconds": round(time.perf_counter() - t0, 1),
        "files": {
            Q4_GGUF.name: {"bytes": Q4_GGUF.stat().st_size, "gb": round(Q4_GGUF.stat().st_size / (1024**3), 3)},
            Q8_GGUF.name: {"bytes": Q8_GGUF.stat().st_size, "gb": round(Q8_GGUF.stat().st_size / (1024**3), 3)},
            MMPROJ_GGUF.name: {"bytes": MMPROJ_GGUF.stat().st_size, "gb": round(MMPROJ_GGUF.stat().st_size / (1024**3), 3)},
        },
        "mmproj_meta": mmproj_meta,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"GGUF export complete: {json.dumps(report['files'])}")
    log(f"mmproj metadata: {mmproj_meta}")
    return report


# ==============================================================================
# OPENAI-COMPATIBLE HTTP CLIENT FOR SERVING BENCHMARKS
# ==============================================================================
def wait_for_server(url: str, proc: subprocess.Popen, timeout_s: int = 240, log_path: Path | None = None) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = ""
            if log_path and log_path.exists():
                tail = "\n--- server log tail ---\n" + log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    log(f"Server ready at {url} in {time.perf_counter() - t0:.1f}s")
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server did not become ready at {url} within {timeout_s}s")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
    time.sleep(2.0)


def query_openai_vision(
    base_url: str,
    model_name: str,
    b64_png: str,
    max_tokens: int = MAX_NEW_TOKENS,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                    {"type": "text", "text": USER_PROMPT_TEXT},
                ],
            },
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
    usage = body.get("usage") or {}
    return str(content or "").strip(), usage


def run_http_sample30_arm(
    rows: list[dict[str, Any]],
    base_url: str,
    model_name: str,
    arm_name: str,
    engine: str,
    quant: str,
    max_edge: int,
    server_proc: subprocess.Popen,
) -> dict[str, Any]:
    metrics_path = OUT_DIR / f"{arm_name}_metrics.json"
    preds_path = OUT_DIR / f"{arm_name}_preds.jsonl"

    if metrics_path.exists() and not FORCE:
        log(f"[{arm_name}] Cached metrics exist; skipping.")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    log(f"--- Running [{arm_name}] ({engine}, {quant}, {max_edge}px) | warmup={WARMUP_FRAMES} frames ---")
    for wi in range(min(WARMUP_FRAMES, len(rows))):
        w_img = SCREENLEAK_DIR / "image" / rows[wi]["image_path"]
        b64, _, _, nw, nh = load_resized_png_b64(w_img, max_edge)
        wt0 = time.perf_counter()
        _, w_usage = query_openai_vision(base_url, model_name, b64)
        log(
            f"  [warmup {wi+1}/{WARMUP_FRAMES}] {nw}x{nh} -> {(time.perf_counter()-wt0)*1000:.0f}ms "
            f"(prompt_toks={w_usage.get('prompt_tokens')}, comp_toks={w_usage.get('completion_tokens')})"
        )

    peak_vram = get_gpu_vram_mb()
    peak_rss = get_proc_rss_mb(server_proc.pid)
    preds_by_id: dict[str, dict[str, Any]] = {}
    t_wall0 = time.perf_counter()

    for idx, row in enumerate(rows, start=1):
        sid = str(row["id"])
        img_path = SCREENLEAK_DIR / "image" / row["image_path"]
        t0 = time.perf_counter()
        b64, orig_w, orig_h, nw, nh = load_resized_png_b64(img_path, max_edge)
        completion, usage = query_openai_vision(base_url, model_name, b64)
        spans, fmt_ok = _parse_native_to_screenleak_spans(completion, orig_w, orig_h)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        peak_vram = max(peak_vram, get_gpu_vram_mb())
        peak_rss = max(peak_rss, get_proc_rss_mb(server_proc.pid))

        preds_by_id[sid] = {
            "id": sid,
            "template": row.get("template"),
            "max_edge": max_edge,
            "resized_wh": [nw, nh],
            "latency_ms": round(lat_ms, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "format_valid": fmt_ok,
            "spans": spans,
            "completion": completion,
        }
        if idx % 5 == 0 or idx == len(rows):
            log(
                f"  [{arm_name}] {idx}/{len(rows)} | last={lat_ms:.0f}ms | boxes={len(spans)} | fmt={fmt_ok} | "
                f"toks={usage.get('prompt_tokens')}/{usage.get('completion_tokens')} | vram={peak_vram:.0f}MB"
            )

    eval_wall_s = time.perf_counter() - t_wall0
    with preds_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(preds_by_id[str(r["id"])], ensure_ascii=False) + "\n")

    summary = score_screenleak(
        rows=rows,
        preds_by_id=preds_by_id,
        arm_name=arm_name,
        engine=engine,
        quant=quant,
        max_edge=max_edge,
        peak_vram_mb=peak_vram,
        peak_rss_mb=peak_rss,
        eval_wall_s=eval_wall_s,
    )
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(
        f"=== [{arm_name}] DONE ===\n"
        f"  Region ZL={summary['region_zero_leak']:.1%} ({summary['region_zero_leak_count']}) | "
        f"Strict ZL={summary['strict_zero_leak']:.1%} ({summary['strict_zero_leak_count']}) | "
        f"Span Recall={summary['region_span_recall']:.1%} ({summary['region_span_caught']}) | "
        f"Clean-Neg OS={summary['oversmash_neg_rate']:.1%} ({summary['oversmash_neg_count']})\n"
        f"  Latency p50={summary['latency_ms']['p50']:.0f}ms | p95={summary['latency_ms']['p95']:.0f}ms | "
        f"mean={summary['latency_ms']['mean']:.0f}ms | Peak VRAM={peak_vram:.0f}MB | JSON={summary['format_valid_rate']:.0%}"
    )
    return summary


# ==============================================================================
# STAGE 3: BENCHMARK LLAMA-SERVER (Q4_K_M @ 1536 & 1024, Q8_0 @ 1536)
# ==============================================================================
def _detect_llama_server_flags(server_bin: Path) -> list[str]:
    help_txt = subprocess.check_output([str(server_bin), "--help"], text=True, stderr=subprocess.STDOUT)
    extra: list[str] = []
    if "--image-max-tokens" in help_txt:
        extra += ["--image-max-tokens", "4096"]
    if "--flash-attn" in help_txt:
        # Recent llama.cpp accepts `--flash-attn on` or `-fa on`; check help line
        if re.search(r"--flash-attn\s+\[?on\|off", help_txt):
            extra += ["--flash-attn", "on"]
        else:
            extra += ["--flash-attn"]
    return extra


def stage_bench_llama() -> dict[str, Any]:
    log("=== STAGE 3: LLAMA-SERVER SERVING + SAMPLE-30 PARITY BENCHMARK ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = ensure_screenleak()
    server_bin = LLAMA_CPP_DIR / "build" / "bin" / "llama-server"
    assert server_bin.exists(), f"Missing {server_bin}"
    assert Q4_GGUF.exists() and MMPROJ_GGUF.exists(), "Missing GGUF or mmproj!"

    extra_flags = _detect_llama_server_flags(server_bin)
    log(f"Detected extra llama-server flags: {extra_flags}")

    results: dict[str, Any] = {}

    # 1. Q4_K_M + fine-tuned mmproj-F16 (1536px and 1024px)
    need_q4_1536 = FORCE or not (OUT_DIR / "llama_q4km_1536_metrics.json").exists()
    need_q4_1024 = FORCE or not (OUT_DIR / "llama_q4km_1024_metrics.json").exists()
    if need_q4_1536 or need_q4_1024:
        q4_log = OUT_DIR / "llama_server_q4km.log"
        log_fh = q4_log.open("w", encoding="utf-8")
        cmd = [
            str(server_bin),
            "-m", str(Q4_GGUF),
            "--mmproj", str(MMPROJ_GGUF),
            "-c", "8192",
            "-ngl", "99",
            "--jinja",
            "--host", "127.0.0.1",
            "--port", "18080",
            "-np", "1",
            *extra_flags,
        ]
        log(f"Starting llama-server (Q4_K_M): {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            wait_for_server("http://127.0.0.1:18080/health", proc, timeout_s=180, log_path=q4_log)
            results["llama_q4km_1536"] = run_http_sample30_arm(
                rows, "http://127.0.0.1:18080", "ScreenGuard-VLM-4B-v3-Q4_K_M",
                "llama_q4km_1536", "llama-server", "Q4_K_M + mmproj-F16", 1536, proc,
            )
            results["llama_q4km_1024"] = run_http_sample30_arm(
                rows, "http://127.0.0.1:18080", "ScreenGuard-VLM-4B-v3-Q4_K_M",
                "llama_q4km_1024", "llama-server", "Q4_K_M + mmproj-F16", 1024, proc,
            )
        finally:
            stop_server(proc)
            log_fh.close()
    else:
        results["llama_q4km_1536"] = json.loads((OUT_DIR / "llama_q4km_1536_metrics.json").read_text(encoding="utf-8"))
        results["llama_q4km_1024"] = json.loads((OUT_DIR / "llama_q4km_1024_metrics.json").read_text(encoding="utf-8"))

    # 2. Q8_0 + fine-tuned mmproj-F16 (1536px parity check)
    if Q8_GGUF.exists():
        need_q8_1536 = FORCE or not (OUT_DIR / "llama_q8_0_1536_metrics.json").exists()
        if need_q8_1536:
            q8_log = OUT_DIR / "llama_server_q8_0.log"
            log_fh = q8_log.open("w", encoding="utf-8")
            cmd = [
                str(server_bin),
                "-m", str(Q8_GGUF),
                "--mmproj", str(MMPROJ_GGUF),
                "-c", "8192",
                "-ngl", "99",
                "--jinja",
                "--host", "127.0.0.1",
                "--port", "18080",
                "-np", "1",
                *extra_flags,
            ]
            log(f"Starting llama-server (Q8_0): {' '.join(cmd)}")
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            try:
                wait_for_server("http://127.0.0.1:18080/health", proc, timeout_s=180, log_path=q8_log)
                results["llama_q8_0_1536"] = run_http_sample30_arm(
                    rows, "http://127.0.0.1:18080", "ScreenGuard-VLM-4B-v3-Q8_0",
                    "llama_q8_0_1536", "llama-server", "Q8_0 + mmproj-F16", 1536, proc,
                )
            finally:
                stop_server(proc)
                log_fh.close()
        else:
            results["llama_q8_0_1536"] = json.loads((OUT_DIR / "llama_q8_0_1536_metrics.json").read_text(encoding="utf-8"))

    return results


# ==============================================================================
# STAGE 4: BENCHMARK VLLM BF16 (1536px & 1024px)
# ==============================================================================
def stage_bench_vllm() -> dict[str, Any]:
    log("=== STAGE 4: VLLM BF16 SERVING + SAMPLE-30 PARITY BENCHMARK ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = ensure_screenleak()

    need_1536 = FORCE or not (OUT_DIR / "vllm_bf16_1536_metrics.json").exists()
    need_1024 = FORCE or not (OUT_DIR / "vllm_bf16_1024_metrics.json").exists()
    if not (need_1536 or need_1024):
        log("vLLM BF16 metrics already cached; skipping Stage 4.")
        return {
            "vllm_bf16_1536": json.loads((OUT_DIR / "vllm_bf16_1536_metrics.json").read_text(encoding="utf-8")),
            "vllm_bf16_1024": json.loads((OUT_DIR / "vllm_bf16_1024_metrics.json").read_text(encoding="utf-8")),
        }

    # Check or install vllm
    has_vllm = False
    try:
        import vllm  # noqa: F401
        has_vllm = True
    except Exception:
        log("Installing vllm ...")
        res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
        if res.returncode == 0:
            has_vllm = True
        else:
            log(f"vllm pip install failed (rc={res.returncode}): {res.stderr[-800:]}")

    results: dict[str, Any] = {}
    if not has_vllm:
        log("Skipping vLLM server (not available); will record error in vllm_status.json.")
        (OUT_DIR / "vllm_status.json").write_text(json.dumps({"available": False, "error": "pip install vllm failed"}, indent=2))
        return results

    vllm_bin = shutil.which("vllm") or sys.executable
    base_cmd = [vllm_bin, "serve"] if vllm_bin != sys.executable else [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model"]

    # Detect GPU compute capability: BF16 on Ampere+/L4 (sm>=80), FP16 on Turing/T4 (sm75)
    vllm_dtype = "bfloat16"
    vllm_quant_label = "BF16 (merged)"
    vllm_max_len = "8192"
    vllm_gpu_util = "0.85"
    extra_vllm_flags: list[str] = []
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
            vllm_dtype = "half"
            vllm_quant_label = "FP16 (merged BF16 on T4)"
            vllm_max_len = "4096"
            vllm_gpu_util = "0.90"
            extra_vllm_flags = ["--enforce-eager"]
    except Exception:
        pass

    # Launch once with generous max_pixels (client-side LANCZOS resizing controls exact 1536px vs 1024px resolution!)
    vllm_log = OUT_DIR / "vllm_server.log"
    log_fh = vllm_log.open("w", encoding="utf-8")
    cmd = [
        *base_cmd,
        str(MERGED_DIR),
        "--served-model-name", "ScreenGuard-VLM-4B-v3",
        "--dtype", vllm_dtype,
        "--max-model-len", vllm_max_len,
        "--gpu-memory-utilization", vllm_gpu_util,
        "--mm-processor-kwargs", '{"max_pixels": 2359296}',
        "--host", "127.0.0.1",
        "--port", "18000",
        *extra_vllm_flags,
    ]
    log(f"Starting vLLM ({vllm_dtype}) server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        wait_for_server("http://127.0.0.1:18000/health", proc, timeout_s=300, log_path=vllm_log)
        results["vllm_bf16_1536"] = run_http_sample30_arm(
            rows, "http://127.0.0.1:18000", "ScreenGuard-VLM-4B-v3",
            "vllm_bf16_1536", "vLLM", vllm_quant_label, 1536, proc,
        )
        results["vllm_bf16_1024"] = run_http_sample30_arm(
            rows, "http://127.0.0.1:18000", "ScreenGuard-VLM-4B-v3",
            "vllm_bf16_1024", "vLLM", vllm_quant_label, 1024, proc,
        )
        (OUT_DIR / "vllm_status.json").write_text(json.dumps({"available": True, "ok": True}, indent=2))
    except Exception as exc:
        log(f"vLLM serving benchmark failed: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=4)
        log_fh.flush()
        tail = (OUT_DIR / "vllm_server.log").read_text(encoding="utf-8", errors="ignore")[-2000:]
        log(f"--- vllm_server.log tail ---\n{tail}")
        (OUT_DIR / "vllm_status.json").write_text(
            json.dumps({"available": True, "ok": False, "error": f"{type(exc).__name__}: {exc}", "log_tail": tail}, indent=2)
        )
    finally:
        stop_server(proc)
        log_fh.close()

    return results


# ==============================================================================
# STAGE 5: PACK GGUF CHUNKS (<1.4 GB EACH) + SHA256SUMS FOR SAFE COLAB DOWNLOAD
# ==============================================================================
def stage_pack() -> dict[str, Any]:
    log("=== STAGE 5: COMPUTE SHA-256 + SPLIT >1.4 GB GGUFs INTO 1400M CHUNKS ===")
    if GGUF_DL_DIR.exists():
        shutil.rmtree(GGUF_DL_DIR)
    GGUF_DL_DIR.mkdir(parents=True, exist_ok=True)

    # Decide which GGUFs to pack for download:
    # Always pack Q4_K_M + mmproj-F16; also pack Q8_0 (since it's already built and valuable if Q4 drops or users want Q8_0!)
    targets = [p for p in [Q4_GGUF, Q8_GGUF, MMPROJ_GGUF] if p.exists()]
    assert Q4_GGUF.exists() and MMPROJ_GGUF.exists(), "Missing Q4_K_M or mmproj-F16!"

    sha_lines: list[str] = []
    manifest: dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "files": {}}
    # Colab /api/contents base64-encodes files (+33%); 500M chunks stay safely below proxy 502 limits (~800M works, 1400M 502s)
    split_threshold = 500 * 1024 * 1024  # 500 MiB

    for src in targets:
        digest = sha256_file(src)
        size = src.stat().st_size
        sha_lines.append(f"{digest}  {src.name}")
        log(f"SHA256 {src.name} ({size / (1024**3):.3f} GB): {digest}")

        if size > split_threshold:
            prefix = GGUF_DL_DIR / f"{src.name}.part"
            run_cmd(["split", "-b", "500M", "-d", "-a", "2", str(src), str(prefix)])
            parts = sorted(GGUF_DL_DIR.glob(f"{src.name}.part*"))
            part_info = [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in parts]
            for pi in part_info:
                sha_lines.append(f"{pi['sha256']}  {pi['name']}")
            manifest["files"][src.name] = {
                "bytes": size,
                "sha256": digest,
                "split": True,
                "parts": part_info,
            }
            log(f"  Split {src.name} into {len(parts)} parts: {[p['name'] for p in part_info]}")
        else:
            dst = GGUF_DL_DIR / src.name
            shutil.copy2(src, dst)
            manifest["files"][src.name] = {
                "bytes": size,
                "sha256": digest,
                "split": False,
                "parts": [{"name": src.name, "bytes": size, "sha256": digest}],
            }

    (GGUF_DL_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (GGUF_DL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "gguf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Download package ready in {GGUF_DL_DIR}: {sorted(p.name for p in GGUF_DL_DIR.iterdir())}")
    return manifest


# ==============================================================================
# STAGE 6: GENERATE COMBINED BENCHMARK REPORT + SUMMARY.MD
# ==============================================================================
def stage_report() -> dict[str, Any]:
    log("=== STAGE 6: WRITE BENCHMARK_RESULTS.JSON & SUMMARY.MD ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merge_rep = json.loads((OUT_DIR / "merge_report.json").read_text(encoding="utf-8")) if (OUT_DIR / "merge_report.json").exists() else {}
    gguf_rep = json.loads((OUT_DIR / "gguf_report.json").read_text(encoding="utf-8")) if (OUT_DIR / "gguf_report.json").exists() else {}
    manifest = json.loads((OUT_DIR / "gguf_manifest.json").read_text(encoding="utf-8")) if (OUT_DIR / "gguf_manifest.json").exists() else {}

    arm_order = [
        "vllm_bf16_1536",
        "vllm_bf16_1024",
        "llama_q4km_1536",
        "llama_q4km_1024",
        "llama_q8_0_1536",
    ]
    arms: dict[str, Any] = {"pytorch_unsloth_4bit_1536_ref": PYTORCH_V3_REF}
    for arm in arm_order:
        p = OUT_DIR / f"{arm}_metrics.json"
        if p.exists():
            arms[arm] = json.loads(p.read_text(encoding="utf-8"))

    gpu_name = "unknown"
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
    except Exception:
        pass

    combined = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "merge": merge_rep,
        "gguf": gguf_rep,
        "manifest": manifest,
        "arms": arms,
    }
    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    lines = [
        "# ScreenGuard-VLM-4B-v3 — Gate 1A/1B Export & Production Serving Benchmark",
        "",
        f"- **GPU**: `{gpu_name}`",
        f"- **Base Model**: `{BASE_MODEL_ID}` (BF16 full merge of `v3_rl_lora.zip`, `finetune_vision_layers=True`, `r=32, alpha=64`)",
        f"- **llama.cpp revision**: `{gguf_rep.get('llama_cpp_rev', 'n/a')}`",
        f"- **Benchmark**: Strictly zero-shot `screenpipe/screenleak` Sample-30 (`n=30`: 25 PII + 5 clean negatives, 133 spans, official scorer, `{WARMUP_FRAMES}` warmup frames, `policy_profile={POLICY_PROFILE}`)",
        "",
        "## 1. Parity & Serving Latency Matrix (PyTorch Reference vs `vLLM` BF16 vs `llama-server` GGUF)",
        "",
        "| Engine | Quant / Weights | Max Edge | Region ZL | Strict ZL | Span Recall (133) | Clean-Neg Oversmash | Avg Neg FP | p50 (ms) | p95 (ms) | Mean (ms) | Peak VRAM (MB) | JSON Valid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key in ["pytorch_unsloth_4bit_1536_ref", *arm_order]:
        if key not in arms:
            continue
        m = arms[key]
        p50 = f"{m['latency_ms']['p50']:.0f}" if m["latency_ms"].get("p50") is not None else "—"
        p95 = f"{m['latency_ms']['p95']:.0f}" if m["latency_ms"].get("p95") is not None else "—"
        mean = f"{m['latency_ms']['mean']:.0f}" if m["latency_ms"].get("mean") is not None else "—"
        vram = f"{m['peak_vram_mb']:.0f}" if m.get("peak_vram_mb") is not None else "—"
        lines.append(
            f"| {m['engine']} | {m['quant']} | {m['max_edge']}px | "
            f"{m['region_zero_leak']:.1%} ({m['region_zero_leak_count']}) | "
            f"{m['strict_zero_leak']:.1%} ({m['strict_zero_leak_count']}) | "
            f"{m['region_span_recall']:.1%} ({m['region_span_caught']}) | "
            f"{m['oversmash_neg_rate']:.1%} ({m['oversmash_neg_count']}) | "
            f"{m['avg_neg_fp_boxes']:.2f} | {p50} | {p95} | {mean} | {vram} | {m['format_valid_rate']:.0%} |"
        )

    lines += [
        "",
        "## 2. Exported GGUF + Fine-Tuned `mmproj` Artifacts",
        "",
        "| File | Size (GB) | Bytes | SHA-256 |",
        "|---|---:|---:|---|",
    ]
    for fname, info in manifest.get("files", {}).items():
        lines.append(
            f"| `{fname}` | {info['bytes'] / (1024**3):.3f} | {info['bytes']:,} | `{info['sha256']}` |"
        )

    lines += [
        "",
        "## 3. Merge Verification (Vision + Language Deltas)",
        "",
        f"- Adapter keys: `{merge_rep.get('adapter_total_keys')}` total (`{merge_rep.get('adapter_vision_keys')}` vision, `{merge_rep.get('adapter_lang_keys')}` language)",
        f"- Attached LoRA params: `{merge_rep.get('attached_lora_params')}` total (`{merge_rep.get('attached_vision_lora_params')}` vision, `{merge_rep.get('attached_lang_lora_params')}` language)",
        "- Post-merge L2 tensor diffs vs stock `Qwen/Qwen3-VL-4B-Instruct`:",
    ]
    for pname, diff in (merge_rep.get("probe_l2_diffs") or {}).items():
        lines.append(f"  - `{pname}`: `{diff}`")

    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote {OUT_DIR / 'summary.md'}")
    print("\n" + (OUT_DIR / "summary.md").read_text(encoding="utf-8"), flush=True)
    return combined


def main() -> None:
    stage = os.environ.get("SG_STAGE", "all").strip().lower()
    log(f"Starting colab_export_and_bench_v3.py (SG_STAGE={stage})")
    if stage in ("all", "merge"):
        stage_merge()
    if stage in ("all", "gguf"):
        stage_gguf()
    if stage in ("all", "bench_llama"):
        stage_bench_llama()
    if stage in ("all", "bench_vllm"):
        stage_bench_vllm()
    if stage in ("all", "pack"):
        stage_pack()
    if stage in ("all", "report"):
        stage_report()
    log(f"Finished SG_STAGE={stage} cleanly.")


if __name__ == "__main__":
    main()
