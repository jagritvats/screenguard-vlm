"""Holdout evaluation metrics and CLI for ScreenGuard-VLM."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .rewards import (
    SCREEN_AREA,
    compute_containment,
    compute_iou,
    compute_oversmash_area,
    match_boxes,
)
from .schema import BBox, RedactionResult


@dataclass(frozen=True)
class EvalMetrics:
    """Dataset-level evaluation summary."""

    num_samples: int
    region_zero_leak: float
    oversmash_pct: float
    precision: float
    recall: float
    f2_at_iou50: float
    hard_negative_false_redaction_rate: float
    total_gt_secrets: int
    total_pred_boxes: int
    total_matched_tp: int
    total_hard_negatives: int
    total_hard_negative_hits: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects from disk."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _extract_bboxes(items: Sequence[Any]) -> list[BBox]:
    boxes: list[BBox] = []
    for item in items:
        if isinstance(item, dict) and "bbox_2d" in item:
            b = item["bbox_2d"]
        else:
            b = item
        boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    return boxes


def _extract_pred_boxes(pred_entry: Any) -> list[BBox]:
    """Normalize prediction entry (dict with boxes/secrets, JSON string, or RedactionResult)."""
    if pred_entry is None:
        return []
    if isinstance(pred_entry, RedactionResult):
        return [b.bbox_2d for b in pred_entry.boxes]
    if isinstance(pred_entry, str):
        try:
            parsed = RedactionResult.from_json(pred_entry)
            return [b.bbox_2d for b in parsed.boxes]
        except (ValueError, KeyError, TypeError):
            return []
    if isinstance(pred_entry, dict):
        if "completion" in pred_entry and isinstance(pred_entry["completion"], str):
            return _extract_pred_boxes(pred_entry["completion"])
        if "boxes" in pred_entry:
            return _extract_bboxes(pred_entry["boxes"])
        if "secrets" in pred_entry:
            return _extract_bboxes(pred_entry["secrets"])
    if isinstance(pred_entry, list):
        return _extract_bboxes(pred_entry)
    return []


def evaluate_dataset(
    ground_truth_records: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Any],
    iou_threshold: float = 0.5,
    hn_iou_threshold: float = 0.3,
    hn_containment_threshold: float = 0.5,
) -> EvalMetrics:
    """Evaluate predictions against ground-truth JSONL records.

    Metrics:
    - region_zero_leak: fraction of screens with 100% GT secret recall at IoU >= iou_threshold
    - oversmash_pct: mean % of screen area occluded outside GT secret regions
    - precision / recall / f2_at_iou50: micro-averaged across all secret boxes
    - hard_negative_false_redaction_rate: fraction of planted hard negatives falsely redacted
    """
    num_samples = len(ground_truth_records)
    if num_samples == 0:
        return EvalMetrics(
            num_samples=0,
            region_zero_leak=1.0,
            oversmash_pct=0.0,
            precision=1.0,
            recall=1.0,
            f2_at_iou50=1.0,
            hard_negative_false_redaction_rate=0.0,
            total_gt_secrets=0,
            total_pred_boxes=0,
            total_matched_tp=0,
            total_hard_negatives=0,
            total_hard_negative_hits=0,
        )

    zero_leak_screens = 0
    oversmash_pcts: list[float] = []
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_hn = 0
    total_hn_hits = 0

    for rec in ground_truth_records:
        sample_id = str(rec["id"])
        gt_boxes = _extract_bboxes(rec.get("secrets", []))
        hn_boxes = _extract_bboxes(rec.get("hard_negatives", []))
        pred_boxes = _extract_pred_boxes(predictions_by_id.get(sample_id))

        matches = match_boxes(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        tp = len(matches)

        total_gt += len(gt_boxes)
        total_pred += len(pred_boxes)
        total_tp += tp

        if len(gt_boxes) == 0 or tp == len(gt_boxes):
            zero_leak_screens += 1

        excess_area = compute_oversmash_area(pred_boxes, gt_boxes)
        oversmash_pcts.append((excess_area / SCREEN_AREA) * 100.0)

        total_hn += len(hn_boxes)
        for hn in hn_boxes:
            for pred in pred_boxes:
                if (
                    compute_iou(pred, hn) >= hn_iou_threshold
                    or compute_containment(pred, hn) >= hn_containment_threshold
                ):
                    total_hn_hits += 1
                    break

    if total_gt == 0 and total_pred == 0:
        precision = 1.0
        recall = 1.0
    else:
        precision = total_tp / total_pred if total_pred > 0 else 0.0
        recall = total_tp / total_gt if total_gt > 0 else 0.0

    beta_sq = 4.0  # F2
    f2 = (
        (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        if (precision > 0.0 or recall > 0.0)
        else 0.0
    )

    hn_frr = (total_hn_hits / total_hn) if total_hn > 0 else 0.0
    mean_oversmash = sum(oversmash_pcts) / num_samples

    return EvalMetrics(
        num_samples=num_samples,
        region_zero_leak=round(zero_leak_screens / num_samples, 6),
        oversmash_pct=round(mean_oversmash, 6),
        precision=round(precision, 6),
        recall=round(recall, 6),
        f2_at_iou50=round(f2, 6),
        hard_negative_false_redaction_rate=round(hn_frr, 6),
        total_gt_secrets=total_gt,
        total_pred_boxes=total_pred,
        total_matched_tp=total_tp,
        total_hard_negatives=total_hn,
        total_hard_negative_hits=total_hn_hits,
    )


def evaluate_files(
    gt_jsonl_path: str | Path,
    pred_jsonl_path: str | Path,
    iou_threshold: float = 0.5,
) -> EvalMetrics:
    """Load ground-truth and prediction JSONL files and evaluate."""
    gt_records = load_jsonl(gt_jsonl_path)
    pred_records = load_jsonl(pred_jsonl_path)
    preds_by_id = {str(rec["id"]): rec for rec in pred_records}
    return evaluate_dataset(gt_records, preds_by_id, iou_threshold=iou_threshold)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ScreenGuard-VLM JSONL predictions.")
    parser.add_argument("--gt", required=True, help="Path to ground-truth samples.jsonl")
    parser.add_argument("--pred", required=True, help="Path to predictions JSONL")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold (default: 0.5)")
    args = parser.parse_args(argv)

    metrics = evaluate_files(args.gt, args.pred, iou_threshold=args.iou)
    print(json.dumps(metrics.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
