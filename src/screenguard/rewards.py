"""Deterministic RLVR reward functions for ScreenGuard-VLM (pure Python)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .schema import BBox, RedactionBox, RedactionResult

SCREEN_AREA = 1_000_000.0  # 1000 x 1000 normalized coordinate plane

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "format": 0.20,
    "f2": 0.80,
    "hard_negative": 0.50,
    "overblur": 1.50,
}


def _as_bbox(box: BBox | RedactionBox | Sequence[float]) -> BBox:
    if isinstance(box, RedactionBox):
        return box.bbox_2d
    return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def _rect_intersection(box_a: BBox, box_b: BBox) -> BBox | None:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _rect_area(box: BBox) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def compute_iou(
    box_a: BBox | RedactionBox | Sequence[float],
    box_b: BBox | RedactionBox | Sequence[float],
) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    a = _as_bbox(box_a)
    b = _as_bbox(box_b)
    inter_rect = _rect_intersection(a, b)
    if inter_rect is None:
        return 0.0
    inter = _rect_area(inter_rect)
    union = _rect_area(a) + _rect_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def compute_containment(
    outer_box: BBox | RedactionBox | Sequence[float],
    inner_box: BBox | RedactionBox | Sequence[float],
) -> float:
    """Fraction of inner_box area covered by outer_box (in [0.0, 1.0])."""
    outer = _as_bbox(outer_box)
    inner = _as_bbox(inner_box)
    inner_area = _rect_area(inner)
    if inner_area <= 0.0:
        return 0.0
    inter_rect = _rect_intersection(outer, inner)
    if inter_rect is None:
        return 0.0
    return _rect_area(inter_rect) / inner_area


def boxes_union_area(boxes: Sequence[BBox | RedactionBox | Sequence[float]]) -> float:
    """Compute exact 2D union area of axis-aligned rectangles via x-sweep."""
    rects = [_as_bbox(b) for b in boxes]
    rects = [r for r in rects if r[2] > r[0] and r[3] > r[1]]
    if not rects:
        return 0.0

    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total_area = 0.0
    for i in range(len(xs) - 1):
        x_left, x_right = xs[i], xs[i + 1]
        dx = x_right - x_left
        if dx <= 0.0:
            continue
        intervals = sorted((r[1], r[3]) for r in rects if r[0] <= x_left and r[2] >= x_right)
        if not intervals:
            continue
        covered_y = 0.0
        cur_start, cur_end = intervals[0]
        for y1, y2 in intervals[1:]:
            if y1 <= cur_end:
                cur_end = max(cur_end, y2)
            else:
                covered_y += cur_end - cur_start
                cur_start, cur_end = y1, y2
        covered_y += cur_end - cur_start
        total_area += dx * covered_y
    return total_area


def compute_oversmash_area(
    pred_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    gt_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
) -> float:
    """Exact predicted union area lying outside all ground-truth secret boxes."""
    preds = [_as_bbox(b) for b in pred_boxes]
    gts = [_as_bbox(b) for b in gt_boxes]
    if not preds:
        return 0.0
    pred_union = boxes_union_area(preds)
    if not gts:
        return pred_union
    intersections: list[BBox] = []
    for p in preds:
        for g in gts:
            inter = _rect_intersection(p, g)
            if inter is not None:
                intersections.append(inter)
    overlap_with_gt = boxes_union_area(intersections)
    return max(0.0, pred_union - overlap_with_gt)


def _hungarian_min_cost(cost: list[list[float]]) -> list[int]:
    """Exact Hungarian algorithm for rectangular matrix (rows <= cols).

    Returns list `assignment` where row `i` is assigned to column `assignment[i]`.
    """
    n = len(cost)
    m = len(cost[0])
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def match_boxes(
    pred_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    gt_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Optimal 1-to-1 Hungarian bipartite matching maximizing valid matches then IoU.

    Returns list of (pred_idx, gt_idx, iou) pairs with iou >= iou_threshold.
    """
    n = len(pred_boxes)
    m = len(gt_boxes)
    if n == 0 or m == 0:
        return []

    ious = [[compute_iou(pred_boxes[i], gt_boxes[j]) for j in range(m)] for i in range(n)]
    # Weight guarantees maximizing match count first, then total IoU among ties.
    match_bonus = float(max(n, m) + 2)
    weights = [
        [match_bonus + ious[i][j] if ious[i][j] >= iou_threshold else 0.0 for j in range(m)]
        for i in range(n)
    ]
    max_w = match_bonus + 1.0

    transposed = n > m
    if transposed:
        cost = [[max_w - weights[i][j] for i in range(n)] for j in range(m)]
        assign = _hungarian_min_cost(cost)
        pairs = [(assign[j], j) for j in range(m) if assign[j] >= 0]
    else:
        cost = [[max_w - weights[i][j] for j in range(m)] for i in range(n)]
        assign = _hungarian_min_cost(cost)
        pairs = [(i, assign[i]) for i in range(n) if assign[i] >= 0]

    matches = [
        (pred_idx, gt_idx, ious[pred_idx][gt_idx])
        for pred_idx, gt_idx in pairs
        if ious[pred_idx][gt_idx] >= iou_threshold
    ]
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches


def format_reward(completion: str) -> float:
    """Return 1.0 if completion parses as strict RedactionResult JSON, else 0.0."""
    if not isinstance(completion, str) or not completion.strip():
        return 0.0
    try:
        RedactionResult.from_json(completion)
        return 1.0
    except (ValueError, KeyError, TypeError):
        return 0.0


def recall_f2_iou_reward(
    pred_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    gt_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    iou_threshold: float = 0.5,
    beta: float = 2.0,
) -> float:
    """Recall-weighted F-beta (default F2) reward at IoU >= iou_threshold."""
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return 1.0
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return 0.0

    matches = match_boxes(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
    tp = len(matches)
    if tp == 0:
        return 0.0

    precision = tp / len(pred_boxes)
    recall = tp / len(gt_boxes)
    beta_sq = beta * beta
    return (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)


def hard_negative_penalty(
    pred_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    hard_neg_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    iou_threshold: float = 0.3,
    containment_threshold: float = 0.5,
) -> float:
    """Non-positive penalty in [-1.0, 0.0] for falsely redacting planted hard negatives."""
    if not hard_neg_boxes or not pred_boxes:
        return 0.0

    hits = 0
    for hn in hard_neg_boxes:
        for pred in pred_boxes:
            if (
                compute_iou(pred, hn) >= iou_threshold
                or compute_containment(pred, hn) >= containment_threshold
            ):
                hits += 1
                break
    return -(hits / len(hard_neg_boxes))


def overblur_area_penalty(
    pred_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    gt_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    screen_area: float = SCREEN_AREA,
    grace_fraction: float = 0.01,
) -> float:
    """Non-positive penalty in [-1.0, 0.0] for blurring excess non-secret screen area."""
    if not pred_boxes:
        return 0.0
    excess_area = compute_oversmash_area(pred_boxes, gt_boxes)
    excess_frac = excess_area / screen_area
    if excess_frac <= grace_fraction:
        return 0.0
    denom = max(1e-9, 1.0 - grace_fraction)
    return -min(1.0, (excess_frac - grace_fraction) / denom)


def combined_reward(
    completion: str | RedactionResult,
    gt_boxes: Sequence[BBox | RedactionBox | Sequence[float]],
    hard_neg_boxes: Sequence[BBox | RedactionBox | Sequence[float]] | None = None,
    weights: Mapping[str, float] | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute total RLVR reward and itemized breakdown for a single completion."""
    w = dict(DEFAULT_REWARD_WEIGHTS)
    if weights:
        w.update(weights)

    if isinstance(completion, RedactionResult):
        fmt = 1.0
        parsed: RedactionResult | None = completion
    else:
        fmt = format_reward(completion)
        parsed = RedactionResult.from_json(completion) if fmt > 0.0 else None

    if parsed is None:
        return {
            "total": 0.0,
            "format": 0.0,
            "f2": 0.0,
            "hard_negative_penalty": 0.0,
            "overblur_penalty": 0.0,
        }

    pred_boxes = parsed.boxes
    f2 = recall_f2_iou_reward(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
    hn_pen = hard_negative_penalty(pred_boxes, hard_neg_boxes or [])
    ob_pen = overblur_area_penalty(pred_boxes, gt_boxes)

    total = (
        w["format"] * fmt
        + w["f2"] * f2
        + w["hard_negative"] * hn_pen
        + w["overblur"] * ob_pen
    )
    return {
        "total": round(total, 6),
        "format": round(fmt, 6),
        "f2": round(f2, 6),
        "hard_negative_penalty": round(hn_pen, 6),
        "overblur_penalty": round(ob_pen, 6),
    }


def grpo_reward_func(
    completions: Sequence[Any],
    gt_boxes: Sequence[Sequence[BBox]],
    hard_neg_boxes: Sequence[Sequence[BBox]] | None = None,
    weights: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible batch reward function.

    Accepts either plain string completions or chat-message completion lists
    (e.g. `[[{"role": "assistant", "content": "..."}], ...]`).
    """
    hn_list = hard_neg_boxes if hard_neg_boxes is not None else [[] for _ in completions]
    rewards: list[float] = []
    for comp, gt, hn in zip(completions, gt_boxes, hn_list):
        if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
            text = str(comp[-1].get("content", ""))
        else:
            text = str(comp)
        breakdown = combined_reward(text, gt_boxes=gt, hard_neg_boxes=hn, weights=weights)
        rewards.append(breakdown["total"])
    return rewards
