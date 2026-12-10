"""ScreenGuard-VLM: Policy-Conditioned Visual Secret & PII Firewall VLM."""

from .schema import (
    ALLOWED_LABELS,
    HARD_NEGATIVE_CATEGORIES,
    POLICY_PROFILES,
    PlaceholderVault,
    RedactionBox,
    RedactionResult,
)
from .rewards import (
    combined_reward,
    compute_iou,
    format_reward,
    grpo_reward_func,
    hard_negative_penalty,
    match_boxes,
    overblur_area_penalty,
    recall_f2_iou_reward,
)

__all__ = [
    "ALLOWED_LABELS",
    "HARD_NEGATIVE_CATEGORIES",
    "POLICY_PROFILES",
    "PlaceholderVault",
    "RedactionBox",
    "RedactionResult",
    "combined_reward",
    "compute_iou",
    "format_reward",
    "grpo_reward_func",
    "hard_negative_penalty",
    "match_boxes",
    "overblur_area_penalty",
    "recall_f2_iou_reward",
]
