"""Data structures, validation, policy profiles, and reversible placeholder vault."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

COORD_MIN = 0
COORD_MAX = 1000

CORE_ALLOWED_LABELS: frozenset[str] = frozenset(
    {
        "API_KEY",
        "SECRET_TOKEN",
        "PRIVATE_KEY",
        "PASSWORD",
        "EMAIL",
        "PHONE",
        "SSN",
        "CREDIT_CARD",
        "ADDRESS",
        "PII_NAME",
        "INVOICE_ID",
        "QR_SECRET",
        "CHAT_SECRET",
    }
)

WORKSPACE_PRIVACY_LABELS: frozenset[str] = frozenset(
    {
        "PRIVATE_ORG",
        "PRIVATE_URL",
        "PRIVATE_REPO",
        "PRIVATE_CHANNEL",
    }
)

ALLOWED_LABELS: frozenset[str] = CORE_ALLOWED_LABELS | WORKSPACE_PRIVACY_LABELS

HARD_NEGATIVE_CATEGORIES: frozenset[str] = frozenset(
    {
        "GIT_SHA",
        "UUID",
        "MOCK_KEY",
        "PLACEHOLDER_DOC",
        "PUBLIC_URL",
        "VERSION_HASH",
    }
)

POLICY_PROFILES: dict[str, frozenset[str]] = {
    "strict_cua": CORE_ALLOWED_LABELS,
    "desktop_privacy": ALLOWED_LABELS,
    "dev_terminal": frozenset(
        {"API_KEY", "SECRET_TOKEN", "PRIVATE_KEY", "PASSWORD", "CHAT_SECRET", "EMAIL"}
    ),
    "document_kyc": frozenset(
        {"EMAIL", "PHONE", "SSN", "CREDIT_CARD", "ADDRESS", "PII_NAME", "INVOICE_ID", "QR_SECRET"}
    ),
}

PLACEHOLDER_PATTERN = re.compile(r"^\[\[([A-Z][A-Z0-9_]*)#([1-9][0-9]*)\]\]$")
PLACEHOLDER_FIND_PATTERN = re.compile(r"\[\[[A-Z][A-Z0-9_]*#[1-9][0-9]*\]\]")

BBox = tuple[float, float, float, float]


def validate_bbox(bbox: Sequence[float | int]) -> BBox:
    """Validate normalized [x1, y1, x2, y2] bbox in [0, 1000] with positive area."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox_2d must have length 4, got {bbox!r}")
    coords: list[float] = []
    for c in bbox:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            raise ValueError(f"bbox_2d coordinates must be numeric, got {c!r}")
        val = float(c)
        if val < COORD_MIN or val > COORD_MAX:
            raise ValueError(f"bbox_2d coordinate {val} out of [{COORD_MIN}, {COORD_MAX}]")
        coords.append(val)
    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"bbox_2d must satisfy x1 < x2 and y1 < y2, got {coords}")
    return (x1, y1, x2, y2)


def is_valid_placeholder(token: str, expected_label: str | None = None) -> bool:
    """Check whether token matches [[TYPE#N]] and optionally matches expected_label."""
    if not isinstance(token, str):
        return False
    match = PLACEHOLDER_PATTERN.match(token)
    if not match:
        return False
    label_part = match.group(1)
    if label_part not in ALLOWED_LABELS:
        return False
    if expected_label is not None and label_part != expected_label:
        return False
    return True


@dataclass(frozen=True)
class RedactionBox:
    """Single visual redaction region with normalized [0..1000] coordinates."""

    bbox_2d: BBox
    label: str
    placeholder: str
    confidence: float = 1.0

    def __post_init__(self) -> None:
        normalized = validate_bbox(self.bbox_2d)
        object.__setattr__(self, "bbox_2d", normalized)

        if self.label not in ALLOWED_LABELS:
            raise ValueError(f"Unknown label {self.label!r}; allowed: {sorted(ALLOWED_LABELS)}")

        if not is_valid_placeholder(self.placeholder, expected_label=self.label):
            raise ValueError(
                f"Invalid placeholder {self.placeholder!r} for label {self.label!r}; "
                f"expected [[{self.label}#N]]"
            )

        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError(f"confidence must be a float in [0, 1], got {self.confidence!r}")
        conf = float(self.confidence)
        if not (0.0 <= conf <= 1.0):
            raise ValueError(f"confidence {conf} out of [0.0, 1.0]")
        object.__setattr__(self, "confidence", conf)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_2d
        return (x2 - x1) * (y2 - y1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_2d": [round(c, 2) for c in self.bbox_2d],
            "label": self.label,
            "placeholder": self.placeholder,
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RedactionBox":
        if not isinstance(data, dict):
            raise ValueError("RedactionBox entry must be a dict")
        return cls(
            bbox_2d=data["bbox_2d"],
            label=data["label"],
            placeholder=data["placeholder"],
            confidence=data.get("confidence", 1.0),
        )


@dataclass
class RedactionResult:
    """Structured VLM output for a single image/frame."""

    boxes: list[RedactionBox] = field(default_factory=list)
    policy_profile: str = "strict_cua"

    def __post_init__(self) -> None:
        if self.policy_profile not in POLICY_PROFILES:
            raise ValueError(
                f"Unknown policy_profile {self.policy_profile!r}; "
                f"allowed: {sorted(POLICY_PROFILES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_profile": self.policy_profile,
            "boxes": [box.to_dict() for box in self.boxes],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RedactionResult":
        if not isinstance(data, dict):
            raise ValueError("RedactionResult payload must be a JSON object")
        if "boxes" not in data or not isinstance(data["boxes"], list):
            raise ValueError("RedactionResult payload must contain a 'boxes' list")
        policy = data.get("policy_profile", "strict_cua")
        boxes = [RedactionBox.from_dict(item) for item in data["boxes"]]
        return cls(boxes=boxes, policy_profile=policy)

    @classmethod
    def from_json(cls, text: str) -> "RedactionResult":
        raw = strip_json_fence(text)
        data = json.loads(raw)
        return cls.from_dict(data)


def strip_json_fence(text: str) -> str:
    """Strip optional single ```json ... ``` markdown fence around a JSON payload."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    return cleaned


class PlaceholderVault:
    """Deterministic local vault mapping typed placeholders [[TYPE#N]] <-> raw values."""

    def __init__(self) -> None:
        self._token_to_value: dict[str, str] = {}
        self._key_to_token: dict[tuple[str, str], str] = {}
        self._counters: dict[str, int] = {}

    def register(self, label: str, value: str) -> str:
        """Return existing placeholder for (label, value) or allocate the next [[LABEL#N]]."""
        if label not in ALLOWED_LABELS:
            raise ValueError(f"Unknown label {label!r}")
        if not isinstance(value, str) or not value:
            raise ValueError("Secret value must be a non-empty string")

        key = (label, value)
        existing = self._key_to_token.get(key)
        if existing is not None:
            return existing

        next_idx = self._counters.get(label, 0) + 1
        self._counters[label] = next_idx
        token = f"[[{label}#{next_idx}]]"
        self._key_to_token[key] = token
        self._token_to_value[token] = value
        return token

    def resolve(self, token: str) -> str:
        """Look up the raw value for a registered placeholder token."""
        if token not in self._token_to_value:
            raise KeyError(f"Unknown placeholder token: {token}")
        return self._token_to_value[token]

    def restore_text(self, text: str) -> str:
        """Replace all registered [[TYPE#N]] tokens in text with their raw values."""
        def _replace(match: re.Match[str]) -> str:
            tok = match.group(0)
            return self._token_to_value.get(tok, tok)

        return PLACEHOLDER_FIND_PATTERN.sub(_replace, text)

    def redact_text(self, text: str) -> str:
        """Replace all known vault secret values in text with their placeholders."""
        result = text
        # Replace longest values first to avoid partial prefix collisions.
        items = sorted(self._token_to_value.items(), key=lambda kv: len(kv[1]), reverse=True)
        for token, value in items:
            result = result.replace(value, token)
        return result

    def __len__(self) -> int:
        return len(self._token_to_value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [
                {"token": token, "label": label, "value": value}
                for (label, value), token in self._key_to_token.items()
            ]
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlaceholderVault":
        vault = cls()
        for entry in data.get("entries", []):
            token = entry["token"]
            label = entry["label"]
            value = entry["value"]
            if not is_valid_placeholder(token, expected_label=label):
                raise ValueError(f"Invalid vault entry token {token!r} for label {label!r}")
            idx = int(PLACEHOLDER_PATTERN.match(token).group(2))  # type: ignore[union-attr]
            vault._token_to_value[token] = value
            vault._key_to_token[(label, value)] = token
            vault._counters[label] = max(vault._counters.get(label, 0), idx)
        return vault
