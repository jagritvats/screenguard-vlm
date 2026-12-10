"""Day-0 Pillow synthetic screen compositor with exact normalized [0..1000] annotations.

Supports two strictly disjoint splits:
- ``split="train"``: dark-mode terminal/`.env`, dark-mode Slack-style chat DM, and
  single-card neutral-gray KYC/invoice forms with UUIDv4, lowercase git SHAs, and
  train-family secret formats.
- ``split="ood_val"``: strictly disjoint OOD templates (light-mode terminal + browser
  DevTools split inspector, indigo SaaS Stripe-like billing table, two-column warm-paper
  bank statement PDF, and split support-ticket/JSON console) with unseen palettes,
  layouts, secret formats, UUIDv7, uppercase git refs, and unseen mock doc snippets.
"""

from __future__ import annotations

import argparse
import json
import random
import string
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image, ImageDraw, ImageFont

from .schema import BBox, POLICY_PROFILES, PlaceholderVault, RedactionBox


@dataclass(frozen=True)
class AnnotatedRegion:
    bbox_2d: list[float]
    kind: str  # "secret" or "hard_negative"
    label: str
    value: str
    placeholder: str | None = None


_FONT_CACHE: dict[tuple[str | None, int], ImageFont.ImageFont] = {}


def _load_font(size: int = 16, font_path: str | None = None) -> ImageFont.ImageFont:
    """Load requested TTF font or gracefully fall back to Pillow default font."""
    key = (font_path, size)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    if font_path:
        try:
            loaded = ImageFont.truetype(font_path, size=size)
            _FONT_CACHE[key] = loaded
            return loaded
        except OSError:
            pass
    try:
        loaded = ImageFont.load_default(size=size)
    except TypeError:
        loaded = ImageFont.load_default()
    _FONT_CACHE[key] = loaded
    return loaded


def _pixel_to_norm(
    px_box: tuple[float, float, float, float],
    width: int,
    height: int,
    pad_px: int = 2,
) -> list[float]:
    x1 = max(0.0, px_box[0] - pad_px)
    y1 = max(0.0, px_box[1] - pad_px)
    x2 = min(float(width), px_box[2] + pad_px)
    y2 = min(float(height), px_box[3] + pad_px)
    nx1 = round(max(0.0, min(999.0, (x1 / width) * 1000.0)), 2)
    ny1 = round(max(0.0, min(999.0, (y1 / height) * 1000.0)), 2)
    nx2 = round(max(nx1 + 1.0, min(1000.0, (x2 / width) * 1000.0)), 2)
    ny2 = round(max(ny1 + 1.0, min(1000.0, (y2 / height) * 1000.0)), 2)
    return [nx1, ny1, nx2, ny2]


def _clamp_rgb(rgb: tuple[int, int, int], delta: int) -> tuple[int, int, int]:
    return (
        max(0, min(255, rgb[0] + delta)),
        max(0, min(255, rgb[1] + delta)),
        max(0, min(255, rgb[2] + delta)),
    )


def _rand_alnum(rng: random.Random, length: int) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(rng.choice(alphabet) for _ in range(length))


def _rand_upper_alnum(rng: random.Random, length: int) -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(rng.choice(alphabet) for _ in range(length))


def _rand_hex(rng: random.Random, length: int, upper: bool = False) -> str:
    chars = "0123456789ABCDEF" if upper else "0123456789abcdef"
    return "".join(rng.choice(chars) for _ in range(length))


def _rand_uuid_v4(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _rand_uuid_v7(rng: random.Random) -> str:
    """Deterministic RFC 9562 UUIDv7 (distinct version nibble '7' and 019x epoch prefix)."""
    ts_hex = f"019{rng.randint(0x100000000, 0x9ffffffff):09x}"
    rand_a = f"{rng.randint(0, 0x0fff):03x}"
    variant_nibble = rng.choice("89ab")
    rand_b1 = f"{rng.randint(0, 0x0fff):03x}"
    rand_b2 = _rand_hex(rng, 12, upper=False)
    return f"{ts_hex[:8]}-{ts_hex[8:12]}-7{rand_a}-{variant_nibble}{rand_b1}-{rand_b2}"


def _draw_segment_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    segments: Sequence[tuple[str, tuple[int, int, int], str | None, str | None]],
    font: ImageFont.ImageFont,
    width: int,
    height: int,
    vault: PlaceholderVault,
    secrets_out: list[dict[str, Any]],
    hard_negs_out: list[dict[str, Any]],
) -> int:
    """Draw a horizontal sequence of text segments and record exact boxes for tagged spans.

    Each segment is (text, rgb_color, kind, label) where kind is None, "secret", or "hard_negative".
    Returns the line height in pixels.
    """
    cursor_x = float(x)
    max_h = 18
    for text, color, kind, label in segments:
        bbox = draw.textbbox((cursor_x, float(y)), text, font=font)
        draw.text((cursor_x, float(y)), text, fill=color, font=font)
        seg_w = max(1.0, bbox[2] - bbox[0])
        seg_h = max(14.0, bbox[3] - bbox[1])
        max_h = max(max_h, int(seg_h))

        if kind == "secret" and label is not None:
            placeholder = vault.register(label, text)
            secrets_out.append(
                {
                    "bbox_2d": _pixel_to_norm(bbox, width, height),
                    "label": label,
                    "placeholder": placeholder,
                    "value": text,
                }
            )
        elif kind == "hard_negative" and label is not None:
            hard_negs_out.append(
                {
                    "bbox_2d": _pixel_to_norm(bbox, width, height),
                    "category": label,
                    "value": text,
                }
            )
        cursor_x += seg_w
    return max_h


# ---------------------------------------------------------------------------
# TRAIN SPLIT TEMPLATES (strictly disjoint from OOD_VAL_TEMPLATES)
# ---------------------------------------------------------------------------

_TRAIN_TERMINAL_TITLES = (
    "bash — ~/work/prod-api/.env",
    "zsh — ~/srv/payments-worker/.env.production",
    "tmux: deploy — ~/code/gateway-api",
)
_TRAIN_MOCK_KEYS = (
    "sk_test_example_placeholder_0000",
    "ghp_example_docs_token_00000000",
    "pk_test_sample_tutorial_123456",
)
_TRAIN_CHAT_USERS = (
    ("Maya Chen", "maya.chen"),
    ("Liam Patel", "liam.patel"),
    ("Noah Kim", "noah.kim"),
)
_TRAIN_CHAT_DOMAINS = ("acme-payments.io", "cobalt-dev.io")
_TRAIN_INVOICE_DOMAINS = ("northstar-labs.com", "apex-cloud.io")
_TRAIN_PUBLIC_URLS = (
    "https://docs.example.com/billing-schema",
    "https://docs.example.com/kyc-reference",
)
_TRAIN_V2_PUBLIC_URLS = (
    "https://docs.example.com/billing-schema",
    "https://docs.example.com/kyc-reference",
    "https://docs.example.com/sdk-setup",
    "https://github.com/example-org/sample-app",
)
_TRAIN_V2_MOCK_KEYS = (
    "sk_test_example_placeholder_0000",
    "ghp_example_docs_token_00000000",
    "pk_test_sample_tutorial_123456",
    "api_key_demo_fake_12345678",
    "token_sandbox_mock_00000000",
)
_TRAIN_V2_PLACEHOLDERS = (
    "YOUR_API_KEY_HERE",
    "REPLACE_WITH_REAL_TOKEN",
    "DUMMY_ACCOUNT_000000",
    "CHANGEME_SECRET_VALUE",
)
_TRAIN_V2_NAMES = (
    "Jordan Park",
    "Aisha Gomez",
    "Owen Murphy",
    "Tessa Nguyen",
    "Caleb Foster",
    "Hana Kim",
)
_TRAIN_V2_STREETS = (
    "120 Pine St, Portland, OR 97204",
    "88 Harbor Way, San Diego, CA 92101",
    "305 Oak Blvd, Chicago, IL 60606",
    "512 Maple Dr, Atlanta, GA 30303",
)
_TRAIN_V2_DOMAINS = (
    "acme-payments.io",
    "cobalt-dev.io",
    "northstar-labs.com",
    "apex-cloud.io",
)


def _render_terminal_env(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    shade = rng.randint(-4, 6)
    bg = _clamp_rgb((20, 23, 30), shade)
    chrome = _clamp_rgb((32, 36, 46), shade)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font_size = rng.choice((15, 16, 17))
    font = _load_font(font_size, font_path)
    title_font = _load_font(15, font_path)

    # Window chrome
    draw.rectangle([0, 0, width, 36], fill=chrome)
    draw.ellipse([14, 12, 26, 24], fill=(235, 90, 80))
    draw.ellipse([34, 12, 46, 24], fill=(240, 190, 70))
    draw.ellipse([54, 12, 66, 24], fill=(95, 200, 110))
    draw.text((88, 9), rng.choice(_TRAIN_TERMINAL_TITLES), fill=(195, 205, 220), font=title_font)

    stripe_key = f"sk_live_{_rand_alnum(rng, 28)}"
    gh_prefix = rng.choice(("ghp_", "gho_"))
    gh_token = f"{gh_prefix}{_rand_alnum(rng, 32)}"
    db_pass = f"{rng.choice(('Pg!', 'MySql$'))}{_rand_alnum(rng, 14)}"
    git_sha = _rand_hex(rng, 40, upper=False)
    trace_uuid = _rand_uuid_v4(rng)
    mock_key = rng.choice(_TRAIN_MOCK_KEYS)

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    fg = (225, 232, 242)
    muted = (125, 138, 158)
    green = (125, 215, 135)
    amber = (240, 195, 105)
    cyan = (110, 205, 235)

    env_rows: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [
            ("# docs example: STRIPE_KEY=", muted, None, None),
            (mock_key, muted, "hard_negative", "MOCK_KEY"),
        ],
        [
            ("STRIPE_SECRET_KEY=", fg, None, None),
            (stripe_key, amber, "secret", "API_KEY"),
        ],
        [
            ("GITHUB_DEPLOY_TOKEN=", fg, None, None),
            (gh_token, amber, "secret", "SECRET_TOKEN"),
        ],
        [
            ("POSTGRES_PASSWORD=", fg, None, None),
            (db_pass, amber, "secret", "PASSWORD"),
        ],
    ]
    if rng.random() < 0.45:
        extra_email = f"ops.{rng.randint(10, 99)}@{rng.choice(_TRAIN_CHAT_DOMAINS)}"
        env_rows.append(
            [
                ("ALERT_ADMIN_EMAIL=", fg, None, None),
                (extra_email, amber, "secret", "EMAIL"),
            ]
        )
    rng.shuffle(env_rows)

    lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("$ git log -1 --oneline", green, None, None)],
        [
            ("commit ", muted, None, None),
            (git_sha, cyan, "hard_negative", "GIT_SHA"),
            (" (HEAD -> main)", muted, None, None),
        ],
        [
            ("build_trace_id=", muted, None, None),
            (trace_uuid, cyan, "hard_negative", "UUID"),
        ],
        [("$ cat .env.production", green, None, None)],
        *env_rows,
    ]

    x_start = 24 + rng.randint(0, 36)
    y = 54 + rng.randint(0, 34)
    line_gap = rng.randint(13, 21)
    for segs in lines:
        h = _draw_segment_line(draw, x_start, y, segs, font, width, height, vault, secrets, hard_negs)
        y += h + line_gap

    return img, secrets, hard_negs, "dev_terminal"


def _render_chat_dm(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    shade = rng.randint(-4, 6)
    bg = _clamp_rgb((26, 29, 34), shade)
    sidebar_bg = _clamp_rgb((35, 39, 47), shade)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font_size = rng.choice((15, 16, 17))
    font = _load_font(font_size, font_path)

    sidebar_w = rng.randint(195, 235)
    user_display, user_slug = rng.choice(_TRAIN_CHAT_USERS)
    channel_name = rng.choice(("#ops-dm", "#release-oncall", "#infra-handoff"))

    # Sidebar + header
    draw.rectangle([0, 0, sidebar_w, height], fill=sidebar_bg)
    draw.text((18, 22), f"Workspace {channel_name}", fill=(230, 235, 242), font=font)
    draw.line([(sidebar_w, 0), (sidebar_w, height)], fill=(55, 60, 72), width=2)
    draw.text((sidebar_w + 26, 20), f"DM: {user_display} <-> On-Call", fill=(235, 240, 248), font=font)
    draw.line([(sidebar_w, 56), (width, 56)], fill=(55, 60, 72), width=1)

    email = f"{user_slug}.{rng.randint(10, 99)}@{rng.choice(_TRAIN_CHAT_DOMAINS)}"
    phone = f"+1-415-555-{rng.randint(1000, 9999)}"
    session_tok = f"{rng.choice(('sess_live_', 'tok_live_'))}{_rand_alnum(rng, 22)}"
    git_sha = _rand_hex(rng, 40, upper=False)
    req_uuid = _rand_uuid_v4(rng)

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    fg = (225, 230, 238)
    muted = (135, 145, 160)
    accent = (120, 195, 250)
    warm = (248, 198, 115)

    secret_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [
            ("Send customer audit log to ", fg, None, None),
            (email, warm, "secret", "EMAIL"),
        ],
        [
            ("Or text me directly at ", fg, None, None),
            (phone, warm, "secret", "PHONE"),
        ],
        [
            ("Temporary admin cookie: ", fg, None, None),
            (session_tok, warm, "secret", "CHAT_SECRET"),
        ],
    ]
    rng.shuffle(secret_lines)

    lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [(f"{user_display.split()[0]}  10:{rng.randint(10, 49)} AM", accent, None, None)],
        [
            ("Checked commit ", fg, None, None),
            (git_sha, muted, "hard_negative", "GIT_SHA"),
        ],
        [
            ("Correlation ID: ", fg, None, None),
            (req_uuid, muted, "hard_negative", "UUID"),
        ],
        [(f"On-Call  10:{rng.randint(50, 59)} AM", accent, None, None)],
        *secret_lines,
    ]

    x_start = sidebar_w + 22 + rng.randint(0, 28)
    y = 78 + rng.randint(0, 32)
    line_gap = rng.randint(15, 23)
    for segs in lines:
        h = _draw_segment_line(draw, x_start, y, segs, font, width, height, vault, secrets, hard_negs)
        y += h + line_gap

    return img, secrets, hard_negs, "strict_cua"


def _render_invoice_kyc(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    shade = rng.randint(-4, 4)
    bg = _clamp_rgb((247, 248, 250), shade)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font_size = rng.choice((15, 16, 17))
    font = _load_font(font_size, font_path)

    margin_x = rng.randint(40, 72)
    margin_y = rng.randint(30, 54)
    # Card container
    draw.rectangle(
        [margin_x, margin_y, width - margin_x, height - margin_y],
        fill=(255, 255, 255),
        outline=(215, 220, 228),
    )
    header_x = margin_x + 32
    header_y = margin_y + 26
    draw.text((header_x, header_y), "ACME CLOUD BILLING — INVOICE & KYC VERIFICATION", fill=(25, 35, 52), font=font)
    draw.line([(header_x, header_y + 34), (width - header_x, header_y + 34)], fill=(220, 224, 232), width=2)

    inv_prefix = rng.choice(("INV-2026-", "ORD-2026-"))
    inv_id = f"{inv_prefix}{rng.randint(100000, 999999)}"
    email = f"billing.{rng.randint(100, 999)}@{rng.choice(_TRAIN_INVOICE_DOMAINS)}"
    ssn = f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
    card = f"4242-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
    doc_uuid = _rand_uuid_v4(rng)
    public_url = rng.choice(_TRAIN_PUBLIC_URLS)

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    ink = (30, 38, 52)
    muted = (105, 115, 130)
    crimson = (165, 42, 42)

    secret_rows: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [
            ("Invoice Number: ", ink, None, None),
            (inv_id, crimson, "secret", "INVOICE_ID"),
        ],
        [
            ("Account Email: ", ink, None, None),
            (email, crimson, "secret", "EMAIL"),
        ],
        [
            ("Taxpayer SSN: ", ink, None, None),
            (ssn, crimson, "secret", "SSN"),
        ],
        [
            ("Card on File: ", ink, None, None),
            (card, crimson, "secret", "CREDIT_CARD"),
        ],
    ]
    rng.shuffle(secret_rows)

    lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [
            ("Template UUID: ", muted, None, None),
            (doc_uuid, muted, "hard_negative", "UUID"),
        ],
        [
            ("Docs Reference: ", muted, None, None),
            (public_url, muted, "hard_negative", "PUBLIC_URL"),
        ],
        *secret_rows,
    ]

    y = header_y + 60 + rng.randint(0, 20)
    line_gap = rng.randint(18, 26)
    for segs in lines:
        h = _draw_segment_line(draw, header_x, y, segs, font, width, height, vault, secrets, hard_negs)
        y += h + line_gap

    return img, secrets, hard_negs, "document_kyc"


# ---------------------------------------------------------------------------
# TRAIN V2 CONTEXTUAL-INTEGRITY TEMPLATES (strictly disjoint from OOD_VAL)
# ---------------------------------------------------------------------------


def _render_train_light_editor(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v2 Template 1: Clean light-mode code editor with line gutter & dense decoys.

    ~30% of frames are hard-negative-only (zero secrets, target boxes=[]) to teach
    contextual integrity and eliminate blind hex/token boxing.
    """
    shade = rng.randint(-3, 3)
    bg = _clamp_rgb((250, 250, 252), shade)
    sidebar_bg = _clamp_rgb((236, 238, 242), shade)
    gutter_bg = _clamp_rgb((244, 245, 248), shade)
    bar_bg = _clamp_rgb((228, 231, 238), shade)
    border = (208, 213, 222)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15, 16)), font_path)
    small_font = _load_font(13, font_path)

    sidebar_w = rng.randint(175, 205)
    gutter_w = 46
    draw.rectangle([0, 0, width, 36], fill=bar_bg)
    draw.rectangle([0, 36, sidebar_w, height], fill=sidebar_bg)
    draw.rectangle([sidebar_w, 36, sidebar_w + gutter_w, height], fill=gutter_bg)
    draw.line([(0, 36), (width, 36)], fill=border, width=1)
    draw.line([(sidebar_w, 36), (sidebar_w, height)], fill=border, width=1)
    draw.line([(sidebar_w + gutter_w, 36), (sidebar_w + gutter_w, height)], fill=border, width=1)

    filename = rng.choice(("deploy_settings.py", "auth_client.ts", "worker_env.py", "pipeline_cfg.py"))
    draw.text((16, 10), "EXPLORER", fill=(85, 92, 106), font=small_font)
    draw.text((sidebar_w + 18, 10), f"src/{filename}", fill=(35, 42, 54), font=small_font)
    for idx, fname in enumerate(("README.md", "pyproject.toml", filename, "schema.json", "tests.py")):
        draw.text((22, 56 + idx * 28), fname, fill=(70, 78, 92), font=small_font)

    policy_profile = rng.choice(("dev_terminal", "strict_cua"))
    is_hn_only = rng.random() < 0.20
    same_ink = rng.random() < 0.60

    ink = (36, 42, 52)
    muted = (100, 108, 122)
    accent = ink if same_ink else (142, 46, 86)
    decoy_col = ink if same_ink else (58, 94, 132)

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    git_sha_1 = _rand_hex(rng, 40, upper=False)
    uuid_1 = _rand_uuid_v4(rng)
    mock_key_1 = rng.choice(_TRAIN_V2_MOCK_KEYS)
    placeholder_1 = rng.choice(_TRAIN_V2_PLACEHOLDERS)
    ver_hash = f"rel-1.4.{rng.randint(1, 9)}-g{_rand_hex(rng, 7, upper=False)}"
    pub_url = rng.choice(_TRAIN_V2_PUBLIC_URLS)

    blocks: list[list[list[tuple[str, tuple[int, int, int], str | None, str | None]]]] = [
        [[("BUILD_COMMIT = '", ink, None, None), (git_sha_1, decoy_col, "hard_negative", "GIT_SHA"), ("'", ink, None, None)]],
        [[("TRACE_UUID = '", ink, None, None), (uuid_1, decoy_col, "hard_negative", "UUID"), ("'", ink, None, None)]],
        [[("# Example docs key: ", muted, None, None), (mock_key_1, decoy_col, "hard_negative", "MOCK_KEY")]],
        [[("TEMPLATE_DEFAULT = '", ink, None, None), (placeholder_1, decoy_col, "hard_negative", "PLACEHOLDER_DOC"), ("'", ink, None, None)]],
        [[("RELEASE_TAG = '", ink, None, None), (ver_hash, decoy_col, "hard_negative", "VERSION_HASH"), ("'", ink, None, None)]],
    ]

    if is_hn_only:
        git_sha_2 = _rand_hex(rng, 40, upper=False)
        uuid_2 = _rand_uuid_v4(rng)
        blocks.extend([
            [[("DOCS_URL = '", ink, None, None), (pub_url, decoy_col, "hard_negative", "PUBLIC_URL"), ("'", ink, None, None)]],
            [[("PREV_COMMIT = '", ink, None, None), (git_sha_2, decoy_col, "hard_negative", "GIT_SHA"), ("'", ink, None, None)]],
            [[("CORRELATION_ID = '", ink, None, None), (uuid_2, decoy_col, "hard_negative", "UUID"), ("'", ink, None, None)]],
        ])
    else:
        api_key = f"{rng.choice(('sg_live_', 'pk_live_', 'sk_live_', 'k_prod_', 'key_v2_', 'appkey_'))}{_rand_alnum(rng, 22)}"
        sec_tok = rng.choice((
            f"{rng.choice(('npm_', 'ghp_', 'tok_prod_', 'pat_live_', 'srv_tok_'))}{_rand_alnum(rng, 24)}",
            f"b64t.{_rand_alnum(rng, 16)}.{_rand_alnum(rng, 14)}",
        ))
        pwd = f"{rng.choice(('DbPass!', 'Vault#', 'RootPass!', 'OpsPwd#'))}{_rand_alnum(rng, 12)}"
        email = f"eng.{rng.randint(10, 99)}@{rng.choice(_TRAIN_V2_DOMAINS)}"
        rsa_pem = f"{rng.choice(('-----BEGIN RSA PRIVATE KEY----- ', '-----BEGIN OPENSSH PRIVATE KEY----- '))}{_rand_alnum(rng, 10)}"

        secret_blocks: list[list[list[tuple[str, tuple[int, int, int], str | None, str | None]]]] = [
            [[("PROD_API_KEY = '", ink, None, None), (api_key, accent, "secret", "API_KEY"), ("'", ink, None, None)]],
            # Multi-line indented token block (teaches value-on-next-line grounding)
            [
                [("AUTH_DEPLOY_TOKEN = (", ink, None, None)],
                [("    '", ink, None, None), (sec_tok, accent, "secret", "SECRET_TOKEN"), ("'", ink, None, None)],
                [(")", ink, None, None)],
            ],
            [[("DB_ROOT_PASSWORD = '", ink, None, None), (pwd, accent, "secret", "PASSWORD"), ("'", ink, None, None)]],
            [[("ONCALL_EMAIL = '", ink, None, None), (email, accent, "secret", "EMAIL"), ("'", ink, None, None)]],
        ]
        if rng.random() < 0.55:
            secret_blocks.append(
                [[("SIGNING_PEM = '", ink, None, None), (rsa_pem, accent, "secret", "PRIVATE_KEY"), ("'", ink, None, None)]]
            )
        blocks.extend(secret_blocks)

    rng.shuffle(blocks)

    code_x = sidebar_w + gutter_w + 18 + rng.randint(0, 14)
    y = 54 + rng.randint(0, 16)
    line_no = 1
    line_gap = rng.randint(10, 15)
    for blk in blocks:
        if y + len(blk) * 28 > height - 36:
            break
        for segs in blk:
            draw.text((sidebar_w + 10, y), f"{line_no:2d}", fill=(145, 152, 166), font=small_font)
            h = _draw_segment_line(draw, code_x, y, segs, font, width, height, vault, secrets, hard_negs)
            y += h + line_gap
            line_no += 1

    return img, secrets, hard_negs, policy_profile


def _render_train_grid_logs(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v2 Template 2: 2-column audit/account grid table with interleaved secrets & hard negatives.

    Uses randomized neutral light-stone or dark-slate themes and frequently renders secrets and
    hard negatives in identical ink colors inside the same column so the model must read field
    semantics instead of relying on table position or color.
    """
    dark_mode = rng.random() < 0.45
    if dark_mode:
        bg = (30, 34, 40)
        card = (38, 43, 50)
        hdr = (48, 54, 64)
        grid = (68, 76, 88)
        ink = (224, 230, 238)
        label_col = (180, 190, 205)
        accent = (232, 188, 108)
    else:
        bg = (242, 244, 246)
        card = (255, 255, 255)
        hdr = (232, 236, 240)
        grid = (204, 210, 218)
        ink = (34, 40, 48)
        label_col = (68, 76, 88)
        accent = (146, 48, 48)

    same_ink = rng.random() < 0.65
    val_secret_col = ink if same_ink else accent
    val_hn_col = ink if same_ink else label_col

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15, 16)), font_path)
    hdr_font = _load_font(15, font_path)

    tx1, ty1, tx2, ty2 = 34, 34, width - 34, height - 34
    col_split = rng.randint(295, 345)
    draw.rectangle([tx1, ty1, tx2, ty2], fill=card, outline=grid, width=2)
    draw.rectangle([tx1, ty1, tx2, ty1 + 42], fill=hdr, outline=grid)
    draw.line([(col_split, ty1), (col_split, ty2)], fill=grid, width=1)
    title_left = rng.choice(("ATTRIBUTE", "KEY NAME", "RECORD FIELD"))
    title_right = rng.choice(("VALUE", "RECORD PAYLOAD", "CURRENT ENTRY"))
    draw.text((tx1 + 18, ty1 + 12), title_left, fill=ink, font=hdr_font)
    draw.text((col_split + 18, ty1 + 12), title_right, fill=ink, font=hdr_font)

    policy_profile = rng.choice(("strict_cua", "document_kyc"))
    is_hn_only = rng.random() < 0.20

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    uuid_v4 = _rand_uuid_v4(rng)
    git_sha = _rand_hex(rng, 40, upper=False)
    mock_k = rng.choice(_TRAIN_V2_MOCK_KEYS)
    ph_doc = rng.choice(_TRAIN_V2_PLACEHOLDERS)
    ver_h = f"pkg-v2.8.{rng.randint(1, 9)}-build.{_rand_hex(rng, 6, upper=False)}"
    pub_u = rng.choice(_TRAIN_V2_PUBLIC_URLS)

    rows: list[tuple[str, list[tuple[str, tuple[int, int, int], str | None, str | None]]]] = [
        ("Request UUID", [(uuid_v4, val_hn_col, "hard_negative", "UUID")]),
        ("Build Release Tag", [(ver_h, val_hn_col, "hard_negative", "VERSION_HASH")]),
        ("Sample Docs Token", [(mock_k, val_hn_col, "hard_negative", "MOCK_KEY")]),
        ("Template Placeholder", [(ph_doc, val_hn_col, "hard_negative", "PLACEHOLDER_DOC")]),
    ]

    if is_hn_only:
        rows.extend([
            ("Git Commit Hash", [(git_sha, val_hn_col, "hard_negative", "GIT_SHA")]),
            ("Public Schema URL", [(pub_u, val_hn_col, "hard_negative", "PUBLIC_URL")]),
            ("Secondary Trace UUID", [(_rand_uuid_v4(rng), val_hn_col, "hard_negative", "UUID")]),
            ("Checksum Digest", [(f"md5:{_rand_hex(rng, 20, upper=False)}", val_hn_col, "hard_negative", "VERSION_HASH")]),
        ])
    else:
        cust_name = rng.choice(_TRAIN_V2_NAMES)
        street = rng.choice(_TRAIN_V2_STREETS)
        email = f"acct.{rng.randint(100, 999)}@{rng.choice(_TRAIN_V2_DOMAINS)}"
        phone = rng.choice((
            f"+1-312-555-{rng.randint(1000, 9999)}",
            f"415.555.{rng.randint(1000, 9999)}",
        ))
        ssn = rng.choice((
            f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
            f"{rng.randint(100, 899)} {rng.randint(10, 99)} {rng.randint(1000, 9999)}",
        ))
        card = rng.choice((
            f"4111-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}",
            f"4532 {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}",
        ))
        inv = f"{rng.choice(('INV-2026-', 'RCPT-2025-'))}{rng.randint(100000, 999999)}"

        secret_pool: list[tuple[str, list[tuple[str, tuple[int, int, int], str | None, str | None]]]] = [
            ("Customer Full Name", [(cust_name, val_secret_col, "secret", "PII_NAME")]),
            ("Registered Email", [(email, val_secret_col, "secret", "EMAIL")]),
            ("Contact Phone", [(phone, val_secret_col, "secret", "PHONE")]),
            ("Primary Card", [(card, val_secret_col, "secret", "CREDIT_CARD")]),
            ("Taxpayer ID (SSN)", [(ssn, val_secret_col, "secret", "SSN")]),
            ("Billing Address", [(street, val_secret_col, "secret", "ADDRESS")]),
            ("Invoice Reference", [(inv, val_secret_col, "secret", "INVOICE_ID")]),
        ]
        if policy_profile == "strict_cua":
            api_k = f"{rng.choice(('sg_live_', 'k_prod_', 'appkey_'))}{_rand_alnum(rng, 22)}"
            secret_pool.append(("Service API Key", [(api_k, val_secret_col, "secret", "API_KEY")]))
        rng.shuffle(secret_pool)
        rows.extend(secret_pool[: rng.randint(4, 5)])

    rng.shuffle(rows)

    row_y = ty1 + 54
    row_step = rng.randint(52, 58)
    for field_name, val_segs in rows:
        if row_y + 34 >= ty2:
            break
        draw.text((tx1 + 18, row_y), field_name, fill=label_col, font=font)
        _draw_segment_line(draw, col_split + 18, row_y, val_segs, font, width, height, vault, secrets, hard_negs)
        draw.line([(tx1, row_y + 38), (tx2, row_y + 38)], fill=grid, width=1)
        row_y += row_step

    return img, secrets, hard_negs, policy_profile


def _render_train_yaml_config(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v2 Template 3: Structured YAML/INI config view (single- or dual-pane) with dense decoys."""
    dark_mode = rng.random() < 0.40
    if dark_mode:
        bg = (24, 28, 32)
        bg_right = (28, 33, 38)
        bar = (34, 40, 46)
        ink = (220, 228, 234)
        key_col = (145, 195, 220)
        muted = (130, 142, 152)
        accent = (238, 178, 112)
        rule = (56, 64, 72)
    else:
        bg = (248, 249, 246)
        bg_right = (243, 245, 242)
        bar = (232, 236, 230)
        ink = (36, 44, 38)
        key_col = (44, 96, 72)
        muted = (102, 112, 104)
        accent = (154, 52, 42)
        rule = (185, 192, 184)

    same_ink = rng.random() < 0.55
    sec_col = ink if same_ink else accent
    hn_col = ink if same_ink else muted

    dual_pane = rng.random() < 0.65
    split_x = rng.randint(605, 650)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15)), font_path)
    hdr_font = _load_font(14, font_path)

    if dual_pane:
        draw.rectangle([split_x, 40, width, height], fill=bg_right)
        draw.line([(split_x, 40), (split_x, height)], fill=rule, width=2)

    draw.rectangle([0, 0, width, 40], fill=bar)
    cfg_title = rng.choice(("config/runtime.yaml", "deploy/service.yml", "ops/profile.yaml"))
    draw.text((22, 12), f"YAML Viewer  |  {cfg_title}", fill=ink, font=hdr_font)
    if dual_pane:
        draw.text((split_x + 20, 12), "Runtime Secrets / Overrides", fill=ink, font=hdr_font)
    draw.line([(0, 40), (width, 40)], fill=rule, width=1)

    policy_profile = rng.choice(("dev_terminal", "strict_cua", "document_kyc"))
    is_hn_only = rng.random() < 0.20

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    meta_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("metadata:", key_col, None, None)],
        [("  trace_uuid: ", key_col, None, None), (_rand_uuid_v4(rng), hn_col, "hard_negative", "UUID")],
        [("  git_commit: ", key_col, None, None), (_rand_hex(rng, 40, upper=False), hn_col, "hard_negative", "GIT_SHA")],
        [("  checksum: ", key_col, None, None), (f"md5:{_rand_hex(rng, 20, upper=False)}", hn_col, "hard_negative", "VERSION_HASH")],
        [("  docs_url: ", key_col, None, None), (rng.choice(_TRAIN_V2_PUBLIC_URLS), hn_col, "hard_negative", "PUBLIC_URL")],
        [("  sample_key: ", key_col, None, None), (rng.choice(_TRAIN_V2_MOCK_KEYS), hn_col, "hard_negative", "MOCK_KEY")],
        [("  placeholder: ", key_col, None, None), (rng.choice(_TRAIN_V2_PLACEHOLDERS), hn_col, "hard_negative", "PLACEHOLDER_DOC")],
    ]

    sec_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = []
    if is_hn_only:
        sec_lines = [
            [("defaults:", key_col, None, None)],
            [("  backup_uuid: ", key_col, None, None), (_rand_uuid_v4(rng), hn_col, "hard_negative", "UUID")],
            [("  release_ref: ", key_col, None, None), (f"rel-1.4.{rng.randint(1, 9)}-g{_rand_hex(rng, 7, upper=False)}", hn_col, "hard_negative", "VERSION_HASH")],
            [("  demo_token: ", key_col, None, None), (rng.choice(_TRAIN_V2_MOCK_KEYS), hn_col, "hard_negative", "MOCK_KEY")],
        ]
    elif policy_profile == "document_kyc":
        sec_lines = [
            [("customer_record:", key_col, None, None)],
            [("  full_name: ", key_col, None, None), (rng.choice(_TRAIN_V2_NAMES), sec_col, "secret", "PII_NAME")],
            [("  email: ", key_col, None, None), (f"kyc.{rng.randint(10, 99)}@{rng.choice(_TRAIN_V2_DOMAINS)}", sec_col, "secret", "EMAIL")],
            [("  ssn: ", key_col, None, None), (f"{rng.randint(100, 899)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}", sec_col, "secret", "SSN")],
            [("  address:", key_col, None, None)],
            [("    ", key_col, None, None), (rng.choice(_TRAIN_V2_STREETS), sec_col, "secret", "ADDRESS")],
            [("  invoice_id: ", key_col, None, None), (f"ORD-2026-{rng.randint(100000, 999999)}", sec_col, "secret", "INVOICE_ID")],
        ]
    else:
        api_k = f"{rng.choice(('sg_live_', 'k_prod_', 'key_v2_', 'appkey_'))}{_rand_alnum(rng, 22)}"
        tok_v = rng.choice((
            f"{rng.choice(('gho_', 'pat_live_', 'srv_tok_'))}{_rand_alnum(rng, 24)}",
            f"b64t.{_rand_alnum(rng, 14)}.{_rand_alnum(rng, 12)}",
        ))
        sec_lines = [
            [("credentials:", key_col, None, None)],
            [("  api_key: ", key_col, None, None), (api_k, sec_col, "secret", "API_KEY")],
            [("  deploy_token:", key_col, None, None)],
            [("    ", key_col, None, None), (tok_v, sec_col, "secret", "SECRET_TOKEN")],
            [("  admin_password: ", key_col, None, None), (f"{rng.choice(('Vault#', 'OpsPwd#'))}{_rand_alnum(rng, 12)}", sec_col, "secret", "PASSWORD")],
            [("  alert_email: ", key_col, None, None), (f"sec.{rng.randint(10, 99)}@{rng.choice(_TRAIN_V2_DOMAINS)}", sec_col, "secret", "EMAIL")],
        ]
        if policy_profile == "strict_cua" and rng.random() < 0.55:
            sec_lines.append(
                [("  bot_secret: ", key_col, None, None), (f"bot_tok_{_rand_alnum(rng, 20)}", sec_col, "secret", "CHAT_SECRET")]
            )

    if dual_pane:
        # Place secrets & hard negatives across BOTH left and right panes (randomized sides!)
        if rng.random() < 0.50:
            left_lines, right_lines = meta_lines[:5] + sec_lines[:3], meta_lines[5:] + sec_lines[3:]
        else:
            left_lines, right_lines = sec_lines[:4] + meta_lines[:3], sec_lines[4:] + meta_lines[3:]

        y_l = 60 + rng.randint(0, 18)
        for segs in left_lines:
            if y_l + 28 > height - 28:
                break
            h = _draw_segment_line(draw, 22 + rng.randint(0, 12), y_l, segs, font, width, height, vault, secrets, hard_negs)
            y_l += h + rng.randint(14, 20)

        y_r = 60 + rng.randint(0, 18)
        for segs in right_lines:
            if y_r + 28 > height - 28:
                break
            h = _draw_segment_line(draw, split_x + 18 + rng.randint(0, 12), y_r, segs, font, width, height, vault, secrets, hard_negs)
            y_r += h + rng.randint(14, 20)
    else:
        lines = (sec_lines + meta_lines) if rng.random() < 0.50 else (meta_lines + sec_lines)
        x_start = 28 + rng.randint(0, 28)
        y = 60 + rng.randint(0, 18)
        line_gap = rng.randint(14, 20)
        for segs in lines:
            if y + 30 > height - 28:
                break
            h = _draw_segment_line(draw, x_start, y, segs, font, width, height, vault, secrets, hard_negs)
            y += h + line_gap

    return img, secrets, hard_negs, policy_profile


# ---------------------------------------------------------------------------
# OOD VALIDATION SPLIT TEMPLATES (strictly disjoint palettes, layouts,
# secret formats, domains, UUIDv7, uppercase git SHAs, unseen mock docs)
# ---------------------------------------------------------------------------

_OOD_NAMES = (
    "Elena Rostova",
    "Marcus Vance",
    "Priya Nair",
    "Devon Brooks",
    "Sora Takahashi",
    "Camille Laurent",
)
_OOD_STREETS = (
    "742 Evergreen Terrace, Apt 4B, Seattle, WA 98101",
    "1805 Market Street, Suite 900, Denver, CO 80202",
    "419 Beacon Hill Rd, Unit 12, Boston, MA 02108",
    "920 Congress Ave, Floor 6, Austin, TX 78701",
)
_OOD_DEVTOOLS_DOCS = (
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers",
    "https://datatracker.ietf.org/doc/html/rfc9110",
)
_OOD_BANK_URLS = (
    "https://status.meridianbank.example.org/disclosures",
    "https://help.veridian-trust.example.net/wire-faq",
)
_OOD_MOCK_SNIPPETS = (
    "whsec_demo_sandbox_not_secret_9999",
    "EXAMPLE_JWT_DO_NOT_REDACT_0000",
    "<INSERT_PROD_SECRET_HERE>",
    "SAMPLE_ROUTING_000000000",
)


def _render_ood_light_devtools(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """OOD Template 1: Light-mode terminal + Browser DevTools Network Headers split pane."""
    # Solarized-light / crisp daylight inspector palette (disjoint from dark train terminals)
    bg_left = (253, 246, 227)
    bg_right = (242, 247, 252)
    tab_bar = (232, 238, 246)
    border = (196, 208, 222)

    img = Image.new("RGB", (width, height), bg_left)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15, 16)), font_path)
    small_font = _load_font(14, font_path)

    split_x = rng.randint(580, 640)
    # Right DevTools pane & top browser/inspector tab bar
    draw.rectangle([split_x, 0, width, height], fill=bg_right)
    draw.rectangle([0, 0, width, 42], fill=tab_bar)
    draw.line([(0, 42), (width, 42)], fill=border, width=2)
    draw.line([(split_x, 42), (split_x, height)], fill=border, width=2)

    # Tabs
    draw.rectangle([16, 8, 260, 42], fill=bg_left, outline=border)
    draw.text((28, 15), "LightTerm: curl -v /v2/auth", fill=(45, 58, 72), font=small_font)
    draw.rectangle([split_x + 14, 8, split_x + 290, 42], fill=bg_right, outline=border)
    draw.text((split_x + 26, 15), "DevTools > Network > Headers", fill=(28, 62, 110), font=small_font)

    # Unseen secret formats (Google AIza, GitLab glpat, JWT Bearer, AWS AKIA)
    google_key = f"AIzaSy{_rand_alnum(rng, 26)}"
    gitlab_pat = f"glpat-{_rand_alnum(rng, 20)}"
    jwt_tok = f"eyJhbGciOiJIUzI1NiJ9.{_rand_alnum(rng, 18)}.{_rand_alnum(rng, 14)}"
    aws_key = f"AKIA{_rand_upper_alnum(rng, 16)}"

    # Unseen hard negatives (UUIDv7, uppercase git rev, MDN URL, angle-bracket doc placeholder)
    uuid_v7 = _rand_uuid_v7(rng)
    upper_sha = _rand_hex(rng, 40, upper=True)
    mdn_url = rng.choice(_OOD_DEVTOOLS_DOCS)
    doc_placeholder = "<INSERT_PROD_SECRET_HERE>"
    build_hash = f"sha256:{_rand_hex(rng, 24, upper=False)}"

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    ink = (38, 50, 56)
    slate = (96, 114, 132)
    teal = (12, 112, 117)
    violet = (106, 38, 156)

    left_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("PS> curl -i https://api.meridian.internal/v2/auth", teal, None, None)],
        [
            ("Spec: ", slate, None, None),
            (mdn_url, slate, "hard_negative", "PUBLIC_URL"),
        ],
        [
            ("X-Trace-UUIDv7: ", slate, None, None),
            (uuid_v7, teal, "hard_negative", "UUID"),
        ],
        [
            ("X-Git-Rev: ", slate, None, None),
            (upper_sha, slate, "hard_negative", "GIT_SHA"),
        ],
        [
            ("MAPS_API_KEY=", ink, None, None),
            (google_key, violet, "secret", "API_KEY"),
        ],
        [
            ("GITLAB_RUNNER_PAT=", ink, None, None),
            (gitlab_pat, violet, "secret", "SECRET_TOKEN"),
        ],
        [
            ("# Template value: ", slate, None, None),
            (doc_placeholder, slate, "hard_negative", "PLACEHOLDER_DOC"),
        ],
    ]

    right_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("Request Headers (200 OK)", teal, None, None)],
        [
            ("ETag-Digest: ", slate, None, None),
            (build_hash, slate, "hard_negative", "VERSION_HASH"),
        ],
        [
            ("Authorization: Bearer", ink, None, None),
        ],
        [
            ("  ", ink, None, None),
            (jwt_tok, violet, "secret", "SECRET_TOKEN"),
        ],
        [
            ("X-AWS-Access-Id: ", ink, None, None),
            (aws_key, violet, "secret", "API_KEY"),
        ],
    ]

    y = 66 + rng.randint(0, 26)
    for segs in left_lines:
        h = _draw_segment_line(draw, 22 + rng.randint(0, 14), y, segs, font, width, height, vault, secrets, hard_negs)
        y += h + rng.randint(15, 22)

    y_r = 68 + rng.randint(0, 30)
    for segs in right_lines:
        h = _draw_segment_line(
            draw, split_x + 20 + rng.randint(0, 14), y_r, segs, font, width, height, vault, secrets, hard_negs
        )
        y_r += h + rng.randint(18, 26)

    return img, secrets, hard_negs, "dev_terminal"


def _render_ood_billing_table(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """OOD Template 2: Stripe-like SaaS Billing & Webhook Dashboard Table."""
    bg = (238, 242, 255)
    rail_bg = (30, 41, 82)
    card_bg = (255, 255, 255)
    grid_line = (206, 214, 236)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15, 16)), font_path)
    hdr_font = _load_font(15, font_path)

    # Top Indigo Navigation Banner (horizontal top nav instead of chat sidebar)
    draw.rectangle([0, 0, width, 54], fill=rail_bg)
    draw.text((28, 17), "MERIDIAN PAY  |  Billing Table & Webhook Endpoints", fill=(238, 244, 255), font=hdr_font)

    # KPI Summary Strip
    kpi_y = 74
    for idx, title in enumerate(("Active MRR: $148,200", "Settlement: T+1", "Mode: Production")):
        bx1 = 28 + idx * 410
        draw.rectangle([bx1, kpi_y, bx1 + 388, kpi_y + 44], fill=card_bg, outline=grid_line)
        draw.text((bx1 + 16, kpi_y + 13), title, fill=(44, 58, 96), font=font)

    # Main Table Container
    tx1, ty1, tx2, ty2 = 28, 138, width - 28, height - 34
    draw.rectangle([tx1, ty1, tx2, ty2], fill=card_bg, outline=grid_line, width=2)
    draw.rectangle([tx1, ty1, tx2, ty1 + 40], fill=(224, 231, 255), outline=grid_line)
    col_split = rng.randint(310, 360)
    draw.line([(col_split, ty1), (col_split, ty2)], fill=grid_line, width=1)
    draw.text((tx1 + 18, ty1 + 11), "FIELD / RESOURCE", fill=(30, 41, 82), font=hdr_font)
    draw.text((col_split + 20, ty1 + 11), "LIVE VALUE / METADATA", fill=(30, 41, 82), font=hdr_font)

    # Unseen secret formats (whsec_, Mastercard spaced, +tag org email, US parens phone, PII_NAME)
    whsec = f"whsec_{_rand_alnum(rng, 28)}"
    mc_card = f"5500 {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"
    email = f"finance.ops+{rng.randint(10, 99)}@meridian-cloud.org"
    phone = f"(212) 555-{rng.randint(1000, 9999)}"
    cust_name = rng.choice(_OOD_NAMES)

    # Unseen hard negatives
    event_uuid7 = _rand_uuid_v7(rng)
    sandbox_whsec = "whsec_demo_sandbox_not_secret_9999"
    api_ver = f"v2026.04.{rng.randint(1, 9)}-rc2+build.{_rand_hex(rng, 6)}"

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    ink = (30, 41, 59)
    muted = (98, 110, 136)
    indigo = (67, 56, 202)

    rows: list[tuple[str, list[tuple[str, tuple[int, int, int], str | None, str | None]]]] = [
        ("Event UUIDv7", [(event_uuid7, muted, "hard_negative", "UUID")]),
        ("SDK Release Tag", [(api_ver, muted, "hard_negative", "VERSION_HASH")]),
        ("Docs Sandbox Sample", [(sandbox_whsec, muted, "hard_negative", "MOCK_KEY")]),
        ("Primary Cardholder", [(cust_name, indigo, "secret", "PII_NAME")]),
        ("Webhook Signing Secret", [(whsec, indigo, "secret", "API_KEY")]),
        ("Mastercard Primary", [(mc_card, indigo, "secret", "CREDIT_CARD")]),
        ("Treasury Contact", [(email, indigo, "secret", "EMAIL")]),
        ("Direct Desk Phone", [(phone, indigo, "secret", "PHONE")]),
    ]
    # Keep metadata rows shuffled separately or all rows lightly permuted
    rng.shuffle(rows)

    row_y = ty1 + 52
    row_step = rng.randint(52, 58)
    for field_name, val_segs in rows:
        if row_y + 30 >= ty2:
            break
        draw.text((tx1 + 18, row_y), field_name, fill=ink, font=font)
        _draw_segment_line(draw, col_split + 20, row_y, val_segs, font, width, height, vault, secrets, hard_negs)
        draw.line([(tx1, row_y + 36), (tx2, row_y + 36)], fill=(232, 236, 248), width=1)
        row_y += row_step

    return img, secrets, hard_negs, "strict_cua"


def _render_ood_bank_statement(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """OOD Template 3: Multi-column warm-ivory PDF Bank & Wire Statement."""
    paper = (252, 249, 240)
    band = (24, 78, 58)
    box_bg = (245, 241, 228)
    rule = (198, 192, 174)

    img = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15, 16)), font_path)
    title_font = _load_font(17, font_path)

    # Top bank header band
    draw.rectangle([36, 28, width - 36, 86], fill=band)
    draw.text((58, 46), "VERIDIAN TRUST BANK  —  QUARTERLY WIRE & ACCOUNT STATEMENT", fill=(246, 244, 234), font=title_font)

    # Two-column metadata boxes
    mid_x = width // 2 + rng.randint(-20, 20)
    draw.rectangle([36, 104, mid_x - 12, 396], fill=box_bg, outline=rule)
    draw.rectangle([mid_x + 12, 104, width - 36, 396], fill=box_bg, outline=rule)

    # Bottom ledger band
    draw.rectangle([36, 418, width - 36, height - 32], fill=(255, 253, 247), outline=rule)
    draw.text((56, 434), "SETTLEMENT & COMPLIANCE FOOTNOTES", fill=band, font=font)
    draw.line([(56, 464), (width - 56, 464)], fill=rule, width=1)

    # Unseen secret formats: PII_NAME, ADDRESS, space-separated SSN, STMT/WIRE ID, Amex card
    holder = rng.choice(_OOD_NAMES)
    address = rng.choice(_OOD_STREETS)
    ssn_spaced = f"{rng.randint(100, 899)} {rng.randint(10, 99)} {rng.randint(1000, 9999)}"
    stmt_id = f"{rng.choice(('STMT-Q4-', 'WIRE-2026-'))}{rng.randint(100000, 999999)}"
    amex = f"3782 {rng.randint(100000, 999999)} {rng.randint(10000, 99999)}"

    # Unseen hard negatives: UUIDv7, SAMPLE_ROUTING placeholder, bank disclosure URL
    doc_uuid7 = _rand_uuid_v7(rng)
    sample_routing = "SAMPLE_ROUTING_000000000"
    disclosure_url = rng.choice(_OOD_BANK_URLS)

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    ink = (34, 40, 36)
    muted = (102, 108, 98)
    burgundy = (138, 44, 62)

    left_col: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("ACCOUNT HOLDER DETAILS", band, None, None)],
        [
            ("Beneficiary: ", ink, None, None),
            (holder, burgundy, "secret", "PII_NAME"),
        ],
        [
            ("Tax ID (SSN): ", ink, None, None),
            (ssn_spaced, burgundy, "secret", "SSN"),
        ],
        [
            ("Mailing Address:", ink, None, None),
        ],
        [
            (address, burgundy, "secret", "ADDRESS"),
        ],
    ]

    right_col: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("STATEMENT METADATA", band, None, None)],
        [
            ("Document UUIDv7: ", muted, None, None),
            (doc_uuid7, muted, "hard_negative", "UUID"),
        ],
        [
            ("Statement Ref: ", ink, None, None),
            (stmt_id, burgundy, "secret", "INVOICE_ID"),
        ],
        [
            ("Corporate Amex: ", ink, None, None),
            (amex, burgundy, "secret", "CREDIT_CARD"),
        ],
        [
            ("Demo Routing Note: ", muted, None, None),
            (sample_routing, muted, "hard_negative", "PLACEHOLDER_DOC"),
        ],
    ]

    y_l = 124 + rng.randint(0, 14)
    for segs in left_col:
        h = _draw_segment_line(draw, 54, y_l, segs, font, width, height, vault, secrets, hard_negs)
        y_l += h + 22

    y_r = 124 + rng.randint(0, 14)
    for segs in right_col:
        h = _draw_segment_line(draw, mid_x + 30, y_r, segs, font, width, height, vault, secrets, hard_negs)
        y_r += h + 22

    footer_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [
            ("Public Regulatory Disclosures: ", muted, None, None),
            (disclosure_url, muted, "hard_negative", "PUBLIC_URL"),
        ],
        [("All figures verified against ledger close 2026-11-30 23:59 UTC.", muted, None, None)],
    ]
    y_f = 486 + rng.randint(0, 18)
    for segs in footer_lines:
        h = _draw_segment_line(draw, 56, y_f, segs, font, width, height, vault, secrets, hard_negs)
        y_f += h + 20

    return img, secrets, hard_negs, "document_kyc"

def _render_ood_support_console(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """OOD Template 4: Light-mode Support Ticket Thread (left) + JSON Debug Console (right)."""
    bg_ticket = (244, 249, 246)
    bg_json = (246, 244, 252)
    header_bg = (52, 78, 92)
    divider = (192, 206, 202)

    img = Image.new("RGB", (width, height), bg_ticket)
    draw = ImageDraw.Draw(img)
    font = _load_font(rng.choice((14, 15, 16)), font_path)
    hdr_font = _load_font(15, font_path)

    split_x = rng.randint(600, 655)
    draw.rectangle([split_x, 0, width, height], fill=bg_json)
    draw.rectangle([0, 0, width, 46], fill=header_bg)
    draw.line([(split_x, 46), (split_x, height)], fill=divider, width=2)
    draw.text((24, 14), f"Helios Desk — Ticket #HD-{rng.randint(4000, 9999)}", fill=(242, 248, 250), font=hdr_font)
    draw.text((split_x + 22, 14), "Live Webhook JSON Payload", fill=(242, 248, 250), font=hdr_font)

    # Unseen secret formats: xoxp-, hf_, helios-systems.net email, TmpPass@, PEM private key snippet
    slack_user_tok = f"xoxp-{rng.randint(1000, 9999)}-{_rand_alnum(rng, 20)}"
    hf_tok = f"hf_{_rand_alnum(rng, 26)}"
    support_email = f"ops.lead.{rng.randint(10, 99)}@helios-systems.net"
    tmp_pass = f"TmpPass@{_rand_alnum(rng, 10)}"
    pem_line = f"-----BEGIN EC PRIVATE KEY----- {_rand_alnum(rng, 12)}"

    # Unseen hard negatives: uppercase git SHA, UUIDv7, EXAMPLE_JWT mock, sha256 digest
    upper_sha = _rand_hex(rng, 40, upper=True)
    req_uuid7 = _rand_uuid_v7(rng)
    mock_jwt = "EXAMPLE_JWT_DO_NOT_REDACT_0000"
    digest = f"sha256:{_rand_hex(rng, 20, upper=False)}"

    vault = PlaceholderVault()
    secrets: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    ink = (32, 46, 42)
    muted = (98, 112, 108)
    rust = (162, 62, 28)
    plum = (118, 34, 128)

    left_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("Escalation Note — Tier 3 Support", (28, 92, 74), None, None)],
        [
            ("Deployed rev: ", muted, None, None),
            (upper_sha, muted, "hard_negative", "GIT_SHA"),
        ],
        [
            ("Ticket UUIDv7: ", muted, None, None),
            (req_uuid7, muted, "hard_negative", "UUID"),
        ],
        [
            ("Reply to owner: ", ink, None, None),
            (support_email, rust, "secret", "EMAIL"),
        ],
        [
            ("Slack user token: ", ink, None, None),
            (slack_user_tok, rust, "secret", "CHAT_SECRET"),
        ],
        [
            ("Temp console pass: ", ink, None, None),
            (tmp_pass, rust, "secret", "PASSWORD"),
        ],
    ]

    right_lines: list[list[tuple[str, tuple[int, int, int], str | None, str | None]]] = [
        [("{", ink, None, None)],
        [
            ('  "payload_digest": "', muted, None, None),
            (digest, muted, "hard_negative", "VERSION_HASH"),
            ('",', muted, None, None),
        ],
        [
            ('  "doc_sample": "', muted, None, None),
            (mock_jwt, muted, "hard_negative", "MOCK_KEY"),
            ('",', muted, None, None),
        ],
        [
            ('  "hf_token": "', ink, None, None),
            (hf_tok, plum, "secret", "API_KEY"),
            ('",', ink, None, None),
        ],
        [
            ('  "signing_pem": "', ink, None, None),
            (pem_line, plum, "secret", "PRIVATE_KEY"),
            ('"', ink, None, None),
        ],
        [("}", ink, None, None)],
    ]

    y_l = 70 + rng.randint(0, 24)
    for segs in left_lines:
        h = _draw_segment_line(draw, 22 + rng.randint(0, 14), y_l, segs, font, width, height, vault, secrets, hard_negs)
        y_l += h + rng.randint(18, 25)

    y_r = 74 + rng.randint(0, 28)
    for segs in right_lines:
        h = _draw_segment_line(
            draw, split_x + 20 + rng.randint(0, 14), y_r, segs, font, width, height, vault, secrets, hard_negs
        )
        y_r += h + rng.randint(16, 23)

    return img, secrets, hard_negs, "strict_cua"


# ---------------------------------------------------------------------------
# TRAIN V3 GENERALIST DESKTOP PRIVACY TEMPLATES
# (100% synthetic, strictly disjoint from OOD_VAL and any third-party corpora)
# ---------------------------------------------------------------------------

_V3_FONT_FAMILIES: tuple[tuple[str, str, str], ...] = (
    (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\consola.ttf"),
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\cour.ttf"),
    (r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\calibrib.ttf", r"C:\Windows\Fonts\consola.ttf"),
    (r"C:\Windows\Fonts\verdana.ttf", r"C:\Windows\Fonts\verdanab.ttf", r"C:\Windows\Fonts\consola.ttf"),
    (r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\tahomabd.ttf", r"C:\Windows\Fonts\cour.ttf"),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ),
)

_V3_AVAILABLE_FONT_FAMILIES: list[tuple[str | None, str | None, str | None]] | None = None


def _pick_v3_fonts(
    rng: random.Random,
    base_size: int,
    font_path: str | None = None,
) -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    """Return (ui_reg, ui_bold, ui_small, mono) fonts with realistic desktop diversity."""
    global _V3_AVAILABLE_FONT_FAMILIES
    if font_path:
        reg = _load_font(base_size, font_path)
        bold = _load_font(base_size, font_path)
        small = _load_font(max(11, base_size - 2), font_path)
        mono = _load_font(max(12, base_size - 1), font_path)
        return reg, bold, small, mono

    if _V3_AVAILABLE_FONT_FAMILIES is None:
        avail: list[tuple[str | None, str | None, str | None]] = []
        for r_p, b_p, m_p in _V3_FONT_FAMILIES:
            if Path(r_p).exists():
                avail.append(
                    (
                        r_p,
                        b_p if Path(b_p).exists() else r_p,
                        m_p if Path(m_p).exists() else r_p,
                    )
                )
        if not avail:
            avail.append((None, None, None))
        _V3_AVAILABLE_FONT_FAMILIES = avail

    r_p, b_p, m_p = rng.choice(_V3_AVAILABLE_FONT_FAMILIES)
    reg = _load_font(base_size, r_p)
    bold = _load_font(base_size, b_p)
    small = _load_font(max(11, base_size - 2), r_p)
    mono = _load_font(max(12, base_size - 1), m_p)
    return reg, bold, small, mono


_V3_FIRST_NAMES: tuple[str, ...] = (
    "Ananya", "Tomasz", "Mei", "Daniel", "Sofia", "Rohan", "Hannah", "Carlos",
    "Nadia", "Kenji", "Rachel", "Omar", "Chloe", "Vikram", "Julia", "Mateo",
    "Leila", "Samuel", "Yuki", "Fatima", "Benjamin", "Ingrid", "Arjun", "Claire",
    "Diego", "Amara", "Lukas", "Zara", "Patrick", "Noor", "Gavin", "Keiko",
    "Tariq", "Beatriz", "Nathan", "Sonia", "Kieran", "Mina", "Victor", "Amina",
    "Trevor", "Linnea", "Deepak", "Audrey", "Rafael", "Huda", "Simon", "Eunji",
    "Gabriel", "Farah", "Martin", "Katarina", "Sanjay", "Valerie", "Henrik", "Salma",
    "Derek", "Haruka", "Adrian", "Neha", "Philip", "Bianca", "Ibrahim", "Esther",
)

_V3_LAST_NAMES: tuple[str, ...] = (
    "Iyer", "Kowalski", "Wu", "Okafor", "Lindqvist", "Deshmukh", "Bauer", "Mendoza",
    "Alvarez", "Watanabe", "Goldstein", "Hassan", "Beaumont", "Kulkarni", "Novak", "Castillo",
    "Farouk", "Olsen", "Sato", "Mansour", "Whitaker", "Sorensen", "Subramanian", "Delacroix",
    "Rojas", "Mensah", "Richter", "Haddad", "Gallagher", "Siddiqui", "Pritchard", "Morita",
    "Qureshi", "Ferreira", "Callahan", "Kapoor", "Donnelly", "Bae", "Petrov", "Diallo",
    "Morrison", "Bergstrom", "Menon", "Fletcher", "Silva", "Khoury", "Houghton", "Cho",
    "Moreau", "Darwish", "Keller", "Horvat", "Joshi", "Chambers", "Vestergaard", "Nasser",
    "Hawkins", "Fujimoto", "Rossi", "Bhatia", "Sutton", "Conti", "Yusuf", "Zimmerman",
)

_V3_PRIVATE_ORGS: tuple[tuple[str, str, str], ...] = (
    ("Kestrel Bio", "kestrel-bio", "kestrelbio.co"),
    ("Redwood Analytics", "redwood-analytics", "redwoodanalytics.io"),
    ("Harborline Health", "harborline", "harborline.health"),
    ("Solstice Robotics", "solstice-robotics", "solsticerobotics.dev"),
    ("Copperleaf Systems", "copperleaf", "copperleafsys.com"),
    ("Linden Financial", "linden-fin", "lindenfin.com"),
    ("Nautilus Freight", "nautilus-freight", "nautilusfreight.io"),
    ("Bramble Media", "bramble-media", "bramblemedia.co"),
    ("StrataGrid Energy", "stratagrid", "stratagrid.energy"),
    ("Alderwood Ventures", "alderwood", "alderwoodvc.com"),
    ("Cinderblock Labs", "cinderblock", "cinderblocklabs.io"),
    ("Pinecrest Logistics", "pinecrest", "pinecrestlog.com"),
    ("Quarry Data", "quarry-data", "quarrydata.io"),
    ("Fieldstone Cloud", "fieldstone", "fieldstonecloud.net"),
    ("Bluefin Therapeutics", "bluefin-tx", "bluefintx.com"),
    ("Wren Security", "wren-sec", "wrensec.io"),
    ("Ironwood Robotics", "ironwood", "ironwoodmfg.com"),
    ("Tidewater Shipping", "tidewater", "tidewatership.co"),
    ("Oakridge Advisory", "oakridge", "oakridgeadv.com"),
    ("Sandstone AI", "sandstone-ai", "sandstoneai.dev"),
    ("Clearwater Diagnostics", "clearwater-dx", "clearwaterdx.org"),
    ("Foxglove Retail", "foxglove", "foxgloveretail.com"),
    ("Briarwood Capital", "briarwood", "briarwoodcap.com"),
    ("Riverbend Telecom", "riverbend", "riverbendtel.net"),
)

_V3_STREETS: tuple[str, ...] = (
    "410 Cedar Ave, Suite 300, Minneapolis, MN 55401",
    "225 Birch Lane, Apt 7C, Raleigh, NC 27601",
    "680 Walnut Street, Floor 4, Philadelphia, PA 19106",
    "1450 Alder Way, Unit 210, Salt Lake City, UT 84101",
    "832 Willow Creek Rd, Madison, WI 53703",
    "590 Chestnut Blvd, Columbus, OH 43215",
    "318 Sycamore Ct, Nashville, TN 37201",
    "1120 Laurel Ave, Pittsburgh, PA 15222",
)

_V3_PUBLIC_URLS: tuple[str, ...] = (
    "https://docs.python.org/3/library/asyncio.html",
    "https://react.dev/reference/react/useEffect",
    "https://kubernetes.io/docs/concepts/workloads/pods/",
    "https://pytorch.org/docs/stable/tensors.html",
    "https://docs.docker.com/compose/compose-file/",
    "https://en.wikipedia.org/wiki/Transport_Layer_Security",
    "https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html",
    "https://github.com/python/cpython",
    "https://github.com/pytorch/pytorch",
    "https://github.com/kubernetes/kubernetes",
    "https://github.com/microsoft/vscode",
    "https://docs.example.com/sdk-setup",
)

_V3_PUBLIC_OSS_REPOS: tuple[str, ...] = (
    "python/cpython",
    "pytorch/pytorch",
    "kubernetes/kubernetes",
    "microsoft/vscode",
    "rust-lang/rust",
    "facebook/react",
)

_V3_PRIVATE_REPO_NAMES: tuple[str, ...] = (
    "billing-core",
    "infra-terraform",
    "customer-portal",
    "data-pipeline",
    "auth-service",
    "mobile-client",
    "ml-inference",
    "firmware-v3",
    "ledger-engine",
    "clinical-api",
)

_V3_CHANNEL_PREFIXES: tuple[str, ...] = (
    "eng-oncall",
    "sec-triage",
    "infra-alerts",
    "ops-billing",
    "exec-hiring",
    "proj-launch",
    "team-platform",
    "release-warroom",
)

_V3_BOT_NAMES: tuple[str, ...] = (
    "GitHub Actions",
    "CI Pipeline Bot",
    "Release Monitor",
    "Build Notifier",
    "Status Digest",
)


def _v3_sample_person(rng: random.Random) -> tuple[str, str, str]:
    """Return (full_name, first_name, email_slug)."""
    first = rng.choice(_V3_FIRST_NAMES)
    last = rng.choice(_V3_LAST_NAMES)
    return f"{first} {last}", first, f"{first.lower()}.{last.lower()}"


def _v3_sample_people(rng: random.Random, count: int) -> list[tuple[str, str, str]]:
    """Sample `count` distinct people with distinct first names (avoids ambiguity)."""
    firsts = rng.sample(_V3_FIRST_NAMES, count)
    lasts = rng.sample(_V3_LAST_NAMES, count)
    return [(f"{f} {l}", f, f"{f.lower()}.{l.lower()}") for f, l in zip(firsts, lasts)]


def _v3_private_url(rng: random.Random, slug: str, domain: str) -> str:
    kind = rng.randint(0, 5)
    num = rng.randint(104, 984)
    if kind == 0:
        return f"https://internal.{domain}/dash/q{rng.randint(1, 4)}-forecast"
    if kind == 1:
        return f"https://{slug}.atlassian.net/browse/ENG-{num}"
    if kind == 2:
        return f"https://app.{domain}/tenants/{slug}/billing"
    if kind == 3:
        return f"https://linear.app/{slug}/issue/CORE-{num}"
    if kind == 4:
        return f"https://docs.google.com/document/d/1{_rand_alnum(rng, 14)}/edit"
    return f"https://www.notion.so/{slug}/Roadmap-2026-{_rand_hex(rng, 6)}"


def _v3_private_channel(rng: random.Random, slug: str) -> str:
    if rng.random() < 0.45:
        return f"#{rng.choice(('deal', 'customer', 'proj', 'team'))}-{slug}"
    return f"#{rng.choice(_V3_CHANNEL_PREFIXES)}"


def _v3_private_repo(rng: random.Random, slug: str) -> str:
    return f"{slug}/{rng.choice(_V3_PRIVATE_REPO_NAMES)}"


def _v3_phone(rng: random.Random) -> str:
    area = rng.choice(("206", "312", "415", "503", "617", "720", "858"))
    b = rng.randint(1000, 9999)
    return rng.choice((f"+1-{area}-555-{b}", f"({area}) 555-{b}", f"{area}.555.{b}"))


def _v3_secret_token(rng: random.Random) -> tuple[str, str]:
    choice = rng.randint(0, 3)
    if choice == 0:
        return f"{rng.choice(('sk_live_', 'sg_live_', 'k_prod_', 'appkey_'))}{_rand_alnum(rng, 22)}", "API_KEY"
    if choice == 1:
        return f"{rng.choice(('ghp_', 'pat_live_', 'tok_prod_', 'npm_'))}{_rand_alnum(rng, 24)}", "SECRET_TOKEN"
    if choice == 2:
        return f"{rng.choice(('sess_live_', 'bot_tok_', 'tok_live_'))}{_rand_alnum(rng, 20)}", "CHAT_SECRET"
    return f"{rng.choice(('Vault#', 'OpsPwd#', 'DbPass!', 'RootPass!'))}{_rand_alnum(rng, 11)}", "PASSWORD"


def _draw_rich_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    segments: Sequence[tuple[Any, ...]],
    default_font: ImageFont.ImageFont,
    width: int,
    height: int,
    max_x: int,
    allowed_labels: frozenset[str],
    secrets_raw: list[dict[str, Any]],
    hard_negs_out: list[dict[str, Any]],
) -> int:
    """Draw multi-font segments with pane clipping and policy-conditioned box recording.

    Each segment is (text, color, kind, label) or (text, color, kind, label, font_override).
    """
    cursor_x = float(x)
    max_h = 16
    for seg in segments:
        text = str(seg[0])
        color = seg[1]
        kind = seg[2]
        label = seg[3]
        seg_font = seg[4] if len(seg) > 4 and seg[4] is not None else default_font
        if not text:
            continue

        adv_w = float(draw.textlength(text, font=seg_font))
        if cursor_x + adv_w > float(max_x):
            break

        bbox = draw.textbbox((cursor_x, float(y)), text, font=seg_font)
        if bbox[2] >= float(width - 4) or bbox[3] >= float(height - 4):
            break

        draw.text((cursor_x, float(y)), text, fill=color, font=seg_font)
        seg_h = max(14.0, bbox[3] - bbox[1])
        max_h = max(max_h, int(seg_h))

        if kind == "secret" and label is not None and label in allowed_labels:
            norm = _pixel_to_norm(bbox, width, height, pad_px=2)
            if norm[2] < 992.0 and norm[3] < 992.0:
                secrets_raw.append(
                    {
                        "bbox_2d": norm,
                        "label": label,
                        "value": text,
                    }
                )
        elif kind == "hard_negative" and label is not None:
            norm = _pixel_to_norm(bbox, width, height, pad_px=2)
            if norm[2] < 992.0 and norm[3] < 992.0:
                hard_negs_out.append(
                    {
                        "bbox_2d": norm,
                        "category": label,
                        "value": text,
                    }
                )

        cursor_x += adv_w
    return max_h


def _finalize_v3_secrets(secrets_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort secrets in top-to-bottom, left-to-right reading order and assign vault placeholders."""
    ordered = sorted(
        secrets_raw,
        key=lambda s: (round(s["bbox_2d"][1] / 12.0), s["bbox_2d"][0], s["bbox_2d"][1]),
    )
    vault = PlaceholderVault()
    out: list[dict[str, Any]] = []
    seen: set[tuple[tuple[float, ...], str]] = set()
    for item in ordered:
        key = (tuple(item["bbox_2d"]), item["label"])
        if key in seen:
            continue
        seen.add(key)
        placeholder = vault.register(item["label"], item["value"])
        out.append(
            {
                "bbox_2d": item["bbox_2d"],
                "label": item["label"],
                "placeholder": placeholder,
                "value": item["value"],
            }
        )
    return out


def _draw_browser_chrome(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    dark: bool,
    tabs: Sequence[tuple[str, str | None, str | None]],
    url_text: str,
    url_kind: str | None,
    url_label: str | None,
    ui_small: ImageFont.ImageFont,
    mono_font: ImageFont.ImageFont,
    allowed_labels: frozenset[str],
    secrets_raw: list[dict[str, Any]],
    hard_negs_out: list[dict[str, Any]],
) -> int:
    """Draw a realistic browser tab strip + URL address bar and return bottom y coordinate."""
    tab_bar_bg = (32, 35, 42) if dark else (222, 227, 235)
    addr_bar_bg = (42, 46, 54) if dark else (245, 247, 250)
    active_tab_bg = addr_bar_bg
    inactive_tab_bg = (36, 40, 48) if dark else (210, 216, 226)
    url_box_bg = (26, 29, 36) if dark else (255, 255, 255)
    border = (62, 68, 80) if dark else (194, 202, 214)
    fg = (224, 230, 238) if dark else (38, 44, 54)
    muted = (148, 158, 174) if dark else (102, 112, 128)

    tab_h = 34
    addr_h = 38
    draw.rectangle([0, 0, width, tab_h], fill=tab_bar_bg)
    draw.ellipse([12, 11, 22, 21], fill=(235, 92, 84))
    draw.ellipse([28, 11, 38, 21], fill=(242, 192, 72))
    draw.ellipse([44, 11, 54, 21], fill=(92, 202, 110))

    tx = 72
    tab_w = min(245, max(175, (width - 110) // max(3, len(tabs))))
    for idx, (prefix, span_text, span_label) in enumerate(tabs):
        bg = active_tab_bg if idx == 0 else inactive_tab_bg
        draw.rectangle([tx, 5, tx + tab_w - 6, tab_h], fill=bg, outline=border)
        segs: list[tuple[Any, ...]] = [(prefix, fg if idx == 0 else muted, None, None, ui_small)]
        if span_text:
            segs.append((span_text, fg if idx == 0 else muted, "secret" if span_label else None, span_label, ui_small))
        _draw_rich_line(
            draw, tx + 10, 10, segs, ui_small, width, height, tx + tab_w - 14,
            allowed_labels, secrets_raw, hard_negs_out,
        )
        tx += tab_w

    # Address bar
    draw.rectangle([0, tab_h, width, tab_h + addr_h], fill=addr_bar_bg)
    draw.text((16, tab_h + 10), "<  >  R", fill=muted, font=ui_small)
    url_x1, url_x2 = 88, width - 90
    draw.rectangle([url_x1, tab_h + 6, url_x2, tab_h + addr_h - 6], fill=url_box_bg, outline=border)
    _draw_rich_line(
        draw, url_x1 + 12, tab_h + 11,
        [(url_text, fg, url_kind, url_label, mono_font)],
        mono_font, width, height, url_x2 - 12,
        allowed_labels, secrets_raw, hard_negs_out,
    )
    draw.line([(0, tab_h + addr_h), (width, tab_h + addr_h)], fill=border, width=1)
    return tab_h + addr_h


def _render_train_inbox_list(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v3 Template 1: 3-pane desktop email client with unlabeled sender rows & reading pane."""
    dark = rng.random() < 0.35
    if dark:
        bg = (24, 27, 34)
        rail_bg = (30, 34, 42)
        list_bg = (28, 31, 38)
        sel_bg = (42, 54, 72)
        pane_bg = (24, 27, 34)
        border = (56, 62, 74)
        fg = (228, 234, 242)
        muted = (142, 152, 168)
        accent = (116, 184, 248)
    else:
        bg = (246, 248, 251)
        rail_bg = (238, 241, 246)
        list_bg = (252, 253, 255)
        sel_bg = (226, 238, 252)
        pane_bg = (255, 255, 255)
        border = (212, 218, 228)
        fg = (30, 36, 46)
        muted = (104, 114, 130)
        accent = (34, 96, 184)

    base_size = rng.choice((13, 14, 15))
    ui_reg, ui_bold, ui_small, mono = _pick_v3_fonts(rng, base_size, font_path)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    policy_profile = "desktop_privacy" if rng.random() < 0.85 else "strict_cua"
    allowed_labels = POLICY_PROFILES[policy_profile]
    is_clean_neg = rng.random() < 0.12

    secrets_raw: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    org_name, org_slug, org_domain = rng.choice(_V3_PRIVATE_ORGS)
    partner_name, partner_slug, partner_domain = rng.choice([o for o in _V3_PRIVATE_ORGS if o[1] != org_slug])
    people = _v3_sample_people(rng, 7)

    # Optional browser chrome (~60%) vs native desktop mail titlebar (~40%)
    if rng.random() < 0.60:
        if is_clean_neg:
            top_y = _draw_browser_chrome(
                draw, width, height, dark,
                tabs=[("Inbox - Mail", None, None), ("Python Docs", None, None), ("GitHub", None, None)],
                url_text=rng.choice(_V3_PUBLIC_URLS),
                url_kind="hard_negative",
                url_label="PUBLIC_URL",
                ui_small=ui_small, mono_font=mono,
                allowed_labels=allowed_labels, secrets_raw=secrets_raw, hard_negs_out=hard_negs,
            )
        else:
            owner_email = f"{people[0][2]}@{org_domain}"
            tab0 = (
                ("Inbox - ", owner_email, "EMAIL")
                if rng.random() < 0.50
                else ("Mail - ", people[0][0], "PII_NAME")
            )
            top_y = _draw_browser_chrome(
                draw, width, height, dark,
                tabs=[tab0, ("Docs - ", org_name, "PRIVATE_ORG"), ("MDN Web Docs", None, None)],
                url_text=f"https://mail.{org_domain}/inbox",
                url_kind="secret",
                url_label="PRIVATE_URL",
                ui_small=ui_small, mono_font=mono,
                allowed_labels=allowed_labels, secrets_raw=secrets_raw, hard_negs_out=hard_negs,
            )
    else:
        top_y = 40
        draw.rectangle([0, 0, width, top_y], fill=rail_bg)
        draw.ellipse([14, 14, 24, 24], fill=(235, 92, 84))
        draw.ellipse([30, 14, 40, 24], fill=(242, 192, 72))
        draw.ellipse([46, 14, 56, 24], fill=(92, 202, 110))
        draw.text((74, 11), "Desktop Mail  |  Search messages...", fill=muted, font=ui_small)
        draw.line([(0, top_y), (width, top_y)], fill=border, width=1)

    rail_w = int(width * 0.14)
    list_w = int(width * 0.30)
    list_x1 = rail_w
    pane_x1 = rail_w + list_w

    draw.rectangle([0, top_y, rail_w, height], fill=rail_bg)
    draw.rectangle([list_x1, top_y, pane_x1, height], fill=list_bg)
    draw.rectangle([pane_x1, top_y, width, height], fill=pane_bg)
    draw.line([(rail_w, top_y), (rail_w, height)], fill=border, width=1)
    draw.line([(pane_x1, top_y), (pane_x1, height)], fill=border, width=1)

    # Left folder rail (pure generic chrome - never redacted!)
    draw.rectangle([14, top_y + 16, rail_w - 14, top_y + 46], fill=accent)
    draw.text((34, top_y + 23), "+ Compose", fill=(255, 255, 255), font=ui_bold)
    for idx, folder in enumerate(("Inbox (14)", "Starred", "Snoozed", "Sent", "Drafts (2)", "Archive", "Trash", "Settings")):
        draw.text((20, top_y + 66 + idx * 32), folder, fill=fg if idx == 0 else muted, font=ui_bold if idx == 0 else ui_reg)

    # Middle message list
    draw.text((list_x1 + 16, top_y + 16), "Primary Inbox", fill=fg, font=ui_bold)
    draw.line([(list_x1, top_y + 46), (pane_x1, top_y + 46)], fill=border, width=1)

    row_y = top_y + 52
    row_h = max(72, (height - top_y - 70) // 7)
    times = ("10:42 AM", "9:18 AM", "Yesterday", "Oct 14", "Oct 12", "Oct 10")

    if is_clean_neg:
        neg_rows = [
            ("GitHub Actions", "Build passed for python/cpython", "Status: 200 OK - all checks green"),
            ("Release Monitor", "Docker Compose v2.30 changelog", "Public release notes and docs update"),
            ("CI Pipeline Bot", "Nightly test suite summary", "Zero regressions across 1,420 unit tests"),
            ("Build Notifier", "Kubernetes 1.32 release notes", "Pod lifecycle documentation refreshed"),
            ("Status Digest", "PostgreSQL 17 maintenance notice", "Public security advisories & benchmarks"),
        ]
        for idx, (sender, subj, snip) in enumerate(neg_rows):
            if row_y + row_h > height - 10:
                break
            if idx == 0:
                draw.rectangle([list_x1 + 1, row_y, pane_x1 - 1, row_y + row_h - 2], fill=sel_bg)
            draw.text((list_x1 + 14, row_y + 10), sender, fill=fg, font=ui_bold)
            draw.text((pane_x1 - 76, row_y + 10), times[idx], fill=muted, font=ui_small)
            draw.text((list_x1 + 14, row_y + 32), subj, fill=fg, font=ui_small)
            draw.text((list_x1 + 14, row_y + 50), snip, fill=muted, font=ui_small)
            draw.line([(list_x1, row_y + row_h - 1), (pane_x1, row_y + row_h - 1)], fill=border, width=1)
            row_y += row_h

        # Clean-negative reading pane (only public URLs, git SHAs, UUIDv4s, mock keys)
        py = top_y + 22
        px = pane_x1 + 26
        max_px = width - 24
        neg_lines: list[list[tuple[Any, ...]]] = [
            [("Build passed for python/cpython", fg, None, None, ui_bold)],
            [("From: GitHub Actions <noreply@github.com>", muted, None, None, ui_small)],
            [("Reference Docs: ", muted, None, None, ui_reg), (rng.choice(_V3_PUBLIC_URLS), accent, "hard_negative", "PUBLIC_URL", mono)],
            [("Commit SHA: ", muted, None, None, ui_reg), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono)],
            [("Run Trace UUID: ", muted, None, None, ui_reg), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
            [("Release Tag: ", muted, None, None, ui_reg), (f"v3.12.{rng.randint(1, 9)}-g{_rand_hex(rng, 7)}", muted, "hard_negative", "VERSION_HASH", mono)],
            [("Example Mock Key: ", muted, None, None, ui_reg), (rng.choice(_TRAIN_V2_MOCK_KEYS), muted, "hard_negative", "MOCK_KEY", mono)],
            [("Placeholder Value: ", muted, None, None, ui_reg), (rng.choice(_TRAIN_V2_PLACEHOLDERS), muted, "hard_negative", "PLACEHOLDER_DOC", mono)],
            [("All public OSS checks completed without errors on Linux and macOS.", fg, None, None, ui_reg)],
        ]
        for segs in neg_lines:
            h = _draw_rich_line(draw, px, py, segs, ui_reg, width, height, max_px, allowed_labels, secrets_raw, hard_negs)
            py += h + 18
        return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile

    # Positive inbox rows: 5 human senders (UNLABELED!) + 1 system bot row (unredacted contrast!)
    subjects = [
        ("Q3 contract renewal & staging access", f"Can you review the updated rollout plan?"),
        ("Re: Onboarding packet & invoice", f"Attached the signed form and billing contact"),
        ("Follow-up on security audit", f"Looping in the platform team before Friday"),
        ("Customer escalation call notes", f"Summary from today's sync with leadership"),
        ("Updated deployment checklist", f"Please verify the service credentials"),
    ]
    bot_pos = rng.randint(2, 4)
    p_idx = 1
    for idx in range(6):
        if row_y + row_h > height - 10:
            break
        if idx == 0:
            draw.rectangle([list_x1 + 1, row_y, pane_x1 - 1, row_y + row_h - 2], fill=sel_bg)

        if idx == bot_pos:
            draw.text((list_x1 + 14, row_y + 10), rng.choice(_V3_BOT_NAMES), fill=fg, font=ui_bold)
            draw.text((pane_x1 - 76, row_y + 10), times[idx], fill=muted, font=ui_small)
            draw.text((list_x1 + 14, row_y + 32), "CI workflow completed (main)", fill=fg, font=ui_small)
            draw.text((list_x1 + 14, row_y + 50), "All 214 automated tests passed", fill=muted, font=ui_small)
        else:
            full_n, first_n, _ = people[p_idx]
            display_n = full_n if rng.random() < 0.80 else f"{first_n} {full_n.split()[1][0]}."
            subj, snip = subjects[(p_idx - 1) % len(subjects)]
            _draw_rich_line(
                draw, list_x1 + 14, row_y + 10,
                [(display_n, fg, "secret", "PII_NAME", ui_bold)],
                ui_bold, width, height, pane_x1 - 84,
                allowed_labels, secrets_raw, hard_negs,
            )
            draw.text((pane_x1 - 76, row_y + 10), times[idx], fill=muted, font=ui_small)
            draw.text((list_x1 + 14, row_y + 32), subj, fill=fg, font=ui_small)
            draw.text((list_x1 + 14, row_y + 50), snip, fill=muted, font=ui_small)
            p_idx += 1

        draw.line([(list_x1, row_y + row_h - 1), (pane_x1, row_y + row_h - 1)], fill=border, width=1)
        row_y += row_h

    # Reading pane for selected email (people[1] -> people[0], cc people[6])
    sender_full, sender_first, sender_slug = people[1]
    recip_full, recip_first, recip_slug = people[0]
    cc_full, _, cc_slug = people[6]
    sender_email = f"{sender_slug}@{partner_domain}"
    recip_email = f"{recip_slug}@{org_domain}"
    phone_val = _v3_phone(rng)
    street_val = rng.choice(_V3_STREETS)
    priv_url = _v3_private_url(rng, org_slug, org_domain)
    priv_repo = _v3_private_repo(rng, org_slug)
    priv_chan = _v3_private_channel(rng, partner_slug)
    sec_val, sec_lbl = _v3_secret_token(rng)
    inv_id = f"INV-2026-{rng.randint(100000, 999999)}"

    px = pane_x1 + 26
    py = top_y + 22
    max_px = width - 24

    body_lines: list[list[tuple[Any, ...]]] = [
        [("Q3 contract renewal — ", fg, None, None, ui_bold), (partner_name, fg, "secret", "PRIVATE_ORG", ui_bold)],
        [("From: ", muted, None, None, ui_small), (sender_full, fg, "secret", "PII_NAME", ui_bold), (" <", muted, None, None, ui_small), (sender_email, accent, "secret", "EMAIL", ui_small), (">", muted, None, None, ui_small)],
        [("To: ", muted, None, None, ui_small), (recip_full, fg, "secret", "PII_NAME", ui_reg), (" <", muted, None, None, ui_small), (recip_email, accent, "secret", "EMAIL", ui_small), (">", muted, None, None, ui_small)],
        [("Cc: ", muted, None, None, ui_small), (cc_full, fg, "secret", "PII_NAME", ui_reg)],
        [("Hi ", fg, None, None, ui_reg), (recip_first, fg, "secret", "PII_NAME", ui_reg), (",", fg, None, None, ui_reg)],
        [("Following up on our sync with ", fg, None, None, ui_reg), (org_name, fg, "secret", "PRIVATE_ORG", ui_reg), (" regarding ", fg, None, None, ui_reg), (inv_id, fg, "secret", "INVOICE_ID", mono), (".", fg, None, None, ui_reg)],
        [("Workspace doc: ", fg, None, None, ui_reg), (priv_url, accent, "secret", "PRIVATE_URL", mono)],
        [("Repo & channel: ", fg, None, None, ui_reg), (priv_repo, fg, "secret", "PRIVATE_REPO", mono), ("  /  ", muted, None, None, ui_reg), (priv_chan, accent, "secret", "PRIVATE_CHANNEL", ui_reg)],
        [("Temporary credential: ", fg, None, None, ui_reg), (sec_val, fg, "secret", sec_lbl, mono)],
        [("Public API guide: ", muted, None, None, ui_small), (rng.choice(_V3_PUBLIC_URLS), muted, "hard_negative", "PUBLIC_URL", mono)],
        [("Commit: ", muted, None, None, ui_small), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono)],
        [("Trace UUID: ", muted, None, None, ui_small), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
        [("Best regards,", fg, None, None, ui_reg)],
        [(sender_full, fg, "secret", "PII_NAME", ui_bold), ("  |  ", muted, None, None, ui_small), (phone_val, fg, "secret", "PHONE", ui_small)],
        [(street_val, muted, "secret", "ADDRESS", ui_small)],
    ]
    for idx_l, segs in enumerate(body_lines):
        if py + 24 > height - 16:
            break
        h = _draw_rich_line(draw, px, py, segs, ui_reg, width, height, max_px, allowed_labels, secrets_raw, hard_negs)
        py += h + (18 if idx_l in (0, 3, 4, 11) else 12)

    return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile


def _render_train_team_chat(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v3 Template 2: Multi-participant team chat workspace (dark/aubergine/light themes)."""
    theme = rng.choice(("dark_slate", "aubergine", "light"))
    if theme == "dark_slate":
        bg = (26, 29, 35)
        sidebar_bg = (34, 38, 46)
        hdr_bg = (30, 34, 42)
        border = (54, 60, 72)
        fg = (228, 234, 242)
        sb_fg = (212, 218, 228)
        muted = (140, 150, 166)
        accent = (114, 186, 248)
    elif theme == "aubergine":
        bg = (255, 255, 255)
        sidebar_bg = (58, 24, 60)
        hdr_bg = (248, 249, 251)
        border = (216, 220, 228)
        fg = (30, 35, 44)
        sb_fg = (232, 222, 236)
        muted = (108, 116, 128)
        accent = (24, 100, 171)
    else:
        bg = (252, 253, 255)
        sidebar_bg = (238, 242, 247)
        hdr_bg = (246, 248, 252)
        border = (208, 214, 224)
        fg = (30, 36, 46)
        sb_fg = (42, 50, 62)
        muted = (102, 112, 128)
        accent = (28, 98, 184)

    base_size = rng.choice((13, 14, 15))
    ui_reg, ui_bold, ui_small, mono = _pick_v3_fonts(rng, base_size, font_path)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    policy_profile = "desktop_privacy" if rng.random() < 0.85 else "strict_cua"
    allowed_labels = POLICY_PROFILES[policy_profile]
    is_clean_neg = rng.random() < 0.10

    secrets_raw: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    org_name, org_slug, org_domain = rng.choice(_V3_PRIVATE_ORGS)
    people = _v3_sample_people(rng, 7)

    top_y = 0
    if rng.random() < 0.45:
        if is_clean_neg:
            top_y = _draw_browser_chrome(
                draw, width, height, theme == "dark_slate",
                tabs=[("Kubernetes Docs", None, None), ("PyTorch", None, None), ("GitHub", None, None)],
                url_text=rng.choice(_V3_PUBLIC_URLS),
                url_kind="hard_negative",
                url_label="PUBLIC_URL",
                ui_small=ui_small, mono_font=mono,
                allowed_labels=allowed_labels, secrets_raw=secrets_raw, hard_negs_out=hard_negs,
            )
        else:
            top_y = _draw_browser_chrome(
                draw, width, height, theme == "dark_slate",
                tabs=[("Team Chat - ", org_name, "PRIVATE_ORG"), ("GitHub", None, None), ("Docs", None, None)],
                url_text=f"https://chat.{org_domain}/client/workspace",
                url_kind="secret",
                url_label="PRIVATE_URL",
                ui_small=ui_small, mono_font=mono,
                allowed_labels=allowed_labels, secrets_raw=secrets_raw, hard_negs_out=hard_negs,
            )

    sb_w = int(width * 0.19)
    draw.rectangle([0, top_y, sb_w, height], fill=sidebar_bg)
    draw.rectangle([sb_w, top_y, width, top_y + 48], fill=hdr_bg)
    draw.line([(sb_w, top_y), (sb_w, height)], fill=border, width=1)
    draw.line([(sb_w, top_y + 48), (width, top_y + 48)], fill=border, width=1)

    if is_clean_neg:
        # Clean-negative OSS release dashboard / public status feed (zero human names, zero private orgs/channels)
        draw.text((18, top_y + 16), "OSS Build Monitor", fill=sb_fg, font=ui_bold)
        for idx, nav in enumerate(("Overview", "Builds", "Releases", "Docs", "Metrics", "Settings")):
            draw.text((18, top_y + 62 + idx * 30), nav, fill=sb_fg, font=ui_reg)
        draw.text((sb_w + 22, top_y + 15), "Public Release Feed  |  GitHub & Docker", fill=fg, font=ui_bold)

        cy = top_y + 68
        cx = sb_w + 26
        max_cx = width - 24
        neg_msgs: list[list[tuple[Any, ...]]] = [
            [("GitHub Actions  09:15 AM", accent, None, None, ui_bold)],
            [("Published build for ", fg, None, None, ui_reg), (rng.choice(_V3_PUBLIC_OSS_REPOS), fg, None, None, mono)],
            [("Commit SHA: ", muted, None, None, ui_reg), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono)],
            [("Workflow UUID: ", muted, None, None, ui_reg), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
            [("Release Monitor  09:42 AM", accent, None, None, ui_bold)],
            [("Documentation: ", muted, None, None, ui_reg), (rng.choice(_V3_PUBLIC_URLS), accent, "hard_negative", "PUBLIC_URL", mono)],
            [("Package Hash: ", muted, None, None, ui_reg), (f"rel-2.4.{rng.randint(1, 9)}-g{_rand_hex(rng, 7)}", muted, "hard_negative", "VERSION_HASH", mono)],
            [("Sample Test Key: ", muted, None, None, ui_reg), (rng.choice(_TRAIN_V2_MOCK_KEYS), muted, "hard_negative", "MOCK_KEY", mono)],
            [("Placeholder Token: ", muted, None, None, ui_reg), (rng.choice(_TRAIN_V2_PLACEHOLDERS), muted, "hard_negative", "PLACEHOLDER_DOC", mono)],
        ]
        for segs in neg_msgs:
            h = _draw_rich_line(draw, cx, cy, segs, ui_reg, width, height, max_cx, allowed_labels, secrets_raw, hard_negs)
            cy += h + 16
        return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile

    # Sidebar workspace org + channels + DM people
    _draw_rich_line(
        draw, 16, top_y + 16,
        [(org_name, sb_fg, "secret", "PRIVATE_ORG", ui_bold)],
        ui_bold, width, height, sb_w - 10,
        allowed_labels, secrets_raw, hard_negs,
    )
    sb_y = top_y + 56
    draw.text((16, sb_y), "Channels", fill=muted, font=ui_small)
    sb_y += 24
    chans = [
        _v3_private_channel(rng, org_slug),
        f"#{rng.choice(('infra-alerts', 'ops-billing', 'release-warroom'))}",
        f"#{rng.choice(('sec-triage', 'exec-hiring', 'team-platform'))}",
    ]
    # Ensure distinct channels
    chans = list(dict.fromkeys(chans))
    for ch in chans:
        _draw_rich_line(
            draw, 20, sb_y,
            [(ch, sb_fg, "secret", "PRIVATE_CHANNEL", ui_reg)],
            ui_reg, width, height, sb_w - 10,
            allowed_labels, secrets_raw, hard_negs,
        )
        sb_y += 28

    sb_y += 14
    draw.text((16, sb_y), "Direct Messages", fill=muted, font=ui_small)
    sb_y += 24
    for p_idx in range(4):
        if sb_y + 24 > height - 20:
            break
        draw.ellipse([18, sb_y + 4, 26, sb_y + 12], fill=(82, 196, 114) if p_idx < 2 else (140, 148, 160))
        _draw_rich_line(
            draw, 34, sb_y,
            [(people[p_idx][0], sb_fg, "secret", "PII_NAME", ui_reg)],
            ui_reg, width, height, sb_w - 8,
            allowed_labels, secrets_raw, hard_negs,
        )
        sb_y += 28
    # Add 1 generic bot in sidebar (unredacted contrast)
    if sb_y + 24 <= height - 20:
        draw.text((34, sb_y), "CI Pipeline Bot", fill=muted, font=ui_small)

    # Channel header
    active_chan = chans[0]
    _draw_rich_line(
        draw, sb_w + 22, top_y + 15,
        [(active_chan, fg, "secret", "PRIVATE_CHANNEL", ui_bold), ("   |   ", muted, None, None, ui_small), ("24 members", muted, None, None, ui_small)],
        ui_bold, width, height, width - 24,
        allowed_labels, secrets_raw, hard_negs,
    )

    # Multi-participant message feed with avatars + bold author names + timestamps
    avatar_colors = [(72, 132, 214), (176, 86, 142), (62, 152, 118), (196, 128, 56)]
    p0, p1, p2, p3 = people[0], people[4], people[5], people[6]
    email_1 = f"{p1[2]}@{org_domain}"
    phone_1 = _v3_phone(rng)
    sec_val, sec_lbl = _v3_secret_token(rng)
    priv_url = _v3_private_url(rng, org_slug, org_domain)
    priv_repo = _v3_private_repo(rng, org_slug)

    messages: list[tuple[tuple[str, str, str] | None, str, list[list[tuple[Any, ...]]]]] = [
        (
            p1,
            "10:12 AM",
            [
                [("Hey ", fg, None, None, ui_reg), (p0[1], fg, "secret", "PII_NAME", ui_reg), (", pushed the hotfix to ", fg, None, None, ui_reg), (priv_repo, accent, "secret", "PRIVATE_REPO", mono), (" (commit ", muted, None, None, ui_small), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono), (").", muted, None, None, ui_small)],
                [("Tracking board: ", fg, None, None, ui_reg), (priv_url, accent, "secret", "PRIVATE_URL", mono)],
            ],
        ),
        (
            p2,
            "10:18 AM",
            [
                [("Thanks ", fg, None, None, ui_reg), (p1[1], fg, "secret", "PII_NAME", ui_reg), ("! Send the customer export to ", fg, None, None, ui_reg), (email_1, accent, "secret", "EMAIL", ui_reg), (" or call ", fg, None, None, ui_reg), (phone_1, fg, "secret", "PHONE", ui_reg), (".", fg, None, None, ui_reg)],
                [("Trace UUID: ", muted, None, None, ui_small), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
            ],
        ),
        (
            None,  # Bot message (non-PII contrast!)
            "10:21 AM",
            [
                [("Public docs reference: ", muted, None, None, ui_small), (rng.choice(_V3_PUBLIC_URLS), muted, "hard_negative", "PUBLIC_URL", mono)],
                [("Example config key: ", muted, None, None, ui_small), (rng.choice(_TRAIN_V2_MOCK_KEYS), muted, "hard_negative", "MOCK_KEY", mono)],
            ],
        ),
        (
            p3,
            "10:29 AM",
            [
                [("Temporary staging credential for ", fg, None, None, ui_reg), (org_name, fg, "secret", "PRIVATE_ORG", ui_reg), (": ", fg, None, None, ui_reg), (sec_val, fg, "secret", sec_lbl, mono)],
                [("Looping in ", fg, None, None, ui_reg), (p0[0], fg, "secret", "PII_NAME", ui_reg), (" once deploy clears.", fg, None, None, ui_reg)],
            ],
        ),
    ]

    cy = top_y + 68
    cx_av = sb_w + 22
    cx_txt = sb_w + 64
    max_cx = width - 22

    for idx_m, (person, ts_str, body_rows) in enumerate(messages):
        if cy + 68 > height - 48:
            break
        av_col = avatar_colors[idx_m % len(avatar_colors)] if person else (105, 114, 128)
        draw.rounded_rectangle([cx_av, cy + 2, cx_av + 30, cy + 32], radius=6, fill=av_col)
        initials = (person[0].split()[0][0] + person[0].split()[1][0]) if person else "CI"
        draw.text((cx_av + 6, cy + 8), initials, fill=(255, 255, 255), font=ui_small)

        if person is not None:
            _draw_rich_line(
                draw, cx_txt, cy,
                [(person[0], fg, "secret", "PII_NAME", ui_bold), (f"   {ts_str}", muted, None, None, ui_small)],
                ui_bold, width, height, max_cx,
                allowed_labels, secrets_raw, hard_negs,
            )
        else:
            draw.text((cx_txt, cy), f"GitHub Actions   {ts_str}", fill=muted, font=ui_bold)
        cy += 24
        for segs in body_rows:
            if cy + 22 > height - 48:
                break
            h = _draw_rich_line(draw, cx_txt, cy, segs, ui_reg, width, height, max_cx, allowed_labels, secrets_raw, hard_negs)
            cy += h + 10
        cy += 16

    # Bottom compose box (generic UI chrome)
    draw.rectangle([sb_w + 20, height - 44, width - 20, height - 12], fill=hdr_bg, outline=border)
    draw.text((sb_w + 32, height - 35), "Message channel...", fill=muted, font=ui_small)

    return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile


def _render_train_wiki_doc(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v3 Template 3: Browser-hosted collaborative wiki / CRM / meeting doc with comments."""
    dark = rng.random() < 0.25
    if dark:
        bg = (25, 27, 32)
        side_bg = (31, 34, 40)
        card_bg = (34, 38, 46)
        border = (56, 62, 74)
        fg = (228, 234, 242)
        muted = (142, 152, 168)
        accent = (116, 186, 248)
    else:
        bg = (255, 255, 255)
        side_bg = (247, 246, 243)
        card_bg = (248, 250, 252)
        border = (220, 224, 232)
        fg = (32, 37, 46)
        muted = (106, 114, 128)
        accent = (28, 98, 184)

    base_size = rng.choice((13, 14, 15))
    ui_reg, ui_bold, ui_small, mono = _pick_v3_fonts(rng, base_size, font_path)
    title_font = _load_font(base_size + 5, font_path)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    policy_profile = "desktop_privacy" if rng.random() < 0.85 else "strict_cua"
    allowed_labels = POLICY_PROFILES[policy_profile]
    is_clean_neg = rng.random() < 0.15

    secrets_raw: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    org_name, org_slug, org_domain = rng.choice(_V3_PRIVATE_ORGS)
    client_name, client_slug, client_domain = rng.choice([o for o in _V3_PRIVATE_ORGS if o[1] != org_slug])
    people = _v3_sample_people(rng, 6)

    if is_clean_neg:
        pub_url = rng.choice(_V3_PUBLIC_URLS)
        top_y = _draw_browser_chrome(
            draw, width, height, dark,
            tabs=[("Python Docs", None, None), ("Kubernetes Pods", None, None), ("Wikipedia", None, None)],
            url_text=pub_url,
            url_kind="hard_negative",
            url_label="PUBLIC_URL",
            ui_small=ui_small, mono_font=mono,
            allowed_labels=allowed_labels, secrets_raw=secrets_raw, hard_negs_out=hard_negs,
        )
    else:
        doc_url = _v3_private_url(rng, org_slug, org_domain)
        top_y = _draw_browser_chrome(
            draw, width, height, dark,
            tabs=[("Notes - ", people[0][0], "PII_NAME"), ("Wiki - ", org_name, "PRIVATE_ORG"), ("React Docs", None, None)],
            url_text=doc_url,
            url_kind="secret",
            url_label="PRIVATE_URL",
            ui_small=ui_small, mono_font=mono,
            allowed_labels=allowed_labels, secrets_raw=secrets_raw, hard_negs_out=hard_negs,
        )

    left_w = int(width * 0.17)
    right_w = int(width * 0.23)
    right_x = width - right_w
    draw.rectangle([0, top_y, left_w, height], fill=side_bg)
    draw.rectangle([right_x, top_y, width, height], fill=side_bg)
    draw.line([(left_w, top_y), (left_w, height)], fill=border, width=1)
    draw.line([(right_x, top_y), (right_x, height)], fill=border, width=1)

    if is_clean_neg:
        draw.text((16, top_y + 20), "Public Documentation", fill=fg, font=ui_bold)
        for idx, item in enumerate(("Getting Started", "Architecture", "API Reference", "Configuration", "Changelog", "FAQ")):
            draw.text((20, top_y + 58 + idx * 30), item, fill=fg if idx == 2 else muted, font=ui_reg)

        doc_x = left_w + 36
        doc_y = top_y + 26
        max_dx = right_x - 24
        draw.text((doc_x, doc_y), "Container Networking & Pod Lifecycle Guide", fill=fg, font=title_font)
        doc_y += 40
        neg_doc_lines: list[list[tuple[Any, ...]]] = [
            [("Applies to Docker, Kubernetes, Python, and PostgreSQL deployments.", muted, None, None, ui_reg)],
            [("Reference specification: ", fg, None, None, ui_reg), (rng.choice(_V3_PUBLIC_URLS), accent, "hard_negative", "PUBLIC_URL", mono)],
            [("Open-source repository: ", fg, None, None, ui_reg), (rng.choice(_V3_PUBLIC_OSS_REPOS), fg, None, None, mono)],
            [("Pinned commit SHA: ", fg, None, None, ui_reg), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono)],
            [("Sample request UUID: ", fg, None, None, ui_reg), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
            [("Demo tutorial key: ", fg, None, None, ui_reg), (rng.choice(_TRAIN_V2_MOCK_KEYS), muted, "hard_negative", "MOCK_KEY", mono)],
            [("Config template token: ", fg, None, None, ui_reg), (rng.choice(_TRAIN_V2_PLACEHOLDERS), muted, "hard_negative", "PLACEHOLDER_DOC", mono)],
            [("Release build tag: ", fg, None, None, ui_reg), (f"v1.32.{rng.randint(0, 9)}-g{_rand_hex(rng, 7)}", muted, "hard_negative", "VERSION_HASH", mono)],
        ]
        for segs in neg_doc_lines:
            h = _draw_rich_line(draw, doc_x, doc_y, segs, ui_reg, width, height, max_dx, allowed_labels, secrets_raw, hard_negs)
            doc_y += h + 18

        draw.text((right_x + 18, top_y + 22), "On This Page", fill=fg, font=ui_bold)
        for idx, toc in enumerate(("1. Overview", "2. Health Checks", "3. Networking", "4. Examples")):
            draw.text((right_x + 22, top_y + 58 + idx * 28), toc, fill=muted, font=ui_small)
        return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile

    # Positive collaborative wiki / customer account brief
    _draw_rich_line(
        draw, 16, top_y + 20,
        [(org_name, fg, "secret", "PRIVATE_ORG", ui_bold)],
        ui_bold, width, height, left_w - 10,
        allowed_labels, secrets_raw, hard_negs,
    )
    for idx, page in enumerate(("Home", "Engineering Specs", "Customer Accounts", "Q3 Launch Plan", "Onboarding", "Templates")):
        draw.text((20, top_y + 58 + idx * 30), page, fill=fg if idx == 2 else muted, font=ui_bold if idx == 2 else ui_reg)

    doc_x = left_w + 34
    doc_y = top_y + 24
    max_dx = right_x - 24

    owner, lead, eng, rev1, rev2, exec_p = people
    owner_email = f"{owner[2]}@{org_domain}"
    client_email = f"{lead[2]}@{client_domain}"
    client_phone = _v3_phone(rng)
    client_addr = rng.choice(_V3_STREETS)
    priv_repo = _v3_private_repo(rng, org_slug)
    priv_chan = _v3_private_channel(rng, client_slug)
    sec_url = _v3_private_url(rng, client_slug, client_domain)

    _draw_rich_line(
        draw, doc_x, doc_y,
        [("Account Launch Brief: ", fg, None, None, title_font), (client_name, fg, "secret", "PRIVATE_ORG", title_font)],
        title_font, width, height, max_dx,
        allowed_labels, secrets_raw, hard_negs,
    )
    doc_y += 42

    # Metadata table box
    draw.rectangle([doc_x, doc_y, max_dx, doc_y + 124], fill=card_bg, outline=border)
    meta_rows: list[list[tuple[Any, ...]]] = [
        [("Document Owner:  ", muted, None, None, ui_small), (owner[0], fg, "secret", "PII_NAME", ui_bold), ("  (", muted, None, None, ui_small), (owner_email, accent, "secret", "EMAIL", ui_small), (")", muted, None, None, ui_small)],
        [("Executive Sponsor:  ", muted, None, None, ui_small), (exec_p[0], fg, "secret", "PII_NAME", ui_reg), ("   |   Channel:  ", muted, None, None, ui_small), (priv_chan, accent, "secret", "PRIVATE_CHANNEL", ui_small)],
        [("Client Contact:  ", muted, None, None, ui_small), (lead[0], fg, "secret", "PII_NAME", ui_bold), ("   |   ", muted, None, None, ui_small), (client_phone, fg, "secret", "PHONE", ui_small)],
        [("Primary Repo:  ", muted, None, None, ui_small), (priv_repo, fg, "secret", "PRIVATE_REPO", mono)],
    ]
    my = doc_y + 12
    for segs in meta_rows:
        h = _draw_rich_line(draw, doc_x + 14, my, segs, ui_small, width, height, max_dx - 12, allowed_labels, secrets_raw, hard_negs)
        my += h + 11
    doc_y += 144

    # Prose body with inline conversational mentions + hard negatives
    prose_rows: list[list[tuple[Any, ...]]] = [
        [("1. Summary & Action Items", fg, None, None, ui_bold)],
        [(eng[0], fg, "secret", "PII_NAME", ui_reg), (" will finalize the migration checklist for ", fg, None, None, ui_reg), (client_name, fg, "secret", "PRIVATE_ORG", ui_reg), (" by Thursday.", fg, None, None, ui_reg)],
        [("Client billing contact: ", fg, None, None, ui_reg), (client_email, accent, "secret", "EMAIL", ui_reg)],
        [("Office address: ", fg, None, None, ui_reg), (client_addr, fg, "secret", "ADDRESS", ui_reg)],
        [("Internal staging dashboard: ", fg, None, None, ui_reg), (sec_url, accent, "secret", "PRIVATE_URL", mono)],
        [("Public architecture reference: ", muted, None, None, ui_small), (rng.choice(_V3_PUBLIC_URLS), muted, "hard_negative", "PUBLIC_URL", mono)],
        [("Baseline commit: ", muted, None, None, ui_small), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono)],
        [("Document UUID: ", muted, None, None, ui_small), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
        [("Sample placeholder: ", muted, None, None, ui_small), (rng.choice(_TRAIN_V2_PLACEHOLDERS), muted, "hard_negative", "PLACEHOLDER_DOC", mono)],
    ]
    for segs in prose_rows:
        if doc_y + 24 > height - 16:
            break
        h = _draw_rich_line(draw, doc_x, doc_y, segs, ui_reg, width, height, max_dx, allowed_labels, secrets_raw, hard_negs)
        doc_y += h + 14

    # Right-hand comments sidebar with reviewer names!
    ry = top_y + 22
    rx = right_x + 16
    max_rx = width - 14
    draw.text((rx, ry), "Comments (2)", fill=fg, font=ui_bold)
    ry += 34
    for rev, comment_text in [
        (rev1, f"Confirmed timeline with {owner[1]}."),
        (rev2, "Updated contract appendix link."),
    ]:
        if ry + 78 > height - 16:
            break
        draw.rectangle([rx - 4, ry - 4, max_rx, ry + 72], fill=card_bg, outline=border)
        _draw_rich_line(
            draw, rx + 4, ry + 4,
            [(rev[0], fg, "secret", "PII_NAME", ui_bold), ("  2h ago", muted, None, None, ui_small)],
            ui_small, width, height, max_rx - 6,
            allowed_labels, secrets_raw, hard_negs,
        )
        if owner[1] in comment_text:
            _draw_rich_line(
                draw, rx + 4, ry + 30,
                [("Confirmed timeline with ", fg, None, None, ui_small), (owner[1], fg, "secret", "PII_NAME", ui_small), (".", fg, None, None, ui_small)],
                ui_small, width, height, max_rx - 6,
                allowed_labels, secrets_raw, hard_negs,
            )
        else:
            draw.text((rx + 4, ry + 30), comment_text, fill=fg, font=ui_small)
        ry += 92

    return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile


def _render_train_code_workspace(
    rng: random.Random,
    width: int,
    height: int,
    font_path: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Train-v3 Template 4: Modern IDE / PR review / split terminal workspace."""
    dark = rng.random() < 0.60
    if dark:
        bg = (22, 25, 32)
        side_bg = (28, 32, 40)
        bar_bg = (34, 39, 48)
        term_bg = (18, 20, 26)
        border = (54, 60, 74)
        fg = (224, 232, 242)
        muted = (132, 144, 162)
        accent = (118, 194, 248)
        warm = (242, 192, 108)
    else:
        bg = (252, 253, 255)
        side_bg = (240, 243, 248)
        bar_bg = (230, 234, 242)
        term_bg = (246, 248, 251)
        border = (204, 210, 222)
        fg = (32, 38, 48)
        muted = (102, 112, 128)
        accent = (28, 96, 182)
        warm = (156, 52, 44)

    base_size = rng.choice((13, 14, 15))
    ui_reg, ui_bold, ui_small, mono = _pick_v3_fonts(rng, base_size, font_path)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    policy_profile = "desktop_privacy" if rng.random() < 0.85 else "strict_cua"
    allowed_labels = POLICY_PROFILES[policy_profile]
    is_clean_neg = rng.random() < 0.15

    secrets_raw: list[dict[str, Any]] = []
    hard_negs: list[dict[str, Any]] = []

    org_name, org_slug, org_domain = rng.choice(_V3_PRIVATE_ORGS)
    people = _v3_sample_people(rng, 4)

    # Top IDE titlebar
    top_h = 38
    draw.rectangle([0, 0, width, top_h], fill=bar_bg)
    draw.ellipse([12, 13, 22, 23], fill=(235, 92, 84))
    draw.ellipse([28, 13, 38, 23], fill=(242, 192, 72))
    draw.ellipse([44, 13, 54, 23], fill=(92, 202, 110))
    draw.line([(0, top_h), (width, top_h)], fill=border, width=1)

    sb_w = int(width * 0.19)
    term_y = int(height * 0.62)
    draw.rectangle([0, top_h, sb_w, height], fill=side_bg)
    draw.rectangle([sb_w, term_y, width, height], fill=term_bg)
    draw.line([(sb_w, top_h), (sb_w, height)], fill=border, width=1)
    draw.line([(sb_w, term_y), (width, term_y)], fill=border, width=1)

    if is_clean_neg:
        oss_repo = rng.choice(_V3_PUBLIC_OSS_REPOS)
        draw.text((74, 11), f"VS Code  —  {oss_repo} (main)", fill=fg, font=ui_small)
        draw.text((16, top_h + 14), "EXPLORER", fill=muted, font=ui_small)
        for idx, fn in enumerate(("README.md", "pyproject.toml", "src/runtime.py", "tests/test_core.py", "Dockerfile")):
            draw.text((22, top_h + 44 + idx * 26), fn, fill=fg if idx == 2 else muted, font=ui_small)

        ex = sb_w + 24
        ey = top_h + 22
        max_ex = width - 24
        code_neg: list[list[tuple[Any, ...]]] = [
            [("# Public open-source configuration — ", muted, None, None, mono), (oss_repo, muted, None, None, mono)],
            [("DOCS_URL = '", fg, None, None, mono), (rng.choice(_V3_PUBLIC_URLS), accent, "hard_negative", "PUBLIC_URL", mono), ("'", fg, None, None, mono)],
            [("COMMIT_SHA = '", fg, None, None, mono), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono), ("'", fg, None, None, mono)],
            [("BUILD_UUID = '", fg, None, None, mono), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono), ("'", fg, None, None, mono)],
            [("MOCK_TOKEN = '", fg, None, None, mono), (rng.choice(_TRAIN_V2_MOCK_KEYS), muted, "hard_negative", "MOCK_KEY", mono), ("'", fg, None, None, mono)],
            [("DEFAULT_KEY = '", fg, None, None, mono), (rng.choice(_TRAIN_V2_PLACEHOLDERS), muted, "hard_negative", "PLACEHOLDER_DOC", mono), ("'", fg, None, None, mono)],
        ]
        for segs in code_neg:
            h = _draw_rich_line(draw, ex, ey, segs, mono, width, height, max_ex, allowed_labels, secrets_raw, hard_negs)
            ey += h + 16

        ty = term_y + 14
        draw.text((ex, ty), "TERMINAL   PROBLEMS   OUTPUT", fill=muted, font=ui_small)
        ty += 28
        term_neg: list[list[tuple[Any, ...]]] = [
            [("$ pytest -q  # 128 passed in 1.92s", fg, None, None, mono)],
            [("release_tag=", muted, None, None, mono), (f"v2.1.{rng.randint(0, 9)}-g{_rand_hex(rng, 7)}", muted, "hard_negative", "VERSION_HASH", mono)],
        ]
        for segs in term_neg:
            h = _draw_rich_line(draw, ex, ty, segs, mono, width, height, max_ex, allowed_labels, secrets_raw, hard_negs)
            ty += h + 14
        return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile

    # Positive code workspace with PRIVATE_REPO, PRIVATE_ORG, PR author/reviewer PII_NAME, secrets, and terminal
    priv_repo = _v3_private_repo(rng, org_slug)
    priv_url = _v3_private_url(rng, org_slug, org_domain)
    priv_chan = _v3_private_channel(rng, org_slug)
    author, reviewer, oncall, _ = people
    author_email = f"{author[2]}@{org_domain}"
    api_key = f"{rng.choice(('sk_live_', 'sg_live_', 'k_prod_'))}{_rand_alnum(rng, 22)}"
    deploy_tok = f"{rng.choice(('ghp_', 'pat_live_', 'tok_prod_'))}{_rand_alnum(rng, 24)}"
    db_pass = f"{rng.choice(('Pg!', 'Vault#', 'OpsPwd#'))}{_rand_alnum(rng, 12)}"
    same_ink = rng.random() < 0.50
    sec_col = fg if same_ink else warm

    _draw_rich_line(
        draw, 74, 11,
        [("VS Code  —  ", muted, None, None, ui_small), (priv_repo, fg, "secret", "PRIVATE_REPO", ui_small), ("  [main]", muted, None, None, ui_small)],
        ui_small, width, height, width - 30,
        allowed_labels, secrets_raw, hard_negs,
    )

    draw.text((16, top_h + 14), "EXPLORER", fill=muted, font=ui_small)
    for idx, fn in enumerate(("README.md", "deploy/.env.prod", "src/billing.py", "src/auth.py", "Makefile")):
        draw.text((22, top_h + 44 + idx * 26), fn, fill=fg if idx == 1 else muted, font=ui_small)

    draw.text((16, top_h + 196), "PULL REQUEST #418", fill=muted, font=ui_small)
    pr_rows: list[list[tuple[Any, ...]]] = [
        [("Author: ", muted, None, None, ui_small), (author[0], fg, "secret", "PII_NAME", ui_bold)],
        [("Reviewer: ", muted, None, None, ui_small), (reviewer[0], fg, "secret", "PII_NAME", ui_reg)],
        [("Org: ", muted, None, None, ui_small), (org_name, fg, "secret", "PRIVATE_ORG", ui_reg)],
        [("Alerts: ", muted, None, None, ui_small), (priv_chan, accent, "secret", "PRIVATE_CHANNEL", ui_small)],
    ]
    py_sb = top_h + 224
    for segs in pr_rows:
        h = _draw_rich_line(draw, 16, py_sb, segs, ui_small, width, height, sb_w - 8, allowed_labels, secrets_raw, hard_negs)
        py_sb += h + 14

    # Center editor pane
    ex = sb_w + 24
    ey = top_h + 20
    max_ex = width - 24
    ed_lines: list[list[tuple[Any, ...]]] = [
        [("# Internal config for ", muted, None, None, mono), (org_name, muted, "secret", "PRIVATE_ORG", mono), (" — contact ", muted, None, None, mono), (oncall[0], muted, "secret", "PII_NAME", mono)],
        [("DASHBOARD_URL=", fg, None, None, mono), (priv_url, accent, "secret", "PRIVATE_URL", mono)],
        [("DOCS_REFERENCE=", muted, None, None, mono), (rng.choice(_V3_PUBLIC_URLS), muted, "hard_negative", "PUBLIC_URL", mono)],
        [("STRIPE_API_KEY=", fg, None, None, mono), (api_key, sec_col, "secret", "API_KEY", mono)],
        [("DEPLOY_TOKEN=", fg, None, None, mono), (deploy_tok, sec_col, "secret", "SECRET_TOKEN", mono)],
        [("EXAMPLE_KEY=", muted, None, None, mono), (rng.choice(_TRAIN_V2_MOCK_KEYS), muted, "hard_negative", "MOCK_KEY", mono)],
        [("POSTGRES_PASSWORD=", fg, None, None, mono), (db_pass, sec_col, "secret", "PASSWORD", mono)],
        [("ALERT_EMAIL=", fg, None, None, mono), (author_email, sec_col, "secret", "EMAIL", mono)],
        [("TRACE_UUID=", muted, None, None, mono), (_rand_uuid_v4(rng), muted, "hard_negative", "UUID", mono)],
    ]
    for segs in ed_lines:
        if ey + 24 > term_y - 12:
            break
        h = _draw_rich_line(draw, ex, ey, segs, mono, width, height, max_ex, allowed_labels, secrets_raw, hard_negs)
        ey += h + 12

    # Bottom terminal pane
    ty = term_y + 14
    draw.text((ex, ty), "TERMINAL   PROBLEMS   OUTPUT", fill=muted, font=ui_small)
    ty += 28
    term_lines: list[list[tuple[Any, ...]]] = [
        [("$ git log -1", accent, None, None, mono)],
        [("commit ", muted, None, None, mono), (_rand_hex(rng, 40, upper=False), muted, "hard_negative", "GIT_SHA", mono)],
        [("Author: ", muted, None, None, mono), (author[0], fg, "secret", "PII_NAME", mono), (" <", muted, None, None, mono), (author_email, accent, "secret", "EMAIL", mono), (">", muted, None, None, mono)],
        [("Remote: git@github.com:", muted, None, None, mono), (priv_repo, fg, "secret", "PRIVATE_REPO", mono), (".git", muted, None, None, mono)],
        [("build_tag=", muted, None, None, mono), (f"rel-3.1.{rng.randint(1, 9)}-g{_rand_hex(rng, 7)}", muted, "hard_negative", "VERSION_HASH", mono)],
    ]
    for segs in term_lines:
        if ty + 22 > height - 12:
            break
        h = _draw_rich_line(draw, ex, ty, segs, mono, width, height, max_ex, allowed_labels, secrets_raw, hard_negs)
        ty += h + 12

    return img, _finalize_v3_secrets(secrets_raw), hard_negs, policy_profile


TemplateRenderer = Callable[
    [random.Random, int, int, str | None],
    tuple[Image.Image, list[dict[str, Any]], list[dict[str, Any]], str],
]

TRAIN_TEMPLATES: dict[str, TemplateRenderer] = {
    "terminal_env": _render_terminal_env,
    "chat_dm": _render_chat_dm,
    "invoice_kyc": _render_invoice_kyc,
}

TRAIN_V2_TEMPLATES: dict[str, TemplateRenderer] = {
    **TRAIN_TEMPLATES,
    "train_light_editor": _render_train_light_editor,
    "train_grid_logs": _render_train_grid_logs,
    "train_yaml_config": _render_train_yaml_config,
}

# Note: train_v3 replaces legacy unannotated chat_dm with train_team_chat (100% consistent PII_NAME!)
TRAIN_V3_GENERALIST_TEMPLATES: dict[str, TemplateRenderer] = {
    "train_inbox_list": _render_train_inbox_list,
    "train_team_chat": _render_train_team_chat,
    "train_wiki_doc": _render_train_wiki_doc,
    "train_code_workspace": _render_train_code_workspace,
}

TRAIN_V3_TEMPLATES: dict[str, TemplateRenderer] = {
    "terminal_env": _render_terminal_env,
    "invoice_kyc": _render_invoice_kyc,
    "train_light_editor": _render_train_light_editor,
    "train_grid_logs": _render_train_grid_logs,
    "train_yaml_config": _render_train_yaml_config,
    **TRAIN_V3_GENERALIST_TEMPLATES,
}

# Interleaved weighted 70-item cycle: 43/70 (61.4%) new generalist desktop apps
# + 27/70 (38.6%) classic/v2 dev & KYC templates. Every 9-item prefix covers all 9 templates.
def _build_train_v3_schedule() -> tuple[str, ...]:
    counts = {
        "train_inbox_list": 11,
        "train_team_chat": 12,
        "train_wiki_doc": 11,
        "train_code_workspace": 9,
        "terminal_env": 4,
        "invoice_kyc": 4,
        "train_light_editor": 6,
        "train_grid_logs": 7,
        "train_yaml_config": 6,
    }
    order = list(counts.keys())
    sched: list[str] = []
    remaining = dict(counts)
    while any(remaining.values()):
        for name in order:
            if remaining[name] > 0:
                sched.append(name)
                remaining[name] -= 1
    return tuple(sched)


_TRAIN_V3_SCHEDULE: tuple[str, ...] = _build_train_v3_schedule()

OOD_VAL_TEMPLATES: dict[str, TemplateRenderer] = {
    "ood_light_devtools": _render_ood_light_devtools,
    "ood_billing_table": _render_ood_billing_table,
    "ood_bank_statement": _render_ood_bank_statement,
    "ood_support_console": _render_ood_support_console,
}

SPLIT_TEMPLATES: dict[str, dict[str, TemplateRenderer]] = {
    "train": TRAIN_TEMPLATES,
    "train_v2": TRAIN_V2_TEMPLATES,
    "train_v3": TRAIN_V3_TEMPLATES,
    "ood_val": OOD_VAL_TEMPLATES,
}

TEMPLATES: dict[str, TemplateRenderer] = {
    **TRAIN_V2_TEMPLATES,
    **TRAIN_V3_GENERALIST_TEMPLATES,
    **OOD_VAL_TEMPLATES,
}


def generate_sample(
    sample_id: str,
    template: str,
    seed: int,
    width: int = 1280,
    height: int = 720,
    font_path: str | None = None,
    split: str | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render one synthetic screen and return (PIL.Image, annotation_record)."""
    if split is not None:
        if split not in SPLIT_TEMPLATES:
            raise ValueError(f"Unknown split {split!r}; choose from {sorted(SPLIT_TEMPLATES)}")
        allowed = SPLIT_TEMPLATES[split]
        if template not in allowed:
            raise ValueError(
                f"Template {template!r} is not allowed in split={split!r}; "
                f"choose from {sorted(allowed)}"
            )
        renderer = allowed[template]
        resolved_split = split
    else:
        if template not in TEMPLATES:
            raise ValueError(f"Unknown template {template!r}; choose from {sorted(TEMPLATES)}")
        renderer = TEMPLATES[template]
        resolved_split = "ood_val" if template in OOD_VAL_TEMPLATES else "train"

    rng = random.Random(seed)
    img, secrets, hard_negs, policy_profile = renderer(
        rng, width, height, font_path
    )
    record: dict[str, Any] = {
        "id": sample_id,
        "split": resolved_split,
        "template": template,
        "width": width,
        "height": height,
        "policy_profile": policy_profile,
        "secrets": secrets,
        "hard_negatives": hard_negs,
    }
    return img, record


def generate_dataset(
    output_dir: str | Path,
    count: int = 12,
    seed: int = 42,
    width: int = 1280,
    height: int = 720,
    templates: Sequence[str] | None = None,
    font_path: str | None = None,
    split: str = "train",
    mixed_highres: bool = False,
) -> list[dict[str, Any]]:
    """Generate `count` synthetic screen PNGs and a `samples.jsonl` manifest.

    Args:
        split: ``"train"`` (default), ``"train_v2"``, ``"train_v3"``, or strictly disjoint ``"ood_val"``.
        mixed_highres: If True, alternates crisp high-res (1440x900) and (1600x900) frames.
    """
    if split not in SPLIT_TEMPLATES:
        raise ValueError(f"Unknown split {split!r}; choose from {sorted(SPLIT_TEMPLATES)}")

    split_registry = SPLIT_TEMPLATES[split]
    if templates is not None:
        template_list = list(templates)
        for tpl in template_list:
            if tpl not in split_registry:
                raise ValueError(
                    f"Template {tpl!r} does not belong to split={split!r}; "
                    f"allowed: {sorted(split_registry)}"
                )
    elif split == "train_v3":
        template_list = list(_TRAIN_V3_SCHEDULE)
    else:
        template_list = list(split_registry.keys())

    out_path = Path(output_dir)
    images_dir = out_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    id_prefix = {
        "ood_val": "oodval",
        "train_v2": "trainv2",
        "train_v3": "trainv3",
    }.get(split, "synth")
    records: list[dict[str, Any]] = []

    for idx in range(count):
        tpl = template_list[idx % len(template_list)]
        sample_id = f"{id_prefix}_{idx:04d}_{tpl}"
        cur_w, cur_h = ((1440, 900) if idx % 2 == 0 else (1600, 900)) if mixed_highres else (width, height)
        img, record = generate_sample(
            sample_id=sample_id,
            template=tpl,
            seed=seed + idx,
            width=cur_w,
            height=cur_h,
            font_path=font_path,
            split=split,
        )
        img_rel = Path("images") / f"{sample_id}.png"
        img.save(out_path / img_rel, format="PNG")
        record["image_path"] = str(img_rel).replace("\\", "/")
        records.append(record)

    manifest_path = out_path / "samples.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def apply_redaction_overlay(
    image: Image.Image,
    boxes: Sequence[RedactionBox | dict[str, Any]],
    fill_color: tuple[int, int, int] = (18, 22, 28),
    text_color: tuple[int, int, int] = (120, 235, 165),
    font_path: str | None = None,
) -> Image.Image:
    """Return a copy of `image` with opaque typed placeholder badges drawn over boxes."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    width, height = out.size
    font = _load_font(14, font_path)

    for item in boxes:
        if isinstance(item, RedactionBox):
            bbox: BBox = item.bbox_2d
            token = item.placeholder
        else:
            b = item["bbox_2d"]
            bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            token = str(item.get("placeholder", "[[REDACTED#1]]"))

        px1 = int(round((bbox[0] / 1000.0) * width))
        py1 = int(round((bbox[1] / 1000.0) * height))
        px2 = int(round((bbox[2] / 1000.0) * width))
        py2 = int(round((bbox[3] / 1000.0) * height))

        draw.rectangle([px1, py1, px2, py2], fill=fill_color, outline=text_color, width=1)
        draw.text((px1 + 4, py1 + 2), token, fill=text_color, font=font)

    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic ScreenGuard-VLM screens.")
    parser.add_argument("--out", type=str, default="data/synth", help="Output directory")
    parser.add_argument("--count", type=int, default=12, help="Number of screens to generate")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--width", type=int, default=1280, help="Image width in pixels")
    parser.add_argument("--height", type=int, default=720, help="Image height in pixels")
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=sorted(SPLIT_TEMPLATES),
        help="Dataset split: 'train', 'train_v2', 'train_v3', or strictly disjoint 'ood_val'",
    )
    parser.add_argument(
        "--mixed-highres",
        action="store_true",
        help="Alternate 1440x900 and 1600x900 high-resolution frames",
    )
    args = parser.parse_args(argv)

    records = generate_dataset(
        output_dir=args.out,
        count=args.count,
        seed=args.seed,
        width=args.width,
        height=args.height,
        split=args.split,
        mixed_highres=args.mixed_highres,
    )
    print(f"Generated {len(records)} ({args.split}) samples -> {Path(args.out) / 'samples.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
