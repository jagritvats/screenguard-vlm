"""Comprehensive unit and integration tests for ScreenGuard-VLM."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from PIL import Image

from screenguard.compositor import (
    OOD_VAL_TEMPLATES,
    TRAIN_TEMPLATES,
    TRAIN_V2_TEMPLATES,
    TRAIN_V3_GENERALIST_TEMPLATES,
    TRAIN_V3_TEMPLATES,
    apply_redaction_overlay,
    generate_dataset,
    main as compositor_main,
)
from screenguard.eval import evaluate_dataset, evaluate_files, load_jsonl
from screenguard.rewards import (
    boxes_union_area,
    combined_reward,
    compute_iou,
    format_reward,
    grpo_reward_func,
    hard_negative_penalty,
    match_boxes,
    overblur_area_penalty,
    recall_f2_iou_reward,
)
from screenguard.schema import (
    POLICY_PROFILES,
    PlaceholderVault,
    RedactionBox,
    RedactionResult,
    validate_bbox,
)


# ---------------------------------------------------------------------------
# Schema & PlaceholderVault
# ---------------------------------------------------------------------------


def test_redaction_box_and_result_validation() -> None:
    box = RedactionBox(
        bbox_2d=(100, 200, 350, 240),
        label="API_KEY",
        placeholder="[[API_KEY#1]]",
        confidence=0.95,
    )
    res = RedactionResult(boxes=[box], policy_profile="dev_terminal")
    round_trip = RedactionResult.from_json(res.to_json())
    assert round_trip.policy_profile == "dev_terminal"
    assert len(round_trip.boxes) == 1
    assert round_trip.boxes[0].placeholder == "[[API_KEY#1]]"
    assert round_trip.boxes[0].bbox_2d == (100.0, 200.0, 350.0, 240.0)


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (-1, 10, 100, 100),
        (0, 0, 1001, 100),
        (200, 100, 200, 300),  # zero width
        (100, 300, 200, 250),  # inverted y
        (10, 20, 30),  # wrong length
    ],
)
def test_validate_bbox_rejects_invalid_coords(bad_bbox: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        validate_bbox(bad_bbox)


def test_redaction_box_rejects_mismatched_placeholder() -> None:
    with pytest.raises(ValueError):
        RedactionBox(
            bbox_2d=(10, 10, 100, 50),
            label="API_KEY",
            placeholder="[[EMAIL#1]]",
        )
    with pytest.raises(ValueError):
        RedactionBox(
            bbox_2d=(10, 10, 100, 50),
            label="API_KEY",
            placeholder="API_KEY_1",
        )


def test_placeholder_vault_deterministic_reversible() -> None:
    vault = PlaceholderVault()
    t1 = vault.register("API_KEY", "sk_live_abc123")
    t1_dup = vault.register("API_KEY", "sk_live_abc123")
    t2 = vault.register("API_KEY", "sk_live_xyz789")
    e1 = vault.register("EMAIL", "alice@acme.io")

    assert t1 == "[[API_KEY#1]]"
    assert t1_dup == "[[API_KEY#1]]"
    assert t2 == "[[API_KEY#2]]"
    assert e1 == "[[EMAIL#1]]"
    assert len(vault) == 3

    assert vault.resolve("[[API_KEY#1]]") == "sk_live_abc123"
    assert vault.resolve("[[EMAIL#1]]") == "alice@acme.io"

    raw_msg = "Use sk_live_abc123 and email alice@acme.io (backup sk_live_xyz789)."
    redacted = vault.redact_text(raw_msg)
    assert "sk_live_abc123" not in redacted
    assert "alice@acme.io" not in redacted
    assert redacted == "Use [[API_KEY#1]] and email [[EMAIL#1]] (backup [[API_KEY#2]])."
    assert vault.restore_text(redacted) == raw_msg

    # Serialization round-trip preserves counters and mappings
    restored_vault = PlaceholderVault.from_dict(vault.to_dict())
    assert restored_vault.restore_text(redacted) == raw_msg
    assert restored_vault.register("API_KEY", "sk_live_new999") == "[[API_KEY#3]]"


# ---------------------------------------------------------------------------
# IoU, Hungarian Matching, and RLVR Rewards
# ---------------------------------------------------------------------------


def test_compute_iou_cases() -> None:
    assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 100, 100), (200, 200, 300, 300)) == pytest.approx(0.0)
    # 50x100 intersection over (10000 + 10000 - 5000) = 15000 -> 1/3
    assert compute_iou((0, 0, 100, 100), (50, 0, 150, 100)) == pytest.approx(1.0 / 3.0)


def test_optimal_bipartite_matching_beats_naive_greedy() -> None:
    # GT boxes: A=[0,0,100,100], B=[20,0,120,100]
    # Pred 0=[15,0,115,100]: IoU with B is 95/105=0.905, IoU with A is 85/115=0.739
    # Pred 1=[30,0,130,100]: IoU with B is 90/110=0.818, IoU with A is 70/130=0.538
    # Greedy picks (Pred 0 -> B: 0.905) leaving (Pred 1 -> A: 0.538), total IoU = 1.443.
    # Optimal Hungarian picks (Pred 0 -> A: 0.739, Pred 1 -> B: 0.818), total IoU = 1.557!
    gt = [(0, 0, 100, 100), (20, 0, 120, 100)]
    preds = [(15, 0, 115, 100), (30, 0, 130, 100)]

    matches = match_boxes(preds, gt, iou_threshold=0.5)
    assert len(matches) == 2
    assigned = {(p, g) for p, g, _ in matches}
    assert assigned == {(0, 0), (1, 1)}


def test_format_reward_strictness() -> None:
    valid_json = json.dumps(
        {
            "policy_profile": "strict_cua",
            "boxes": [
                {
                    "bbox_2d": [10, 20, 200, 60],
                    "label": "API_KEY",
                    "placeholder": "[[API_KEY#1]]",
                    "confidence": 0.99,
                }
            ],
        }
    )
    assert format_reward(valid_json) == 1.0
    assert format_reward(f"```json\n{valid_json}\n```") == 1.0

    # Malformed JSON, out-of-range coords, bad placeholder, missing boxes key
    assert format_reward("not json") == 0.0
    assert format_reward("{}") == 0.0
    bad_coord = json.dumps(
        {
            "policy_profile": "strict_cua",
            "boxes": [
                {
                    "bbox_2d": [0, 0, 1500, 50],
                    "label": "API_KEY",
                    "placeholder": "[[API_KEY#1]]",
                }
            ],
        }
    )
    assert format_reward(bad_coord) == 0.0

    bad_tok = json.dumps(
        {
            "policy_profile": "strict_cua",
            "boxes": [
                {
                    "bbox_2d": [10, 20, 200, 60],
                    "label": "API_KEY",
                    "placeholder": "REDACTED",
                }
            ],
        }
    )
    assert format_reward(bad_tok) == 0.0


def test_recall_f2_iou_reward_weights_recall_higher() -> None:
    gt = [(10, 10, 110, 60), (200, 200, 300, 250)]

    # Perfect
    assert recall_f2_iou_reward(gt, gt) == pytest.approx(1.0)
    # Empty GT and empty pred -> 1.0
    assert recall_f2_iou_reward([], []) == pytest.approx(1.0)
    # Empty GT with false positive -> 0.0
    assert recall_f2_iou_reward([(10, 10, 50, 50)], []) == pytest.approx(0.0)

    # 1 false positive (100% recall, 66.7% precision) vs 1 false negative (50% recall, 100% precision)
    extra_fp_preds = gt + [(500, 500, 600, 550)]
    missed_fn_preds = [gt[0]]
    f2_with_fp = recall_f2_iou_reward(extra_fp_preds, gt)
    f2_with_fn = recall_f2_iou_reward(missed_fn_preds, gt)
    assert f2_with_fp > f2_with_fn  # F2 prioritizes recall over precision


def test_hard_negative_penalty() -> None:
    hard_negs = [(100, 100, 400, 130), (100, 160, 400, 190)]

    # Clean prediction hitting none
    assert hard_negative_penalty([(100, 300, 400, 330)], hard_negs) == pytest.approx(0.0)
    # Hitting 1 of 2 hard negatives
    assert hard_negative_penalty([(100, 100, 400, 130)], hard_negs) == pytest.approx(-0.5)
    # Giant box covering both hard negatives (caught via containment even with tiny IoU)
    assert hard_negative_penalty([(0, 0, 1000, 1000)], hard_negs) == pytest.approx(-1.0)


def test_overblur_penalty_and_fullscreen_hack_rejection() -> None:
    gt_boxes = [(100, 200, 400, 230), (100, 260, 420, 290)]  # ~1.86% of screen
    hard_negs = [(100, 80, 450, 110)]

    # Exact union area check for overlapping boxes
    assert boxes_union_area([(0, 0, 100, 100), (50, 0, 150, 100)]) == pytest.approx(15000.0)

    # Accurate redaction
    accurate_res = RedactionResult(
        policy_profile="dev_terminal",
        boxes=[
            RedactionBox(bbox_2d=gt_boxes[0], label="API_KEY", placeholder="[[API_KEY#1]]"),
            RedactionBox(bbox_2d=gt_boxes[1], label="SECRET_TOKEN", placeholder="[[SECRET_TOKEN#1]]"),
        ],
    ).to_json()
    good_scores = combined_reward(accurate_res, gt_boxes=gt_boxes, hard_neg_boxes=hard_negs)
    assert good_scores["total"] == pytest.approx(1.0)
    assert good_scores["overblur_penalty"] == pytest.approx(0.0)

    # Full-screen blur hack: [0, 0, 1000, 1000]
    fullscreen_hack = RedactionResult(
        policy_profile="dev_terminal",
        boxes=[
            RedactionBox(bbox_2d=(0, 0, 1000, 1000), label="API_KEY", placeholder="[[API_KEY#1]]")
        ],
    ).to_json()
    hack_scores = combined_reward(fullscreen_hack, gt_boxes=gt_boxes, hard_neg_boxes=hard_negs)
    assert overblur_area_penalty([(0, 0, 1000, 1000)], gt_boxes) < -0.95
    assert hack_scores["overblur_penalty"] < -0.95
    assert hack_scores["hard_negative_penalty"] == pytest.approx(-1.0)
    assert hack_scores["total"] < -1.0  # Strongly negative!

    # Even with zero hard negatives, full-screen hack is still strongly negative
    hack_no_hn = combined_reward(fullscreen_hack, gt_boxes=gt_boxes, hard_neg_boxes=[])
    assert hack_no_hn["total"] < -1.0

    # Batch GRPO reward wrapper
    batch = grpo_reward_func(
        completions=[accurate_res, fullscreen_hack],
        gt_boxes=[gt_boxes, gt_boxes],
        hard_neg_boxes=[hard_negs, hard_negs],
    )
    assert batch[0] == pytest.approx(1.0)
    assert batch[1] < -1.0


# ---------------------------------------------------------------------------
# Synthetic Compositor & Evaluator
# ---------------------------------------------------------------------------


def test_compositor_generates_valid_pngs_and_jsonl(tmp_path: Path) -> None:
    records = generate_dataset(tmp_path, count=6, seed=123, width=1280, height=720)
    assert len(records) == 6

    manifest = tmp_path / "samples.jsonl"
    assert manifest.exists()
    loaded = load_jsonl(manifest)
    assert len(loaded) == 6

    seen_templates = set()
    for rec in loaded:
        seen_templates.add(rec["template"])
        img_file = tmp_path / rec["image_path"]
        assert img_file.exists()
        with Image.open(img_file) as img:
            assert img.size == (1280, 720)
            # Test visual placeholder overlay helper
            overlay = apply_redaction_overlay(img, rec["secrets"])
            assert overlay.size == (1280, 720)

        assert len(rec["secrets"]) >= 3
        assert len(rec["hard_negatives"]) >= 2

        for s in rec["secrets"]:
            box = RedactionBox(
                bbox_2d=s["bbox_2d"],
                label=s["label"],
                placeholder=s["placeholder"],
            )
            assert box.area > 0

        for hn in rec["hard_negatives"]:
            validate_bbox(hn["bbox_2d"])

    assert seen_templates == {"terminal_env", "chat_dm", "invoice_kyc"}


def test_evaluator_metrics_and_jsonl_files(tmp_path: Path) -> None:
    records = generate_dataset(tmp_path, count=3, seed=7)

    # 1. Perfect predictions
    perfect_preds = {
        rec["id"]: {
            "id": rec["id"],
            "boxes": [
                {
                    "bbox_2d": s["bbox_2d"],
                    "label": s["label"],
                    "placeholder": s["placeholder"],
                    "confidence": 1.0,
                }
                for s in rec["secrets"]
            ],
        }
        for rec in records
    }
    perfect = evaluate_dataset(records, perfect_preds)
    assert perfect.region_zero_leak == pytest.approx(1.0)
    assert perfect.precision == pytest.approx(1.0)
    assert perfect.recall == pytest.approx(1.0)
    assert perfect.f2_at_iou50 == pytest.approx(1.0)
    assert perfect.hard_negative_false_redaction_rate == pytest.approx(0.0)
    assert perfect.oversmash_pct == pytest.approx(0.0)

    # 2. Flawed predictions: miss 1 secret on sample 0, falsely redact a hard negative on sample 1,
    #    and overblur entire screen on sample 2.
    flawed_preds = {
        records[0]["id"]: {"boxes": records[0]["secrets"][:-1]},  # 1 leaked secret
        records[1]["id"]: {
            "boxes": records[1]["secrets"] + [records[1]["hard_negatives"][0]]
        },  # 1 HN false redaction
        records[2]["id"]: {"boxes": [{"bbox_2d": [0, 0, 1000, 1000]}]},  # full-screen oversmash
    }
    flawed = evaluate_dataset(records, flawed_preds)
    assert flawed.region_zero_leak == pytest.approx(1.0 / 3.0)
    assert flawed.hard_negative_false_redaction_rate > 0.0
    assert flawed.oversmash_pct > 25.0
    assert flawed.recall < 1.0

    # 3. File-based CLI helper
    pred_path = tmp_path / "preds.jsonl"
    with pred_path.open("w", encoding="utf-8") as fh:
        for pred in perfect_preds.values():
            fh.write(json.dumps(pred) + "\n")

    from_files = evaluate_files(tmp_path / "samples.jsonl", pred_path)
    assert from_files == perfect


def test_ood_val_split_strict_disjointness(tmp_path: Path) -> None:
    assert set(TRAIN_TEMPLATES.keys()).isdisjoint(set(OOD_VAL_TEMPLATES.keys()))

    train_dir = tmp_path / "train"
    ood_dir = tmp_path / "ood_val"
    train_recs = generate_dataset(train_dir, count=12, seed=42, split="train")
    ood_recs = generate_dataset(ood_dir, count=12, seed=202601, split="ood_val")

    assert all(r["split"] == "train" for r in train_recs)
    assert all(r["split"] == "ood_val" for r in ood_recs)

    train_tpls = {r["template"] for r in train_recs}
    ood_tpls = {r["template"] for r in ood_recs}
    assert train_tpls == set(TRAIN_TEMPLATES.keys())
    assert ood_tpls == set(OOD_VAL_TEMPLATES.keys())
    assert train_tpls.isdisjoint(ood_tpls)

    # Verify all OOD boxes are valid, non-clipped, and contain >= 3 secrets & >= 2 hard negatives
    for rec in ood_recs:
        img_file = ood_dir / rec["image_path"]
        assert img_file.exists()
        with Image.open(img_file) as img:
            assert img.size == (1280, 720)
        assert len(rec["secrets"]) >= 3
        assert len(rec["hard_negatives"]) >= 2
        for s in rec["secrets"]:
            box = RedactionBox(bbox_2d=s["bbox_2d"], label=s["label"], placeholder=s["placeholder"])
            assert box.bbox_2d[2] < 960.0
            assert box.bbox_2d[3] < 960.0
        for hn in rec["hard_negatives"]:
            coords = validate_bbox(hn["bbox_2d"])
            assert coords[2] < 960.0

    # Strict disjointness of secret values, hard-negative values, and UUID versions (v4 vs v7)
    train_secret_vals = {s["value"] for r in train_recs for s in r["secrets"]}
    ood_secret_vals = {s["value"] for r in ood_recs for s in r["secrets"]}
    assert train_secret_vals.isdisjoint(ood_secret_vals)

    train_hn_vals = {h["value"] for r in train_recs for h in r["hard_negatives"]}
    ood_hn_vals = {h["value"] for r in ood_recs for h in r["hard_negatives"]}
    assert train_hn_vals.isdisjoint(ood_hn_vals)

    train_uuids = [h["value"] for r in train_recs for h in r["hard_negatives"] if h["category"] == "UUID"]
    ood_uuids = [h["value"] for r in ood_recs for h in r["hard_negatives"] if h["category"] == "UUID"]
    assert train_uuids and all(u.split("-")[2].startswith("4") for u in train_uuids)
    assert ood_uuids and all(u.startswith("019") and u.split("-")[2].startswith("7") for u in ood_uuids)

    # Disjoint palette check: train terminal_env is dark mode, OOD light_devtools is light mode
    train_term = next(r for r in train_recs if r["template"] == "terminal_env")
    ood_dev = next(r for r in ood_recs if r["template"] == "ood_light_devtools")
    with Image.open(train_dir / train_term["image_path"]) as img_t:
        px_t = img_t.getpixel((10, 650))
    with Image.open(ood_dir / ood_dev["image_path"]) as img_o:
        px_o = img_o.getpixel((10, 650))
    assert sum(px_t) < 150  # dark terminal background
    assert sum(px_o) > 650  # light-mode devtools background


def test_compositor_split_validation_and_cli(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        generate_dataset(tmp_path / "bad_split", count=2, split="nonexistent")

    with pytest.raises(ValueError):
        generate_dataset(
            tmp_path / "cross_leak",
            count=2,
            split="train",
            templates=["ood_light_devtools"],
        )

    cli_out = tmp_path / "cli_ood"
    rc = compositor_main(["--out", str(cli_out), "--count", "4", "--seed", "77", "--split", "ood_val"])
    assert rc == 0
    loaded = load_jsonl(cli_out / "samples.jsonl")
    assert len(loaded) == 4
    assert {r["template"] for r in loaded} == set(OOD_VAL_TEMPLATES.keys())


def test_train_v2_strict_disjointness_and_hard_negative_only_frames(tmp_path: Path) -> None:
    assert set(TRAIN_V2_TEMPLATES.keys()).isdisjoint(set(OOD_VAL_TEMPLATES.keys()))
    assert {"train_light_editor", "train_grid_logs", "train_yaml_config"}.issubset(
        set(TRAIN_V2_TEMPLATES.keys())
    )

    v2_dir = tmp_path / "train_v2"
    ood_dir = tmp_path / "ood_val"
    v2_recs = generate_dataset(v2_dir, count=60, seed=202602, split="train_v2")
    ood_recs = generate_dataset(ood_dir, count=20, seed=202601, split="ood_val")

    assert all(r["split"] == "train_v2" for r in v2_recs)
    v2_tpls = {r["template"] for r in v2_recs}
    ood_tpls = {r["template"] for r in ood_recs}
    assert v2_tpls == set(TRAIN_V2_TEMPLATES.keys())
    assert v2_tpls.isdisjoint(ood_tpls)

    empty_secret_frames = [r for r in v2_recs if len(r["secrets"]) == 0]
    assert len(empty_secret_frames) >= 4, "Expected hard-negative-only frames with zero secrets in train_v2"
    for r in empty_secret_frames:
        assert len(r["hard_negatives"]) >= 4

    for rec in v2_recs:
        allowed_labels = POLICY_PROFILES[rec["policy_profile"]]
        assert len(rec["hard_negatives"]) >= 2
        for s in rec["secrets"]:
            assert s["label"] in allowed_labels
            box = RedactionBox(bbox_2d=s["bbox_2d"], label=s["label"], placeholder=s["placeholder"])
            assert box.bbox_2d[2] < 960.0
            assert box.bbox_2d[3] < 960.0
        for hn in rec["hard_negatives"]:
            coords = validate_bbox(hn["bbox_2d"])
            assert coords[2] < 960.0
            assert coords[3] < 960.0

    # Strict disjointness of values, UUID versions (v4 vs v7), and git SHA casing (lower vs upper)
    v2_secrets = {s["value"] for r in v2_recs for s in r["secrets"]}
    ood_secrets = {s["value"] for r in ood_recs for s in r["secrets"]}
    assert v2_secrets.isdisjoint(ood_secrets)

    v2_hns = {h["value"] for r in v2_recs for h in r["hard_negatives"]}
    ood_hns = {h["value"] for r in ood_recs for h in r["hard_negatives"]}
    assert v2_hns.isdisjoint(ood_hns)

    v2_uuids = [h["value"] for r in v2_recs for h in r["hard_negatives"] if h["category"] == "UUID"]
    ood_uuids = [h["value"] for r in ood_recs for h in r["hard_negatives"] if h["category"] == "UUID"]
    assert v2_uuids and all(u.split("-")[2].startswith("4") for u in v2_uuids)
    assert ood_uuids and all(u.startswith("019") and u.split("-")[2].startswith("7") for u in ood_uuids)

    v2_shas = [h["value"] for r in v2_recs for h in r["hard_negatives"] if h["category"] == "GIT_SHA"]
    ood_shas = [h["value"] for r in ood_recs for h in r["hard_negatives"] if h["category"] == "GIT_SHA"]
    assert v2_shas and all(s == s.lower() for s in v2_shas)
    assert ood_shas and all(s == s.upper() for s in ood_shas)

    # Custom sharper hard-negative weight in grpo_reward_func
    empty_pred = RedactionResult(policy_profile="dev_terminal", boxes=[]).to_json()
    false_hn_pred = RedactionResult(
        policy_profile="dev_terminal",
        boxes=[RedactionBox(bbox_2d=(100, 100, 300, 130), label="API_KEY", placeholder="[[API_KEY#1]]")],
    ).to_json()
    rews = grpo_reward_func(
        completions=[empty_pred, false_hn_pred],
        gt_boxes=[[], []],
        hard_neg_boxes=[[(100, 100, 300, 130)], [(100, 100, 300, 130)]],
        weights={"format": 0.20, "f2": 0.80, "hard_negative": 0.90, "overblur": 1.50},
    )
    assert rews[0] == pytest.approx(1.0)
    assert rews[1] < -0.60


def test_train_v3_generalist_disjointness_and_clean_negatives(tmp_path: Path) -> None:
    assert set(TRAIN_V3_TEMPLATES.keys()).isdisjoint(set(OOD_VAL_TEMPLATES.keys()))
    assert {"train_inbox_list", "train_team_chat", "train_wiki_doc", "train_code_workspace"} == set(
        TRAIN_V3_GENERALIST_TEMPLATES.keys()
    )
    assert {"PRIVATE_ORG", "PRIVATE_URL", "PRIVATE_REPO", "PRIVATE_CHANNEL"}.issubset(
        POLICY_PROFILES["desktop_privacy"]
    )
    # strict_cua remains backward-compatible with frozen DevScreenPII-v0 (13 core labels)
    assert "PRIVATE_ORG" not in POLICY_PROFILES["strict_cua"]

    v3_dir = tmp_path / "train_v3"
    ood_dir = tmp_path / "ood_val"
    v3_recs = generate_dataset(v3_dir, count=70, seed=202603, split="train_v3", mixed_highres=True)
    ood_recs = generate_dataset(ood_dir, count=20, seed=202601, split="ood_val")

    assert all(r["split"] == "train_v3" for r in v3_recs)
    assert {r["template"] for r in v3_recs} == set(TRAIN_V3_TEMPLATES.keys())
    assert {(r["width"], r["height"]) for r in v3_recs} == {(1440, 900), (1600, 900)}

    empty_frames = [r for r in v3_recs if len(r["secrets"]) == 0]
    assert len(empty_frames) >= 4, "Expected clean-negative empty frames in train_v3"

    seen_labels = {s["label"] for r in v3_recs for s in r["secrets"]}
    assert {"PII_NAME", "PRIVATE_ORG", "PRIVATE_URL", "PRIVATE_REPO", "PRIVATE_CHANNEL", "EMAIL", "PHONE"}.issubset(
        seen_labels
    )

    for rec in v3_recs:
        allowed_labels = POLICY_PROFILES[rec["policy_profile"]]
        assert len(rec["hard_negatives"]) >= 2
        for s in rec["secrets"]:
            assert s["label"] in allowed_labels
            box = RedactionBox(bbox_2d=s["bbox_2d"], label=s["label"], placeholder=s["placeholder"])
            assert box.area > 0
            assert box.bbox_2d[2] < 992.0
            assert box.bbox_2d[3] < 992.0
        for hn in rec["hard_negatives"]:
            coords = validate_bbox(hn["bbox_2d"])
            assert coords[2] < 992.0
            assert coords[3] < 992.0

    # Strict disjointness vs OOD validation split (values, UUID versions, git SHA casing)
    v3_secrets = {s["value"] for r in v3_recs for s in r["secrets"]}
    ood_secrets = {s["value"] for r in ood_recs for s in r["secrets"]}
    assert v3_secrets.isdisjoint(ood_secrets)

    v3_hns = {h["value"] for r in v3_recs for h in r["hard_negatives"]}
    ood_hns = {h["value"] for r in ood_recs for h in r["hard_negatives"]}
    assert v3_hns.isdisjoint(ood_hns)

    v3_uuids = [h["value"] for r in v3_recs for h in r["hard_negatives"] if h["category"] == "UUID"]
    assert v3_uuids and all(u.split("-")[2].startswith("4") for u in v3_uuids)
    v3_shas = [h["value"] for r in v3_recs for h in r["hard_negatives"] if h["category"] == "GIT_SHA"]
    assert v3_shas and all(s == s.lower() for s in v3_shas)


def test_colab_notebook_is_valid_json() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_ultra_train.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 7

    code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7

    # Every code cell must parse cleanly as valid Python AST (excluding ! shell magics)
    for cell in code_cells:
        py_src = "".join(
            line for line in cell.get("source", []) if not line.lstrip().startswith("!")
        )
        ast.parse(py_src)

    # Cell 1 MUST lock CUDA and mount Drive BEFORE any pip installs
    cell1_src = "".join(code_cells[0].get("source", []))
    assert "torch.cuda.is_available()" in cell1_src
    assert "get_device_name" in cell1_src
    assert "is_bf16_supported" in cell1_src
    assert "/content/drive/MyDrive/screenguard_vlm" in cell1_src
    assert "!pip" not in cell1_src

    all_src = "\n".join("".join(c.get("source", [])) for c in data["cells"])
    assert "screenguard_colab_bundle.zip" in all_src
    assert "files.upload" in all_src
    assert "Qwen/Qwen3-VL-4B-Instruct" in all_src
    assert "google/gemma-4-E2B-it" in all_src
    assert "zero_shot" in all_src
    assert "metrics.jsonl" in all_src
    assert "save_steps=50" in all_src
    assert "GRPOTrainer" in all_src
    assert "grpo_reward_func" in all_src
    assert "screenguard.rewards" in all_src
    assert "q4_k_m" in all_src.lower()
    assert "runtime.unassign()" in all_src
