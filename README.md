# ScreenGuard-VLM

**Apache-2.0 Policy-Conditioned Visual Secret & PII Firewall VLM (2B–4B)** trained with Reinforcement Learning with Verifiable Rewards (Unsloth GRPO) for local developer workflows, document redaction, and pre-cloud Computer-Use Agents (CUA).

> **Not** a 30 FPS dumb video blurrer. ScreenGuard-VLM is a **high-resolution, context-aware visual firewall** that separates real secrets from developer lookalikes and replaces them with **reversible typed placeholders** so downstream cloud agents stay functional.

---

## Why ScreenGuard-VLM? (2026 Positioning)

| Capability | `screenpipe/pii-image-redactor` (RF-DETR) | `WebRedact` (YOLOv8) | Microsoft Presidio + OCR | Frontier Cloud VLMs | **ScreenGuard-VLM (2B–4B)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **License** | CC-BY-NC (Non-Commercial) | AGPL-3.0 | MIT | Proprietary | **Apache-2.0** |
| **Resolution / Small Terminal Text** | 512px (misses wrapped `.env` keys) | Fixed e-commerce crops | Fragile on dark-mode / wrapped lines | High | **High-Res Dynamic Tiling** |
| **Contextual Integrity (Hard Negatives)** | No (flags git SHAs / UUIDs) | E-commerce only | Regex false-positives on mock keys | Good, costly | **Trained via RLVR Hard-Neg Penalty** |
| **Reversible Typed Placeholders** | Black box blur | Blur only | Text-only | Manual | **`[[API_KEY#1]]` + Local Vault** |
| **100% Local Pre-Cloud Privacy** | Local | Local | Local | Leaks screen to cloud | **Local RTX 5070 Ti (Q4_K_M)** |

### Three Core Differentiators
1. **Contextual Integrity:** Distinguishes real secrets/PII (wrapped `.env` tokens, Stripe `sk_live_`, Slack DMs, scanned KYC/invoices, QR codes) from high-entropy developer hard negatives (40-char git SHAs, UUIDv4s, placeholder `sk_test_example` docs).
2. **Reversible Typed Placeholders (`[[API_KEY#1]]`, `[[EMAIL#2]]`):** Backed by a deterministic local `PlaceholderVault` so multi-turn cloud Computer-Use agents remain coherent without ever seeing raw credentials (uniting `PrivacyGuard` arXiv:2610.16778 + `RedactionBench`).
3. **High-Res Dynamic Tiling + Dual App Hooks:** Designed to plug directly into `omarchy-dolly` (`dolly/privacy.py`) for keyframe/editor redaction, `leaf` (`leaf/redact.py`) for local MuPDF smart PII redaction, and a standalone pre-cloud CUA privacy proxy.

---

## Quickstart

### 1. Run Tests
```bash
pytest
```

### 2. Generate Day-0 Synthetic Benchmark Screens
Creates dark-mode terminal/`.env`, Slack-style DM, and invoice/KYC PNGs with exact normalized `[0..1000]` secret boxes **and** planted hard-negative boxes:
```bash
python -m screenguard.compositor --count 12 --out data/synth --seed 42
```

### 3. Evaluate Predictions Against Ground Truth
```bash
python -m screenguard.eval --gt data/synth/samples.jsonl --pred data/synth/preds.jsonl
```

### 4. Train on Google Colab AI Ultra (A100 80GB / H100)
Open [`notebooks/colab_ultra_train.ipynb`](notebooks/colab_ultra_train.ipynb) in Google Colab AI Ultra to run:
1. SFT warm-start on `Qwen3-VL-4B-Instruct` (or `Gemma-4-E2B`)
2. RLVR `GRPOTrainer` using `screenguard.rewards`
3. Pre-registered evaluation gate (`screenguard.eval`)
4. `Q4_K_M` GGUF export for local RTX 5070 Ti inference

---

## Repository Layout
```text
screenguard-vlm/
├── README.md
├── PLAN.md                       # Architecture, benchmarks, stop gates, Dolly & Leaf hooks
├── pyproject.toml
├── notebooks/
│   └── colab_ultra_train.ipynb   # Colab Ultra A100/H100 SFT + GRPO + GGUF export
├── src/screenguard/
│   ├── __init__.py
│   ├── schema.py                 # RedactionBox, RedactionResult, PlaceholderVault, policies
│   ├── rewards.py                # Deterministic RLVR rewards (IoU, Hungarian, F2, HN, overblur)
│   ├── compositor.py             # Pillow synthetic screen generator + placeholder overlay
│   └── eval.py                   # Region Zero-Leak, Oversmash %, F2@0.5, Hard-Neg FRR
└── tests/
    └── test_screenguard.py
```
