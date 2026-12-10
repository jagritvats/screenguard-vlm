# ScreenGuard-VLM — Implementation & Research Plan

## 1. Mission & Product Scope

Build an **Apache-2.0, 2B–4B policy-conditioned visual secret & PII firewall VLM** (`Qwen3-VL-4B-Instruct` primary; `Gemma-4-E2B` compact fallback) that runs locally on a consumer GPU (RTX 5070 Ti 12 GB, `Q4_K_M` GGUF) and sits between local screens/documents and cloud LLMs or shared recordings.

**Explicit Non-Goal:** 30 FPS continuous desktop video blurring (already served by lightweight object detectors like `screenpipe/pii-image-redactor` RF-DETR at 512px). ScreenGuard-VLM targets **high-precision keyframe, screenshot, editor, PDF page, and CUA-turn redaction** where small text, wrapped secrets, and semantic context determine whether a leak happens.

---

## 2. Contextual Integrity Policy Schema

Every inference call takes `(image, policy_profile)` and returns strict JSON with normalized `[0..1000]` coordinates (`[x1, y1, x2, y2]`) and deterministic typed placeholders:

```json
{
  "policy_profile": "strict_cua",
  "boxes": [
    {
      "bbox_2d": [112, 240, 584, 268],
      "label": "API_KEY",
      "placeholder": "[[API_KEY#1]]",
      "confidence": 0.98
    }
  ]
}
```

### Policy Profiles
| Profile | Redact Targets | Explicit Allowlist (Hard Negatives) |
| :--- | :--- | :--- |
| `strict_cua` | `API_KEY`, `SECRET_TOKEN`, `PRIVATE_KEY`, `PASSWORD`, `EMAIL`, `PHONE`, `SSN`, `CREDIT_CARD`, `ADDRESS`, `PII_NAME`, `INVOICE_ID`, `QR_SECRET`, `CHAT_SECRET` | `GIT_SHA`, `UUID`, `MOCK_KEY`, `PLACEHOLDER_DOC`, `PUBLIC_URL`, `VERSION_HASH` |
| `dev_terminal` | `API_KEY`, `SECRET_TOKEN`, `PRIVATE_KEY`, `PASSWORD`, `CHAT_SECRET`, `EMAIL` | `GIT_SHA`, `UUID`, `MOCK_KEY`, `PLACEHOLDER_DOC`, `PUBLIC_URL`, `VERSION_HASH` |
| `document_kyc` | `EMAIL`, `PHONE`, `SSN`, `CREDIT_CARD`, `ADDRESS`, `PII_NAME`, `INVOICE_ID`, `QR_SECRET` | `UUID`, `PLACEHOLDER_DOC`, `PUBLIC_URL`, `VERSION_HASH` |

### Reversible Placeholder Vault
- Local in-memory / ephemeral-session `PlaceholderVault` maps `[[TYPE#N]] ↔ raw_value` deterministically (identical values within a session reuse the same token index).
- Cloud CUA agents see `[[API_KEY#1]]` rendered cleanly over the masked region and can refer to `[[API_KEY#1]]` in tool calls; the local proxy resolves tokens only at the trusted local execution boundary.

---

## 3. Data & Benchmark Plan (Synthetic + OOD)

### Training Data Mix
1. **Day-0 Synthetic Compositor (`screenguard.compositor`):** Programmatic dark/light-mode terminals, `.env` editors, Slack/Discord DMs, browser DevTools, and invoices/KYC forms with **pixel-exact ground-truth boxes** AND **planted hard negatives** (40-char git SHAs, UUIDv4s, `sk_test_example_*` docs, RFC-2606 example domains).
2. **High-Res Dynamic Tiling Crops:** 1440p/4K developer desktops tiled into overlapping high-DPI windows so 10–12pt monospace `.env` lines remain legible.
3. **Real-World / Public Document Augmentation:** Scanned receipts, forms, QR codes, and wrapped multi-line PEM/JWT blocks.

### Evaluation Benchmarks
| Benchmark | Split / Source | What It Tests |
| :--- | :--- | :--- |
| **DevScreenPII** *(new, Apache-2.0)* | Synthetic + real-capture dev holdout (IDEs, terminals, `.env`, Slack DMs, browser tabs) | Wrapped secrets + Hard-Negative False-Redaction Rate (git SHAs, UUIDs, mock docs) |
| **ScreenLeak** | OOD desktop screenshot privacy leakage benchmark | Zero-leak generalization on unseen OS themes & layouts |
| **WebPII** | OOD web / form / invoice PII screenshots | Cross-domain transfer to web forms, billing portals, and KYC docs |

---

## 4. Compute Split: Colab AI Ultra vs Local RTX 5070 Ti

| Workload | Hardware | Rationale |
| :--- | :--- | :--- |
| Synthetic dataset generation, unit tests, reward verification | Local CPU / RTX 5070 Ti (12 GB) | Fast iteration, zero cloud cost |
| High-res SFT warm-start (bf16 LoRA, `Qwen3-VL-4B-Instruct`) | **Google Colab AI Ultra (A100 80GB / H100)** | Vision-token sequence lengths need 40–80 GB VRAM for clean batching |
| RLVR GRPO (`num_generations=8`, verifiable IoU/F2/HN/overblur rewards) | **Google Colab AI Ultra (A100 80GB / H100)** | Multi-rollout GRPO requires high memory bandwidth + Drive checkpointing |
| GGUF `Q4_K_M` quantization & latency benchmarking | Local RTX 5070 Ti (12 GB) | Target runtime (~2.8–3.5 GB VRAM, <350 ms/keyframe) |

---

## 5. Phased Implementation & Pre-Registered Stop Gates

### Phase 0 — Day-0 Foundation *(Current)*
- Schema, `PlaceholderVault`, pure-Python deterministic RLVR rewards (`IoU`, Hungarian matching, `F2@0.5`, hard-negative penalty, exact union-area overblur penalty), Pillow synthetic compositor, evaluator CLI, Colab Ultra notebook, full pytest suite.
- **Gate 0:** All unit tests pass; reward function provably rejects the full-screen blur hack (`reward < 0`) and penalizes hard-negative false redactions.

### Phase 1 — SFT Warm-Start (Colab Ultra)
- Generate 5,000–10,000 multi-template screens + tiled crops (80/10/10 split).
- Train 1–2 epochs LoRA SFT on `Qwen3-VL-4B-Instruct` to lock strict JSON output and `[0..1000]` grounding.
- **Stop Gate 1:** Valid JSON format rate >= **98%**, F2@IoU>=0.5 >= **0.80** on `DevScreenPII` val. If unmet, fix data/prompt before spending GRPO compute.

### Phase 2 — RLVR GRPO Alignment (Colab Ultra)
- Train `GRPOTrainer` optimizing `combined_reward = 0.20*format + 0.50*F2@0.5 + 0.20*hard_neg_penalty + 0.25*overblur_penalty` (exact weights tuned on val).
- **Stop Gate 2 (Pre-Export Gate):**
  - `Region Zero-Leak` >= **92%** on `DevScreenPII` holdout
  - `F2@IoU>=0.5` >= **0.90**
  - `Hard-Negative False-Redaction Rate` <= **5%**
  - `Oversmash %` (non-secret screen area occluded) <= **4%**
  - Must beat zero-shot base `Qwen3-VL-4B-Instruct` by >= **+12pp Region Zero-Leak** and beat Presidio+OCR on wrapped dark-mode `.env` keys.

### Phase 3 — Quantization, Local Proxy & Dual App Integration
- Export `Q4_K_M` GGUF, verify <2% metric drop vs bf16 on RTX 5070 Ti.
- Wire into `omarchy-dolly`, `leaf`, and standalone CUA HTTP/MCP proxy.

---

## 6. Exact Integration Hook Specs (Phase 3 — Do Not Modify Host Repos Until Gate 2 Passes)

### Hook A: `omarchy-dolly` (`dolly/privacy.py`)
- **Purpose:** Keyframe & screenshot editor smart secret redaction before exporting tutorials/bug reports or sending frames to cloud vision models.
- **Proposed Contract:**
  ```python
  def redact_keyframe(
      image: PIL.Image.Image,
      policy: str = "dev_terminal",
      vault: PlaceholderVault | None = None,
      mode: Literal["placeholder", "blur", "solid"] = "placeholder",
  ) -> tuple[PIL.Image.Image, RedactionResult]: ...
  ```
- **Tiling Strategy:** Images > 1280px wide split into 2x2 overlapping tiles (10% overlap), boxes merged via class-aware NMS + coordinate remapping back to full-frame `[0..1000]`.
- **Fallback:** If local VLM server (`llama-server` / Ollama) is offline, degrade gracefully with explicit warning rather than silently leaking.

### Hook B: `leaf` (`leaf/redact.py`)
- **Purpose:** Local PyMuPDF (`fitz`) true PDF redaction (permanently removes underlying text/vector glyphs inside detected regions, not just visual overlays) for scanned KYC, invoices, and mixed text+image PDFs.
- **Proposed Contract:**
  ```python
  def detect_page_pii_boxes(
      page_image: PIL.Image.Image,
      page_width_pt: float,
      page_height_pt: float,
      policy: str = "document_kyc",
  ) -> list[tuple[fitz.Rect, str, str]]:  # (pdf_rect, label, placeholder)
      ...
  ```
- **Coordinate Mapping:** Normalized `[x1, y1, x2, y2]` in `[0..1000]` maps directly to MuPDF points via `(x / 1000 * page_width_pt, y / 1000 * page_height_pt)` with a configurable 1–2pt safety margin, then applied via `page.add_redact_annot(rect, text=placeholder)` + `page.apply_redactions()`.
