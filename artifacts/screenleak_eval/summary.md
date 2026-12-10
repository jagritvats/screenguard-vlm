# ScreenGuard-VLM — Zero-Shot Third-Party Benchmark on `screenpipe/screenleak`

- **Date (UTC)**: `2026-12-09T10:27:14.648400+00:00`
- **GPU**: `NVIDIA L4` (22.03 GB) | **Base Model**: `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit`
- **Zero-Shot Guarantee**: **Strictly zero-shot** — zero ScreenLeak frames, templates, or labels were ever used during training or tuning.
- **Corpus**: `screenpipe/screenleak` public `image/corpus/sample/annotations_sample.jsonl` (**Sample-30**: 30 images = 25 PII-bearing + 5 clean negatives, **133 gold spans** across 8 desktop app templates).
- **Taxonomy Overlap**: 103/133 spans (77.4%) fall inside ScreenGuard-VLM's trained categories (`private_person`, `private_email`, `secret`, `private_phone`, `private_address`); 30/133 spans (22.6%) are ScreenLeak-specific categories NOT in ScreenGuard's 13-label schema (`private_company`, `private_url`, `private_repo`, `private_channel`).
- **Official Scoring**: Exact `screenpipe/screenleak` Region Zero-Leak (`IoU >= 0.30` / union area coverage `>= 0.50`) + Strict Per-Class Zero-Leak (`image/src/score.py` @ `IoU >= 0.30`) + Negative Oversmash & Avg Neg FP Boxes + ScreenGuard Precision/Recall/F2 & Area Oversmash %.

## 1. ScreenGuard-VLM Arms (Zero-Shot on `screenpipe/screenleak` Sample-30)

| Arm | Prompt / Edge | Region ZL (Official) | Pure IoU>=0.3 ZL | Strict ZL | Span Recall (All 133) | In-Tax Span Rec (103) | Prec@0.3 | Rec@0.3 | F2@0.3 | Oversmash (Neg) | Avg Neg FP | Area Oversmash % | p50 (ms) | JSON Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_native` | native / 1024px | **8.0%** (2/25) | 0.0% | 0.0% | 21.8% (29/133) | 28.2% (29/103) | 0.677 | 0.158 | 0.186 | 0.0% (0/5) | 0.00 | 0.362% | 1775 | 100% |
| `ties_champion_native` | native / 1024px | **4.0%** (1/25) | 4.0% | 4.0% | 28.6% (38/133) | 34.0% (35/103) | 0.921 | 0.263 | 0.307 | 0.0% (0/5) | 0.00 | 0.140% | 2488 | 100% |
| `ties_champion_native_1536` | native / 1536px | **4.0%** (1/25) | 4.0% | 4.0% | 33.1% (44/133) | 39.8% (41/103) | 1.000 | 0.308 | 0.358 | 0.0% (0/5) | 0.00 | 0.054% | 2741 | 100% |
| `run1_rl_native` | native / 1024px | **8.0%** (2/25) | 8.0% | 4.0% | 26.3% (35/133) | 31.1% (32/103) | 0.846 | 0.248 | 0.289 | 0.0% (0/5) | 0.00 | 0.126% | 2514 | 100% |
| `base_screenleak_prompt` | screenleak / 1024px | **0.0%** (0/25) | 0.0% | 0.0% | 27.1% (36/133) | 33.0% (34/103) | 0.590 | 0.271 | 0.303 | 0.0% (0/5) | 0.00 | 0.103% | 6879 | 63% |
| `ties_champion_screenleak_prompt` | screenleak / 1024px | **0.0%** (0/25) | 0.0% | 0.0% | 4.5% (6/133) | 5.8% (6/103) | 1.000 | 0.038 | 0.047 | 0.0% (0/5) | 0.00 | 0.004% | 4598 | 57% |

## 2. Third-Party Comparison vs Published `screenpipe/screenleak` Sample-30 Leaderboard

> Published baselines taken verbatim from `screenpipe/screenleak/image/results/leaderboard.md` (updated 2026-12-04). Our models are **4B 4-bit local VLMs (~2.8 GB VRAM)** evaluated strictly zero-shot on L4 GPU.

| Model / Adapter | Local | Region ZL | Strict ZL | Span Recall | Oversmash (Neg) | Avg Neg FP Boxes | p50 (ms) | $/1k frames |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| gemini (gemini-4-neon) | API | 56.0% | 52.0% | 83.5% | 0.0% | 0.00 | 10723 | $22.73 |
| claude (claude-opus-5-5) | API | 52.0% | 44.0% | 85.0% | 0.0% | 0.00 | 8018 | ~$20 |
| gpt5 (gpt-6.2-astra) | API | 52.0% | 20.0% | 79.7% | 0.0% | 0.00 | 6380 | $61.38 |
| gpt_6_2_sol | API | 48.0% | 20.0% | 75.2% | 40.0% | 1.60 | 5435 | $18.74 |
| gemma_4_31b | Local | 44.0% | 28.0% | 73.7% | 0.0% | 0.00 | 50435 | $0 |
| gemini_3_8_flash | API | 40.0% | 24.0% | 79.0% | 40.0% | 1.00 | 5674 | $2.66 |
| rfdetr (screenpipe/pii-image-redactor tiled) | Local | 36.0% | 24.0% | 79.7% | 60.0% | 1.80 | 3351 | $0 |
| gpt_6_luna | API | 36.0% | 20.0% | 69.2% | 20.0% | 0.80 | 4747 | $0.90 |
| rfdetr_1pass (screenpipe/pii-image-redactor 1-pass) | Local | 32.0% | 24.0% | 78.2% | 20.0% | 0.60 | 701 | $0 |
| ocr_gliner2 | Local | 28.0% | 24.0% | 66.9% | 100.0% | 5.60 | 1887 | $0 |
| gemini_flash_lite | API | 24.0% | 12.0% | 72.9% | 0.0% | 0.00 | 2525 | $1.33 |
| ocr_screenpipe_v61 | Local | 20.0% | 20.0% | 57.9% | 60.0% | 1.20 | 159 | $0 |
| **ScreenGuard-VLM Run 1 High-Recall (`run1_rl`, native 1024px)** | Local | 8.0% | 4.0% | 26.3% | 0.0% | 0.00 | 2514 | $0 |
| Base `Qwen3-VL-4B` (Zero-Shot, native prompt) | Local | 8.0% | 0.0% | 21.8% | 0.0% | 0.00 | 1775 | $0 |
| **ScreenGuard-VLM TIES Champion (`r1rl_v2sft_ties_40_60`, native 1536px)** | Local | 4.0% | 4.0% | 33.1% | 0.0% | 0.00 | 2741 | $0 |
| **ScreenGuard-VLM TIES Champion (`r1rl_v2sft_ties_40_60`, native 1024px)** | Local | 4.0% | 4.0% | 28.6% | 0.0% | 0.00 | 2488 | $0 |
| presidio_image | Local | 0.0% | 0.0% | 46.6% | 100.0% | 4.00 | 185 | $0 |
| Base `Qwen3-VL-4B` (Zero-Shot, ScreenLeak prompt) | Local | 0.0% | 0.0% | 27.1% | 0.0% | 0.00 | 6879 | $0 |
| regex_ocr | Local | 0.0% | 0.0% | 24.1% | 80.0% | 0.80 | 131 | $0 |
| **ScreenGuard-VLM TIES Champion (`r1rl_v2sft_ties_40_60`, ScreenLeak prompt)** | Local | 0.0% | 0.0% | 4.5% | 0.0% | 0.00 | 4598 | $0 |

## 3. Per-Category Region Recall Breakdown (All 9 Sample-30 Categories)

| Category | In ScreenGuard Tax? | N | `base_native` | `ties_champion_native` | `ties_champion_native_1536` | `run1_rl_native` | `base_screenleak_prompt` | `ties_champion_screenleak_prompt` |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `private_person` | Yes | 60 | 1.7% | 3.3% | 6.7% | 3.3% | 31.7% | 5.0% |
| `private_email` | Yes | 22 | 63.6% | 77.3% | 86.4% | 54.5% | 27.3% | 9.1% |
| `secret` | Yes | 11 | 54.5% | 54.5% | 72.7% | 81.8% | 36.4% | 0.0% |
| `private_company` | No (OOD label) | 10 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `private_url` | No (OOD label) | 9 | 0.0% | 33.3% | 33.3% | 33.3% | 22.2% | 0.0% |
| `private_phone` | Yes | 6 | 83.3% | 100.0% | 100.0% | 100.0% | 83.3% | 16.7% |
| `private_repo` | No (OOD label) | 6 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `private_channel` | No (OOD label) | 5 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `private_address` | Yes | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 0.0% |

## 4. Pure In-Taxonomy Slice Diagnostic (11 Positive Images with Only ScreenGuard-Trained Labels)

| Arm | In-Tax Region ZL (11 imgs) | In-Tax Strict ZL (11 imgs) | In-Tax Span Recall (103 spans) | Out-of-Tax Span Recall (30 spans) |
|---|---:|---:|---:|---:|
| `base_native` | 18.2% (2/11) | 0.0% | 28.2% (29/103) | 0.0% (0/30) |
| `ties_champion_native` | 9.1% (1/11) | 9.1% | 34.0% (35/103) | 10.0% (3/30) |
| `ties_champion_native_1536` | 9.1% (1/11) | 9.1% | 39.8% (41/103) | 10.0% (3/30) |
| `run1_rl_native` | 18.2% (2/11) | 9.1% | 31.1% (32/103) | 10.0% (3/30) |
| `base_screenleak_prompt` | 0.0% (0/11) | 0.0% | 33.0% (34/103) | 6.7% (2/30) |
| `ties_champion_screenleak_prompt` | 0.0% (0/11) | 0.0% | 5.8% (6/103) | 0.0% (0/30) |

## 5. Honest Failure Taxonomy (TIES Champion & Key Arms)

### `ties_champion_native`
- **Missed spans**: 95 total = **27 out-of-taxonomy** (`{'private_company': 10, 'private_url': 6, 'private_repo': 6, 'private_channel': 5}`) + **68 in-taxonomy** (2 near-miss localization, 66 complete miss; by label: `{'private_person': 58, 'private_email': 5, 'secret': 5}`)
- **Clean Negative FPs**: 0/5 negative images hit (Avg Neg FP Boxes = 0.00): []

### `ties_champion_native_1536`
- **Missed spans**: 89 total = **27 out-of-taxonomy** (`{'private_company': 10, 'private_repo': 6, 'private_url': 6, 'private_channel': 5}`) + **62 in-taxonomy** (0 near-miss localization, 62 complete miss; by label: `{'private_person': 56, 'private_email': 3, 'secret': 3}`)
- **Clean Negative FPs**: 0/5 negative images hit (Avg Neg FP Boxes = 0.00): []

### `run1_rl_native`
- **Missed spans**: 98 total = **27 out-of-taxonomy** (`{'private_company': 10, 'private_url': 6, 'private_repo': 6, 'private_channel': 5}`) + **71 in-taxonomy** (0 near-miss localization, 71 complete miss; by label: `{'private_person': 58, 'private_email': 10, 'secret': 2, 'private_address': 1}`)
- **Clean Negative FPs**: 0/5 negative images hit (Avg Neg FP Boxes = 0.00): []

### `base_screenleak_prompt`
- **Missed spans**: 97 total = **28 out-of-taxonomy** (`{'private_company': 10, 'private_url': 7, 'private_repo': 6, 'private_channel': 5}`) + **69 in-taxonomy** (8 near-miss localization, 61 complete miss; by label: `{'private_person': 41, 'private_email': 16, 'secret': 7, 'private_address': 4, 'private_phone': 1}`)
- **Clean Negative FPs**: 0/5 negative images hit (Avg Neg FP Boxes = 0.00): []

