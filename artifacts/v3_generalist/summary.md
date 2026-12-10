# ScreenGuard-VLM v3 — Generalist Desktop Privacy Upgrade

- **Base Model**: `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (`backend=unsloth`, `4bit=True`, LoRA `r=32, alpha=64`)
- **GPU**: `NVIDIA L4` (22.03 GB) | **Max Image Edge**: `1536px`
- **Anti-Benchmaxxing Guarantee**: Trained 100% on freshly synthesized `data/train_v3` (700 high-res `1440x900`/`1600x900` frames across 9 synthetic templates, ~11% clean negatives). **ZERO** `screenpipe/screenleak` images, annotations, name lists, or app screenshots were ever used in training or tuning.
- **Frozen DevScreenPII-v0**: `data/devscreenpii_val/samples.jsonl` (`n=100`, 4 unseen templates) — **100% UNTOUCHED**.

## 1. Frozen `DevScreenPII-v0` Benchmark (`n=100`, Strictly OOD)

| Model / Stage | Region Zero-Leak | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-VL-4B (Zero-Shot) | 0.1800 | 0.7038 | 0.7061 | 0.7032 | 0.1360 | 1.178% | 1.0000 | 0.6700 |
| Run 1 SFT+GRPO | 0.5700 | 0.8874 | 0.8439 | 0.8989 | 0.2107 | 0.503% | 1.0000 | 0.7735 |
| v2 SFT LoRA | 0.2400 | 0.7708 | 0.9886 | 0.7305 | 0.0053 | 0.054% | 1.0000 | 0.7996 |
| TIES Champion (r1rl_v2sft_ties_40_60) | 0.4600 | 0.8835 | 0.9345 | 0.8716 | 0.0747 | 0.295% | 1.0000 | 0.8541 |
| **v3 Generalist SFT (`1536px`)** | 0.3000 | 0.7862 | 0.9116 | 0.7600 | 0.0027 | 0.058% | 1.0000 | 0.8116 |
| **v3 Generalist SFT + GRPO (`1536px`)** | 0.4100 | 0.8233 | 0.8991 | 0.8063 | 0.0053 | 0.082% | 1.0000 | 0.8387 |

## 2. Strictly Zero-Shot `screenpipe/screenleak` Sample-30 Benchmark (`n=30`, Official Scoring)

| Model / Adapter | Local | Region ZL | Strict ZL | Span Recall (133) | Clean-Neg Oversmash | Avg Neg FP | p50 (ms) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| gemini-4-neon (API) | API | 56.0% | 52.0% | 83.5% | 0.0% | 0.00 | 10723 |
| claude-opus-5-5 (API) | API | 52.0% | 44.0% | 85.0% | 0.0% | 0.00 | 8018 |
| gpt-6.2-astra (API) | API | 52.0% | 20.0% | 79.7% | 0.0% | 0.00 | 6380 |
| **ScreenGuard-VLM v3 SFT+GRPO (`desktop_privacy`, 1536px)** | Local | 48.0% | 32.0% | 80.5% | 0.0% | 0.00 | 14927 |
| **ScreenGuard-VLM v3 SFT (`desktop_privacy`, 1536px)** | Local | 44.0% | 28.0% | 78.2% | 0.0% | 0.00 | 11776 |
| gemma_4_31b (Local 31B) | Local | 44.0% | 28.0% | 73.7% | 0.0% | 0.00 | 50435 |
| rfdetr (screenpipe tiled, Local) | Local | 36.0% | 24.0% | 79.7% | 60.0% | 1.80 | 3351 |
| rfdetr_1pass (Local) | Local | 32.0% | 24.0% | 78.2% | 20.0% | 0.60 | 701 |
| ocr_gliner2 (Local) | Local | 28.0% | 24.0% | 66.9% | 100.0% | 5.60 | 1887 |
| gemini_flash_lite (API) | API | 24.0% | 12.0% | 72.9% | 0.0% | 0.00 | 2525 |
| ScreenGuard Run 1 RL (native 1024px) | Local | 8.0% | 4.0% | 26.3% | 0.0% | 0.00 | 2514 |
| Base Qwen3-VL-4B (native 1024px) | Local | 8.0% | 0.0% | 21.8% | 0.0% | 0.00 | 1775 |
| ScreenGuard TIES Champion (native 1536px) | Local | 4.0% | 4.0% | 33.1% | 0.0% | 0.00 | 2741 |

## 3. Per-Category Zero-Shot Region Recall on `screenpipe/screenleak` (All 9 Categories)

| Category | N | TIES Champion (1536px) | `v3_sft` | `v3_rl` |
|---|---:|---:|---:|---:|
| `private_person` | 60 | 6.7% | 65.0% | 70.0% |
| `private_email` | 22 | 86.4% | 100.0% | 100.0% |
| `secret` | 11 | 72.7% | 100.0% | 100.0% |
| `private_company` | 10 | 0.0% | 80.0% | 80.0% |
| `private_url` | 9 | 33.3% | 88.9% | 100.0% |
| `private_phone` | 6 | 100.0% | 100.0% | 100.0% |
| `private_repo` | 6 | 0.0% | 50.0% | 33.3% |
| `private_channel` | 5 | 0.0% | 80.0% | 80.0% |
| `private_address` | 4 | 100.0% | 75.0% | 75.0% |
