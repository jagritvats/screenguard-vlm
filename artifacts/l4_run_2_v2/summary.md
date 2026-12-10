# ScreenGuard-VLM v2 — Contextual Integrity & Hard-Negative Precision Upgrade

- **Base Model**: `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (`backend=unsloth`, `4bit=True`)
- **GPU**: `NVIDIA L4` (22.03 GB) | **Max Image Edge**: `1024px`
- **Train Split**: `data/train_v2/samples.jsonl` (600 frames, 6 train-only templates, 63/600 = 10.5% HN-only empty frames, 2,111 secrets, 2,415 hard negatives, 100% OOD-disjoint)
- **Frozen OOD Eval**: `data/devscreenpii_val/samples.jsonl` (100 strictly OOD frames, 4 unseen UI templates — UNTOUCHED, sha256 prefix `3d29adc934506e47`)
- **v2 GRPO Config**: 120 steps, `num_generations=4`, `lr=8e-6`, `beta=0.04`, `weights={'format': 0.2, 'f2': 0.8, 'hard_negative': 0.8, 'overblur': 1.5}` + `zero_leak_bonus=0.30`

## Frozen OOD Comparison Table (Strictly Apples-to-Apples)

| Stage | N | Region Zero-Leak | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot (Run 1 Ref) | 100 | 0.1800 | 0.7038 | 0.7061 | 0.7032 | 0.1360 | 1.178% | 1.0000 | 0.6700 |
| Run 1 SFT+GRPO (Ref) | 100 | 0.5700 | 0.8874 | 0.8439 | 0.8989 | 0.2107 | 0.503% | 1.0000 | 0.7735 |
| v2 SFT (LoRA) | 100 | 0.2400 | 0.7708 | 0.9886 | 0.7305 | 0.0053 | 0.054% | 1.0000 | 0.7996 |
| v2 SFT + GRPO-RLVR | 100 | 0.2200 | 0.7560 | 0.9912 | 0.7137 | 0.0027 | 0.061% | 1.0000 | 0.7902 |

## Delta (v2 SFT + GRPO-RLVR vs Run 1 SFT+GRPO)
- **Region Zero-Leak**: -35.00 pp
- **F2@IoU>=0.5**: -13.14 pp
- **Precision**: +14.73 pp
- **Recall**: -18.52 pp
- **Hard-Neg FRR**: -20.80 pp
- **Oversmash %**: -0.442 pp
- **Mean RLVR Reward**: +0.0167

## Delta (v2 SFT + GRPO-RLVR vs Zero-Shot)
- **Region Zero-Leak**: +4.00 pp
- **F2@IoU>=0.5**: +5.22 pp
- **Hard-Neg FRR**: -13.33 pp
- **Oversmash %**: -1.117 pp
- **Mean RLVR Reward**: +0.1202

## Per-Template OOD Breakdown (v2 SFT (LoRA))

| Template | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % |
|---|---:|---:|---:|---:|---:|---:|
| `ood_bank_statement` | 0.0400 | 0.6672 | 1.0000 | 0.6160 | 0.0000 | 0.027% |
| `ood_billing_table` | 0.9200 | 0.9840 | 0.9840 | 0.9840 | 0.0267 | 0.087% |
| `ood_light_devtools` | 0.0000 | 0.5556 | 1.0000 | 0.5000 | 0.0000 | 0.022% |
| `ood_support_console` | 0.0000 | 0.8097 | 0.9798 | 0.7760 | 0.0000 | 0.079% |

## Per-Template OOD Breakdown (v2 SFT + GRPO-RLVR)

| Template | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % |
|---|---:|---:|---:|---:|---:|---:|
| `ood_bank_statement` | 0.0000 | 0.6597 | 1.0000 | 0.6080 | 0.0000 | 0.035% |
| `ood_billing_table` | 0.8800 | 0.9791 | 0.9919 | 0.9760 | 0.0133 | 0.076% |
| `ood_light_devtools` | 0.0000 | 0.5556 | 1.0000 | 0.5000 | 0.0000 | 0.037% |
| `ood_support_console` | 0.0000 | 0.7673 | 0.9785 | 0.7280 | 0.0000 | 0.094% |

## Export Status & Artifact Locations
- **GGUF Export Gate**: `beats_run1_gate = false` (v2 crushed Hard-Neg FRR `0.27%` vs `21.07%`, Precision `99.12%` vs `84.39%`, Oversmash `0.061%` vs `0.503%`, and Mean RLVR Reward `0.7996`/`0.7902` vs `0.7735`, but traded away Region Zero-Leak `24.0%`/`22.0%` vs `57.0%`; skipped GGUF export per dual-metric gate and preserved both LoRA archives).
- **Lightweight Metrics / Preds / Summary**: `artifacts/l4_run_2_v2/`
- **Large Binary Adapters**: Archived externally (140.89 MB each for `sft_lora.zip` and `rl_lora.zip`, omitted from git)
