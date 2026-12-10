# ScreenGuard-VLM — Pareto LoRA Merge Sweep & Balanced Polish

- **Base Model**: `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (4-bit NF4)
- **GPU**: `NVIDIA L4` (22.03 GB) | **Max Image Edge**: `1024px`
- **Adapters Merged**: `run1_rl` (Run 1 SFT+GRPO) × `v2_sft` (v2 SFT LoRA) & `v2_rl` (v2 SFT+GRPO) — 100% exact LoRA key/shape alignment (`r=16`, `alpha=32`)
- **Frozen OOD Eval**: `data/devscreenpii_val/samples.jsonl` (100 strictly OOD frames, 4 unseen UI templates — UNTOUCHED)

## Full 100-Frame Frozen OOD Pareto Comparison

| Model / Checkpoint | N | Region Zero-Leak | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot (Run 1 Ref) | 100 | 0.1800 | 0.7038 | 0.7061 | 0.7032 | 0.1360 | 1.178% | 1.0000 | 0.6700 |
| Run 1 SFT+GRPO (Ref) | 100 | 0.5700 | 0.8874 | 0.8439 | 0.8989 | 0.2107 | 0.503% | 1.0000 | 0.7735 |
| v2 SFT LoRA (Ref) | 100 | 0.2400 | 0.7708 | 0.9886 | 0.7305 | 0.0053 | 0.054% | 1.0000 | 0.7996 |
| v2 SFT+GRPO (Ref) | 100 | 0.2200 | 0.7560 | 0.9912 | 0.7137 | 0.0027 | 0.061% | 1.0000 | 0.7902 |
| Merge #1: `r1rl_v2sft_ties_40_60` (ties [0.4, 0.6]) | 100 | 0.4600 | 0.8835 | 0.9345 | 0.8716 | 0.0747 | 0.295% | 1.0000 | 0.8541 |
| Merge #2: `r1rl_v2sft_lin_40_60` (linear [0.4, 0.6]) | 100 | 0.5200 | 0.8662 | 0.9352 | 0.8505 | 0.0720 | 0.181% | 1.0000 | 0.8310 |
| Balanced GRPO-50 Polish (`r1rl_v2sft_ties_40_60_grpo50_polish`) | 100 | 0.3600 | 0.8606 | 0.9434 | 0.8421 | 0.0640 | 0.266% | 1.0000 | 0.8413 |

## Overall Winner: `r1rl_v2sft_ties_40_60` (`best_pure_merge`)
- **vs Run 1 SFT+GRPO**: Zero-Leak `-11.00 pp`, F2 `-0.39 pp`, Hard-Neg FRR `-13.60 pp`, Oversmash `-0.208 pp`, Mean RLVR Reward `+0.0806`
- **vs v2 SFT LoRA**: Zero-Leak `+22.00 pp`, F2 `+11.27 pp`, Hard-Neg FRR `+6.94 pp`, Mean RLVR Reward `+0.0545`

## Per-Template OOD Breakdown (r1rl_v2sft_ties_40_60)

| Template | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ood_bank_statement` | 0.5200 | 0.9083 | 1.0000 | 0.8880 | 0.0000 | 0.142% | 0.9244 |
| `ood_billing_table` | 0.7600 | 0.9196 | 0.8095 | 0.9520 | 0.3733 | 0.768% | 0.7477 |
| `ood_light_devtools` | 0.2800 | 0.8071 | 1.0000 | 0.7700 | 0.0000 | 0.121% | 0.8413 |
| `ood_support_console` | 0.2800 | 0.8799 | 0.9907 | 0.8560 | 0.0000 | 0.147% | 0.9029 |

## Stage 1 Sweep: 24-Frame Stratified OOD Screen (6 frames × 4 unseen templates)

| Config | Pair | Method | Weights | Zero-Leak | F2@0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | Mean RLVR Reward |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r1rl_v2sft_lin_70_30` | `run1_rl + v2_sft` | linear | `[0.7, 0.3]` | 0.7083 | 0.9107 | 0.9043 | 0.9123 | 0.1222 | 0.293% | 0.8401 |
| `r1rl_v2sft_lin_60_40` | `run1_rl + v2_sft` | linear | `[0.6, 0.4]` | 0.6250 | 0.8995 | 0.9189 | 0.8947 | 0.1000 | 0.238% | 0.8440 |
| `r1rl_v2sft_lin_50_50` | `run1_rl + v2_sft` | linear | `[0.5, 0.5]` | 0.6250 | 0.8881 | 0.9346 | 0.8772 | 0.0778 | 0.174% | 0.8464 |
| `r1rl_v2sft_lin_40_60` | `run1_rl + v2_sft` | linear | `[0.4, 0.6]` | 0.5000 | 0.8649 | 0.9697 | 0.8421 | 0.0333 | 0.099% | 0.8531 |
| `r1rl_v2sft_lin_30_70` | `run1_rl + v2_sft` | linear | `[0.3, 0.7]` | 0.4167 | 0.8530 | 0.9895 | 0.8246 | 0.0111 | 0.061% | 0.8584 |
| `r1rl_v2sft_ties_60_40` | `run1_rl + v2_sft` | ties (d=0.7) | `[0.6, 0.4]` | 0.4583 | 0.8777 | 0.9167 | 0.8684 | 0.0778 | 0.285% | 0.8486 |
| `r1rl_v2sft_ties_50_50` | `run1_rl + v2_sft` | ties (d=0.7) | `[0.5, 0.5]` | 0.4167 | 0.8676 | 0.9417 | 0.8509 | 0.0556 | 0.239% | 0.8528 |
| `r1rl_v2sft_ties_40_60` | `run1_rl + v2_sft` | ties (d=0.7) | `[0.4, 0.6]` | 0.4167 | 0.8855 | 0.9612 | 0.8684 | 0.0333 | 0.199% | 0.8830 |
| `r1rl_v2rl_lin_60_40` | `run1_rl + v2_rl` | linear | `[0.6, 0.4]` | 0.6250 | 0.8922 | 0.9182 | 0.8860 | 0.1000 | 0.244% | 0.8362 |
| `r1rl_v2rl_lin_50_50` | `run1_rl + v2_rl` | linear | `[0.5, 0.5]` | 0.5833 | 0.8750 | 0.9423 | 0.8596 | 0.0667 | 0.170% | 0.8397 |
