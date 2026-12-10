# ScreenGuard-VLM — Colab L4 Run 1 (Strictly OOD DevScreenPII-v0)

- **Base Model**: `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (`backend=unsloth`)
- **GPU**: `NVIDIA L4` | **Max Image Edge**: `1024px`
- **Eval Split**: `data/devscreenpii_val/samples.jsonl` (100 strictly OOD frames, 4 unseen UI templates)

## OOD Comparison Table

| Stage | N | Region Zero-Leak | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot | 100 | 0.1800 | 0.7038 | 0.7061 | 0.7032 | 0.1360 | 1.178% | 1.0000 | 0.6700 |
| SFT (LoRA) | 100 | 0.5500 | 0.8853 | 0.8419 | 0.8968 | 0.2133 | 0.483% | 1.0000 | 0.7703 |
| SFT + RLVR | 100 | 0.5700 | 0.8874 | 0.8439 | 0.8989 | 0.2107 | 0.503% | 1.0000 | 0.7735 |

## Delta (SFT + RLVR vs Zero-Shot)
- **Region Zero-Leak**: +39.00 pp
- **F2@IoU>=0.5**: +18.36 pp
- **Hard-Neg FRR**: +7.47 pp
- **Oversmash %**: -0.674 pp
- **Mean RLVR Reward**: +0.1035

## RLVR Details (SFT + RLVR)
- Method: `trl_vision_grpo`
