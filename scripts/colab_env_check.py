import os, shutil, subprocess, sys, torch

print("Python:", sys.version)
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print(f"VRAM: {props.total_memory / (1024**3):.2f} GB | BF16: {torch.cuda.is_bf16_supported()}")
out = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(out.stdout)
total, used, free = shutil.disk_usage("/content")
print(f"Disk /content: total={total/1e9:.1f}GB free={free/1e9:.1f}GB")
print("Bundle exists:", os.path.exists("/content/screenguard_colab_bundle.zip"),
      os.path.getsize("/content/screenguard_colab_bundle.zip") if os.path.exists("/content/screenguard_colab_bundle.zip") else 0)
for pkg in ["transformers", "trl", "peft", "accelerate", "bitsandbytes", "unsloth", "qwen_vl_utils"]:
    try:
        m = __import__(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"  {pkg}: NOT INSTALLED")
