import shutil
from pathlib import Path

for name in ("sft_lora", "rl_lora"):
    src = Path("/content/sg_out") / name
    if src.exists():
        archive = shutil.make_archive(f"/content/sg_out/{name}", "zip", root_dir=str(src))
        print(f"Packed {archive} ({Path(archive).stat().st_size / (1024**2):.2f} MB)")
