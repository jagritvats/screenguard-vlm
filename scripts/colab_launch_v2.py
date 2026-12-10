import os
import shutil
import subprocess
import sys
from pathlib import Path

if os.environ.get("SG_FORCE_UNZIP", "0") == "1":
    grpo_imgs = Path("/content/sg_v2_out/grpo_resized_imgs")
    if grpo_imgs.exists():
        shutil.rmtree(grpo_imgs)
        print("[launcher] Cleared stale /content/sg_v2_out/grpo_resized_imgs", flush=True)

cfg = Path("/content/sg_v2_out/run_config.json")
if cfg.exists():
    print("[launcher] Existing run_config.json:\n" + cfg.read_text(encoding="utf-8"), flush=True)

stage = os.environ.get("SG_STAGE", "sft")
print(f"[launcher] Starting /content/colab_train_v2.py with SG_STAGE={stage}", flush=True)
proc = subprocess.Popen(
    [sys.executable, "-u", "/content/colab_train_v2.py"],
    env=dict(os.environ),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"colab_train_v2.py exited with code {rc}")
