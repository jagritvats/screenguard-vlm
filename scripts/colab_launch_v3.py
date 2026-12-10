import os
import subprocess
import sys

stage = os.environ.get("SG_STAGE", "setup,sft,export,report")
print(f"[launcher-v3] Starting /content/colab_train_v3.py with SG_STAGE={stage}", flush=True)
proc = subprocess.Popen(
    [sys.executable, "-u", "/content/colab_train_v3.py"],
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
    raise RuntimeError(f"colab_train_v3.py exited with code {rc}")
