"""Mounted by the smoke test to measure one CLI process inside its own container."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def scratch_bytes():
    fs = os.statvfs("/tmp")
    return (fs.f_blocks - fs.f_bfree) * fs.f_frsize


if __name__ == "__main__":
    peak = scratch_bytes()
    with subprocess.Popen(sys.argv[1:]) as child:
        while child.poll() is None:
            peak = max(peak, scratch_bytes())
            time.sleep(0.005)
    peak = max(peak, scratch_bytes())
    print(json.dumps({"exit": child.returncode, "scratch_peak_bytes": peak,
                      "memory_peak_bytes": int(Path("/sys/fs/cgroup/memory.peak").read_text())}))
    if child.returncode == 0 and Path("/tmp/exchange").is_dir():
        shutil.copytree("/tmp/exchange", "/result/exchange")
    sys.exit(child.returncode)
