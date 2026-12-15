"""Peak-VRAM and GPU-time accounting (required by the rubric: 'peak VRAM and GPU-hours')."""
from __future__ import annotations

import json
import subprocess
import threading
import time


class GPUMonitor:
    """Context manager. Records wall time, torch peak allocation and nvidia-smi peak usage."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak_smi_mb = 0.0
        self._stop = threading.Event()

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                )
                self.peak_smi_mb = max(self.peak_smi_mb, float(out.strip().splitlines()[0]))
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        self.t0 = time.time()
        self._th = threading.Thread(target=self._poll, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds = time.time() - self.t0
        self._stop.set()
        self._th.join(timeout=2)
        self.peak_alloc_gb = (
            torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        )
        self.peak_reserved_gb = (
            torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else 0.0
        )
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        return False

    def as_dict(self, prefix: str = ""):
        return {
            f"{prefix}seconds": round(self.seconds, 2),
            f"{prefix}gpu_hours": round(self.seconds / 3600, 5),
            f"{prefix}peak_alloc_gb": round(self.peak_alloc_gb, 3),
            f"{prefix}peak_reserved_gb": round(self.peak_reserved_gb, 3),
            f"{prefix}peak_nvidia_smi_gb": round(self.peak_smi_mb / 1024, 3),
            "gpu_name": self.gpu_name,
        }


def update_json(path, d):
    try:
        with open(path) as f:
            cur = json.load(f)
    except Exception:
        cur = {}
    cur.update(d)
    with open(path, "w") as f:
        json.dump(cur, f, indent=2)
