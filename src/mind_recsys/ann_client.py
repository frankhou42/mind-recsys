from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np


class FaissProcessIndex:
    """Long-lived FAISS worker isolated from PyTorch's macOS OpenMP runtime."""

    def __init__(self, index_path: Path):
        self.process = subprocess.Popen(
            [sys.executable, "-m", "mind_recsys.ann_worker", "serve", str(index_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("ANN worker pipes unavailable")
        with self.lock:
            self.process.stdin.write(json.dumps({"query": query.tolist(), "k": k}) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("ANN worker exited unexpectedly")
        response = json.loads(line)
        return np.asarray(response["distances"], dtype=np.float32), np.asarray(response["neighbors"], dtype=np.int64)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

