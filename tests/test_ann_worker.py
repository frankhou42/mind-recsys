import subprocess
import sys
from pathlib import Path

import numpy as np


def test_faiss_worker_builds_and_searches(tmp_path: Path):
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(100, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    catalog = tmp_path / "catalog.npy"
    queries = tmp_path / "queries.npy"
    index = tmp_path / "index.faiss"
    output = tmp_path / "output.npz"
    np.save(catalog, vectors)
    np.save(queries, vectors[:1])
    subprocess.run(
        [sys.executable, "-m", "mind_recsys.ann_worker", "build", str(catalog), str(index), "--m", "4"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "mind_recsys.ann_worker", "search", str(index), str(queries), str(output), "--k", "1"],
        check=True,
    )
    assert np.load(output)["neighbors"][0, 0] == 0

