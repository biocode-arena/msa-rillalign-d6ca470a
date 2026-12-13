"""Prepare the bundled numeric parameters for the native CPU kernels."""
import gzip
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


def prepare_context(source: Path, target: Path) -> None:
    with gzip.open(source, "rt", encoding="ascii") as stream:
        if stream.readline().strip() != "CRF":
            raise ValueError("invalid context model")
        states = int(stream.readline().split()[1])
        window = int(stream.readline().split()[1])
        bias = np.zeros(states, dtype="<f4")
        weights = np.zeros((window, 21, states), dtype="<i2")
        output = np.zeros((20, states), dtype="<f4")
        state = -1
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            key = fields[0]
            if key == "CrfState":
                state += 1
            elif key == "BIAS":
                bias[state] = float(fields[1])
            elif key.isdigit():
                weights[int(key) - 1, :20, state] = fields[1:]
            elif key == "PC":
                logits = np.array(fields[1:], dtype=np.float64) / 1000
                prob = np.exp(logits - logits.max())
                output[:, state] = prob / prob.sum()
        if state + 1 != states:
            raise ValueError("truncated context model")
    with target.open("wb") as stream:
        stream.write(struct.pack("<2i", states, window))
        for array in (bias, weights, output):
            array.tofile(stream)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    dest = Path(sys.argv[1])
    prepare_context(root / "context.crf.gz", dest / "context.dat")
    with gzip.open(root / "encoder.q8.gz", "rb") as source, (dest / "encoder.dat").open("wb") as target:
        shutil.copyfileobj(source, target, length=4 << 20)
