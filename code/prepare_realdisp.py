"""Prepare the exact 50 Hz, 250-sample REALDISP windows used by the paper."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLES = 250
AXES = [2 + 13 * sensor + axis for sensor in range(9) for axis in range(3)]


def read_recording(path):
    """Match the original loader: non-overlapping windows within positive activity runs."""
    frame = pd.read_csv(path, sep="\t", header=None, dtype=np.float32, engine="c", usecols=AXES + [119])
    labels = frame[119].to_numpy(np.int64)
    acc = frame[AXES].to_numpy(np.float32)
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    windows, targets, runs = [], [], []
    run = 0
    for first, last in zip(edges[:-1], edges[1:]):
        label = labels[first]
        if label <= 0:
            continue
        for start in range(first, last - SAMPLES + 1, SAMPLES):
            windows.append(acc[start:start + SAMPLES].T)
            targets.append(label)
            runs.append(run)
        run += 1
    if not windows:
        raise ValueError(f"No activity windows in {path}")
    return np.stack(windows).astype(np.float32), np.array(targets, np.int64), np.array(runs, np.int64)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Folder containing the original subject*_*.log files")
    parser.add_argument("manifest", type=Path, help="Recording manifest from data/inputs/realdisp")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8", newline="") as file:
        logs = [row["original_filename"] for row in csv.DictReader(file)]

    def extract(name):
        data, labels, runs = read_recording(args.raw / name)
        dest = args.output / Path(name).with_suffix(".npz")
        np.savez_compressed(dest, X=data, y=labels, run_id=runs)
        return name, data.shape[0]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, total in pool.map(extract, logs):
            print(f"{name}: {total} windows", flush=True)


if __name__ == "__main__":
    main()
