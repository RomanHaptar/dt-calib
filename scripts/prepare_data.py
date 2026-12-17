#!/usr/bin/env python3
"""Extract the studied corridor from the open PEMS08 dataset.

PEMS08 (Caltrans PeMS, District 8, San Bernardino, 01.07.2016-31.08.2016,
170 loop-detector stations, 5-min aggregation, features: flow, occupancy,
speed) is distributed as ``pems08.npz`` together with ``distance.csv``
(directed sensor graph).  This script converts the selected chain of
sensors into the long CSV format expected by the Observation Data Module:

    timestamp, detector_id, traffic_flow, occupancy, mean_speed

``traffic_flow`` is kept in the raw unit (vehicles per 5 minutes, all lanes),
``mean_speed`` in mph -- unit normalisation is the job of the Observation
Data Module, not of this script.
"""
import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORRIDOR = [5, 18, 6, 14, 76]          # consecutive stations, upstream -> downstream
T0 = dt.datetime(2016, 7, 1, 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=ROOT / "data/raw/pems08.npz")
    ap.add_argument("--out", default=ROOT / "data/raw/pems08_corridor_raw.csv")
    args = ap.parse_args()

    data = np.load(args.npz)["data"]            # (T, N, 3)
    n_t = data.shape[0]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "detector_id", "traffic_flow", "occupancy", "mean_speed"])
        for k in range(n_t):
            ts = (T0 + dt.timedelta(minutes=5 * k)).strftime("%Y-%m-%d %H:%M:%S")
            for s in CORRIDOR:
                flow, occ, spd = data[k, s]
                w.writerow([ts, f"PEMS08_{s:03d}", f"{flow:.0f}", f"{occ:.4f}", f"{spd:.1f}"])
    print(f"written {args.out}: {n_t} intervals x {len(CORRIDOR)} detectors")


if __name__ == "__main__":
    main()
