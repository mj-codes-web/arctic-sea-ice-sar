"""Run the full pipeline on one Sentinel-1 IW GRD scene: calibrate, detect, score, map."""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from src.mapping import build_map
from src.predict import load_ensemble, normalize_chips, predict_ensemble
from src.scene import find_bands, find_pixel, gcp_interpolators, process_window


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safe", required=True, help="unzipped .SAFE folder of a Sentinel-1 IW GRD scene")
    ap.add_argument("--lon", type=float, required=True, help="longitude of the area of interest")
    ap.add_argument("--lat", type=float, required=True, help="latitude of the area of interest")
    ap.add_argument("--size", type=int, default=4000, help="window size in pixels (10 m each)")
    ap.add_argument("--models", default="models", help="folder with cnn_fold*.pt, norm_stats.npz, temperature.npy")
    ap.add_argument("--out", default="outputs/run", help="output folder")
    ap.add_argument("--title", default="Sentinel-1 iceberg detections")
    a = ap.parse_args()

    hh_path, hv_path = find_bands(a.safe)
    rc_to_lonlat, H, W = gcp_interpolators(hh_path)
    r0, c0 = find_pixel(rc_to_lonlat, H, W, a.lon, a.lat)
    r1 = int(np.clip(r0 - a.size // 2, 0, H - a.size))
    c1 = int(np.clip(c0 - a.size // 8, 0, W - a.size))
    print(f"Target pixel ({r0}, {c0}); window top-left ({r1}, {c1}), size {a.size}")

    res = process_window(hh_path, hv_path, a.safe, r1, c1, a.size)

    stats = dict(np.load(f"{a.models}/norm_stats.npz"))
    T = float(np.load(f"{a.models}/temperature.npy")[0])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chips_n, ang_n = normalize_chips(res["chips"], res["inc"], stats)
    p = predict_ensemble(load_ensemble(a.models, device), chips_n, ang_n, T, device)

    table = pd.DataFrame(dict(
        lat=res["lat"], lon=res["lon"], peak=res["peak"], area_m2=res["area"] * 100,
        strength=np.clip((res["peak"] - 3) / 12, 0, 1), neighbors=res["neighbors"], p=p,
        iso=res["iso"], det=res["det"], excluded=res["ok"] & ~res["det"]))

    os.makedirs(a.out, exist_ok=True)
    build_map(table, f"{a.out}/map.html", title=a.title)

    keep = table[table.det].copy()
    keep["classifier_p_iceberg"] = keep["p"].where(keep["iso"])
    keep = keep.rename(columns=dict(peak="contrast_db"))
    keep[["lat", "lon", "contrast_db", "area_m2", "strength", "neighbors", "classifier_p_iceberg"]] \
        .round(4).to_csv(f"{a.out}/detections.csv", index=False)

    print(f"Detections kept: {int(table.det.sum())} | isolated, classified: {int(table.iso.sum())} | "
          f"excluded: {int(table.excluded.sum())}")
    print(f"Saved {a.out}/map.html and {a.out}/detections.csv")


if __name__ == "__main__":
    main()
