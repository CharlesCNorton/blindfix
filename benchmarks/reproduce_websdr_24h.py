#!/usr/bin/env python3
"""Reproduce the 24-hour nine-wave global public WebSDR pure-natural geolocation benchmarks and permutation tests."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import sys
import tarfile
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import blindfix as bf


def _fisher_one_sided_greater(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided hypergeometric p-value for a 2x2 contingency table [[a, b], [c, d]]."""
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    k_max = min(r1, c1)
    log_denom = math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(n - c1 + 1)
    p_sum = 0.0
    for k in range(a, k_max + 1):
        if (r1 - k) < 0 or (c1 - k) < 0 or (n - r1 - (c1 - k)) < 0:
            continue
        log_num = (
            math.lgamma(r1 + 1) - math.lgamma(k + 1) - math.lgamma(r1 - k + 1)
            + math.lgamma(n - r1 + 1) - math.lgamma(c1 - k + 1) - math.lgamma(n - r1 - c1 + k + 1)
        )
        p_sum += math.exp(log_num - log_denom)
    return min(1.0, p_sum)


def _solve_station(task: tuple[str, dict, list[str]]) -> dict:
    """Run blindfix pure-natural whole-Earth geolocation on one station's concatenated multi-wave captures."""
    nid, meta, wave_paths = task
    tla = float(meta["true_lat_deg"])
    tlo = float(meta["true_lon_deg"])
    lines = [ln for wp in wave_paths for ln in pathlib.Path(wp).read_text(encoding="utf-8").splitlines() if ln.strip()]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
        tmp_path = tf.name
    try:
        res = bf.solve_coldstart_nav(tmp_path, no_satellites=True, no_pilot=True, natural_only=True)
        prov = bf._build_provenance("locate", argparse.Namespace(ephem=False, tle=None, natural_only=True, no_satellites=True), res)
        if prov["human_signals_used"] or prov["alerts"]:
            raise RuntimeError(f"Unexpected human-signal provenance alert on {nid}: {prov}")
    finally:
        with contextlib_suppress_oserror():
            os.remove(tmp_path)
    mla, mlo = float(res["map_lat_deg"]), float(res["map_lon_deg"])
    ela, elo = float(res["posterior_mean_lat_deg"]), float(res["posterior_mean_lon_deg"])
    return {
        "station_id": nid,
        "in_dev_42": bool(meta["in_dev_42"]),
        "waves": len(wave_paths),
        "true_lat_deg": tla,
        "true_lon_deg": tlo,
        "map_lat_deg": mla,
        "map_lon_deg": mlo,
        "mean_lat_deg": ela,
        "mean_lon_deg": elo,
        "map_err_km": round(float(bf.geodesic_distance_km(mla, mlo, tla, tlo)), 1),
        "mean_err_km": round(float(bf.geodesic_distance_km(ela, elo, tla, tlo)), 1),
    }


class contextlib_suppress_oserror:
    """Context manager suppressing OSError on temporary file cleanup."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, _exc, _tb) -> bool:
        return exc_type is not None and issubclass(exc_type, OSError)


def summarize_cohort(rows: list[dict], label: str, n_perm: int = 20000) -> dict:
    """Compute hemisphere recall, Fisher exact p-value, error quantiles, and label-permutation z-score."""
    nr = [r for r in rows if r["true_lat_deg"] >= 0.0]
    sr = [r for r in rows if r["true_lat_deg"] < 0.0]
    nok = sum(1 for r in nr if r["mean_lat_deg"] >= 0.0)
    sok = sum(1 for r in sr if r["mean_lat_deg"] < 0.0)
    rn = 100.0 * nok / max(1, len(nr))
    rs = 100.0 * sok / max(1, len(sr))
    mkm = np.array([r["mean_err_km"] for r in rows], dtype=np.float64)
    pkm = np.array([r["map_err_km"] for r in rows], dtype=np.float64)
    fp = _fisher_one_sided_greater(nok, len(nr) - nok, len(sr) - sok, sok) if sr else 1.0

    tla = np.array([r["true_lat_deg"] for r in rows], dtype=np.float64)
    tlo = np.array([r["true_lon_deg"] for r in rows], dtype=np.float64)
    ela = np.array([r["mean_lat_deg"] for r in rows], dtype=np.float64)
    elo = np.array([r["mean_lon_deg"] for r in rows], dtype=np.float64)
    sl1, cl1, lo1 = np.sin(np.radians(tla)), np.cos(np.radians(tla)), np.radians(tlo)
    sl2, cl2, lo2 = np.sin(np.radians(ela)), np.cos(np.radians(ela)), np.radians(elo)
    rng = np.random.default_rng(42)
    p_means = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        idx = rng.permutation(len(rows))
        cz = np.clip(sl1 * sl2[idx] + cl1 * cl2[idx] * np.cos(lo1 - lo2[idx]), -1.0, 1.0)
        p_means[b] = np.mean(6371.0088 * np.arccos(cz))
    obs_mean = float(np.mean(mkm))
    z_sigma = (obs_mean - float(np.mean(p_means))) / float(np.std(p_means))
    p_perm = float(1 + int(np.sum(p_means <= obs_mean))) / float(n_perm + 1)

    return {
        "cohort": label,
        "n": len(rows),
        "north_recall": f"{nok}/{len(nr)} ({rn:.1f}%)",
        "south_recall": f"{sok}/{len(sr)} ({rs:.1f}%)",
        "balanced_hemisphere_pct": round(0.5 * (rn + rs), 1) if sr else round(rn, 1),
        "fisher_exact_p": float(f"{fp:.4g}"),
        "best_map_km": round(float(np.min(pkm)), 1),
        "best_mean_km": round(float(np.min(mkm)), 1),
        "p10_mean_km": round(float(np.percentile(mkm, 10)), 1),
        "p25_mean_km": round(float(np.percentile(mkm, 25)), 1),
        "median_map_km": round(float(np.median(pkm)), 1),
        "median_mean_km": round(float(np.median(mkm)), 1),
        "mean_geodesic_km": round(obs_mean, 1),
        "permutation_null_mean_km": round(float(np.mean(p_means)), 1),
        "permutation_z_sigma": round(z_sigma, 2),
        "permutation_p": float(f"{p_perm:.4g}"),
    }


def main() -> None:
    """Unpack the 1,464-capture 24-hour WebSDR archive and print cohort benchmark summaries."""
    ap = argparse.ArgumentParser(description="Reproduce the 24-hour nine-wave global WebSDR pure-natural benchmarks.")
    ap.add_argument(
        "--archive",
        default=str( pathlib.Path(__file__).resolve().parent / "websdr_24h_1464.tar.xz" ),
        help="Path to websdr_24h_1464.tar.xz",
    )
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)), help="Parallel worker processes")
    ap.add_argument("--out", default="", help="Optional path to save full per-station and summary JSON output")
    args = ap.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="bf_websdr24_") as td:
        td_p = pathlib.Path(td)
        with tarfile.open(args.archive, mode="r:xz") as tf:
            try:
                tf.extractall(td_p, filter="data")
            except TypeError:
                tf.extractall(td_p)
        gt = json.loads((td_p / "stations_ground_truth.json").read_text(encoding="utf-8"))
        stations = gt["stations"]
        by_nid: dict[str, list[str]] = {}
        for w_idx in range(1, 10):
            wd = td_p / f"wave_{w_idx:02d}"
            if wd.is_dir():
                for p in sorted(wd.glob("*.jsonl")):
                    if p.stem in stations:
                        by_nid.setdefault(p.stem, []).append(str(p))

        nids_ge5 = sorted(k for k, v in by_nid.items() if len(v) >= 5)
        tasks = [(k, stations[k], by_nid[k]) for k in nids_ge5]
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            rows_ge5 = list(pool.map(_solve_station, tasks))

    rows_ge7 = [r for r in rows_ge5 if r["waves"] >= 7]
    rows_9 = [r for r in rows_ge5 if r["waves"] == 9]
    report = {
        "wall_seconds": round(time.time() - t0, 2),
        "unique_stations_total": gt["unique_stations"],
        "captures_total": gt["total_captures"],
        "cohorts": [
            summarize_cohort(rows_ge5, "24h_ge5_waves_all"),
            summarize_cohort([r for r in rows_ge5 if not r["in_dev_42"]], "24h_ge5_waves_blind_holdout"),
            summarize_cohort(rows_ge7, "24h_ge7_waves_all"),
            summarize_cohort([r for r in rows_ge7 if not r["in_dev_42"]], "24h_ge7_waves_blind_holdout"),
            summarize_cohort(rows_9, "24h_all9_waves_all"),
            summarize_cohort([r for r in rows_9 if not r["in_dev_42"]], "24h_all9_waves_blind_holdout"),
        ],
    }
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({**report, "stations": rows_ge5}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
