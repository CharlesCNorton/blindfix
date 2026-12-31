#!/usr/bin/env python3
"""Reproduce the 24-hour nine-wave global WebSDR and prospective double-blind wideband/Southern benchmarks."""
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
        "kind": str(meta.get("kind", "kiwi")),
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
    fp = _fisher_one_sided_greater(nok, len(nr) - nok, len(sr) - sok, sok) if (nr and sr) else None
    obs_mean = float(np.mean(mkm))

    out = {
        "cohort": label,
        "n": len(rows),
        "north_recall": f"{nok}/{len(nr)} ({rn:.1f}%)" if nr else "0/0",
        "south_recall": f"{sok}/{len(sr)} ({rs:.1f}%)" if sr else "0/0",
        "balanced_hemisphere_pct": round(0.5 * (rn + rs), 1) if (nr and sr) else round((rs if sr else rn), 1),
        "fisher_exact_p": (float(f"{fp:.4g}") if fp is not None else None),
        "best_map_km": round(float(np.min(pkm)), 1),
        "best_mean_km": round(float(np.min(mkm)), 1),
        "p10_mean_km": round(float(np.percentile(mkm, 10)), 1),
        "p25_mean_km": round(float(np.percentile(mkm, 25)), 1),
        "median_map_km": round(float(np.median(pkm)), 1),
        "median_mean_km": round(float(np.median(mkm)), 1),
        "mean_geodesic_km": round(obs_mean, 1),
    }
    if len(rows) >= 10:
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
        std_p = float(np.std(p_means))
        z_sigma = (obs_mean - float(np.mean(p_means))) / std_p if std_p > 0.0 else 0.0
        p_perm = float(1 + int(np.sum(p_means <= obs_mean))) / float(n_perm + 1)
        out["permutation_null_mean_km"] = round(float(np.mean(p_means)), 1)
        out["permutation_z_sigma"] = round(float(z_sigma), 2)
        out["permutation_p"] = float(f"{p_perm:.4g}")
    return out


def _extract_archive(archive_path: pathlib.Path, dest_dir: pathlib.Path) -> tuple[dict, dict[str, list[str]]]:
    """Extract a nine-wave benchmark tar.xz archive into dest_dir and index per-station wave JSONL paths."""
    with tarfile.open(archive_path, mode="r:xz") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)
    gt = json.loads((dest_dir / "stations_ground_truth.json").read_text(encoding="utf-8"))
    stations = gt["stations"]
    by_nid: dict[str, list[str]] = {}
    for w_idx in range(1, 10):
        wd = dest_dir / f"wave_{w_idx:02d}"
        if wd.is_dir():
            for p in sorted(wd.glob("*.jsonl")):
                if p.stem in stations:
                    by_nid.setdefault(p.stem, []).append(str(p))
    return gt, by_nid


def main() -> None:
    """Unpack the 24-hour WebSDR benchmark archives and print cohort and pooled benchmark summaries."""
    bench_dir = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Reproduce the 24-hour nine-wave global WebSDR pure-natural benchmarks.")
    ap.add_argument(
        "--archive",
        default=str(bench_dir / "websdr_24h_1464.tar.xz"),
        help="Path to primary 1,464-capture websdr_24h_1464.tar.xz archive",
    )
    ap.add_argument(
        "--doubleblind-archive",
        default=str(bench_dir / "websdr_24h_doubleblind_219.tar.xz"),
        help="Path to prospective double-blind 219-capture websdr_24h_doubleblind_219.tar.xz archive",
    )
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)), help="Parallel worker processes")
    ap.add_argument("--out", default="", help="Optional path to save full per-station and summary JSON output")
    args = ap.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="bf_websdr24_") as td:
        td_p = pathlib.Path(td)
        d1 = td_p / "primary"
        d1.mkdir(parents=True, exist_ok=True)
        gt1, by_nid1 = _extract_archive(pathlib.Path(args.archive), d1)
        stations1 = gt1["stations"]

        nids1_ge5 = sorted(k for k, v in by_nid1.items() if len(v) >= 5)
        tasks1 = [(k, stations1[k], by_nid1[k]) for k in nids1_ge5]

        db_path = pathlib.Path(args.doubleblind_archive)
        has_db = db_path.is_file()
        gt2: dict = {}
        by_nid2: dict[str, list[str]] = {}
        stations2: dict = {}
        tasks2: list[tuple[str, dict, list[str]]] = []
        if has_db:
            d2 = td_p / "doubleblind"
            d2.mkdir(parents=True, exist_ok=True)
            gt2, by_nid2 = _extract_archive(db_path, d2)
            stations2 = gt2["stations"]
            nids2_ge3 = sorted(k for k, v in by_nid2.items() if len(v) >= 3)
            tasks2 = [(k, stations2[k], by_nid2[k]) for k in nids2_ge3]

        with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            rows1_ge5 = list(pool.map(_solve_station, tasks1))
            rows2_ge3 = list(pool.map(_solve_station, tasks2)) if tasks2 else []

    rows1_ge7 = [r for r in rows1_ge5 if r["waves"] >= 7]
    rows1_9 = [r for r in rows1_ge5 if r["waves"] == 9]
    cohorts = [
        summarize_cohort(rows1_ge5, "24h_ge5_waves_all"),
        summarize_cohort([r for r in rows1_ge5 if not r["in_dev_42"]], "24h_ge5_waves_blind_holdout"),
        summarize_cohort(rows1_ge7, "24h_ge7_waves_all"),
        summarize_cohort([r for r in rows1_ge7 if not r["in_dev_42"]], "24h_ge7_waves_blind_holdout"),
        summarize_cohort(rows1_9, "24h_all9_waves_all"),
        summarize_cohort([r for r in rows1_9 if not r["in_dev_42"]], "24h_all9_waves_blind_holdout"),
    ]

    rows2_ge5 = [r for r in rows2_ge3 if r["waves"] >= 5]
    pooled_ge5: list[dict] = list(rows1_ge5)
    if rows2_ge3:
        by_id1 = {r["station_id"]: r for r in rows1_ge5}
        by_id2 = {r["station_id"]: r for r in rows2_ge5}
        pooled_ge5 = [
            (by_id2[k] if (k in by_id2 and (k not in by_id1 or by_id2[k]["waves"] >= by_id1[k]["waves"])) else by_id1[k])
            for k in sorted(set(by_id1) | set(by_id2))
        ]
        cohorts.extend([
            summarize_cohort(rows2_ge5, "prospective_doubleblind_24h_ge5_all"),
            summarize_cohort([r for r in rows2_ge5 if not r["in_dev_42"]], "prospective_doubleblind_24h_ge5_holdout"),
            summarize_cohort([r for r in rows2_ge5 if r["kind"] != "kiwi"], "prospective_doubleblind_wideband_spyserver_ge5"),
            summarize_cohort([r for r in rows2_ge3 if r["true_lat_deg"] < 0.0 and not r["in_dev_42"]], "prospective_doubleblind_south_holdout_ge3"),
            summarize_cohort(pooled_ge5, "pooled_24h_ge5_waves_all"),
            summarize_cohort([r for r in pooled_ge5 if not r["in_dev_42"]], "pooled_24h_ge5_waves_blind_holdout"),
        ])

    report = {
        "wall_seconds": round(time.time() - t0, 2),
        "primary_unique_stations": gt1["unique_stations"],
        "primary_captures": gt1["total_captures"],
        "doubleblind_unique_stations": gt2.get("unique_stations", 0),
        "doubleblind_captures": gt2.get("total_captures", 0),
        "pooled_unique_stations": len(set(stations1) | set(stations2)),
        "pooled_captures": int(gt1["total_captures"]) + int(gt2.get("total_captures", 0)),
        "cohorts": cohorts,
    }
    if args.out:
        pathlib.Path(args.out).write_text(
            json.dumps({**report, "primary_stations": rows1_ge5, "doubleblind_stations": rows2_ge3, "pooled_stations": pooled_ge5}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
