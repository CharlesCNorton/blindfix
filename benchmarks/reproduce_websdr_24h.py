#!/usr/bin/env python3
"""Reproduce the global WebSDR (Tables 4-7), multi-site 21-day and four-season e-CALLISTO, multi-site LEO Doppler, and HI4PI 21 cm benchmarks."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import importlib.util
import itertools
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


class contextlib_suppress_oserror:
    """Context manager suppressing OSError on temporary file cleanup."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, _exc, _tb) -> bool:
        return exc_type is not None and issubclass(exc_type, OSError)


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
        "in_dev_42": bool(meta.get("in_dev_42", False)),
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


def _solve_splithalf(task: tuple[dict, list[str]]) -> dict:
    """Compute coordinate-free odd/even wave split-half jackknife self-consistency for one station."""
    row, wave_paths = task
    halves = []
    for sub_p in (wave_paths[0::2], wave_paths[1::2]):
        lines = [ln for wp in sub_p for ln in pathlib.Path(wp).read_text(encoding="utf-8").splitlines() if ln.strip()]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            tf.write("\n".join(lines) + "\n")
            tp = tf.name
        try:
            s = bf.solve_coldstart_nav(tp, no_satellites=True, no_pilot=True, natural_only=True)
        finally:
            with contextlib_suppress_oserror():
                os.remove(tp)
        halves.append((float(s["posterior_mean_lat_deg"]), float(s["posterior_mean_lon_deg"])))
    (la1, lo1), (la2, lo2) = halves
    d_split = float(bf.geodesic_distance_km(la1, lo1, la2, lo2))
    hemi_agree = bool((la1 >= 0.0) == (la2 >= 0.0))
    return {**row, "split_half_discrepancy_km": round(d_split, 1), "split_half_hemi_agree": hemi_agree}


_ABLAT_CACHE: dict[str, object] = {}


def _solve_ablation_station(task: tuple[str, dict, list[str], str, str]) -> dict | None:
    """Evaluate one Table 6 observable-ablation or untuned unit-weight variant on one station."""
    nid, meta, wave_paths, mode, mod_path = task
    if mod_path not in _ABLAT_CACHE:
        sp = importlib.util.spec_from_file_location(f"bf_{mode}", mod_path)
        assert sp is not None and sp.loader is not None
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        _ABLAT_CACHE[mod_path] = m
    mod = _ABLAT_CACHE[mod_path]
    tla, tlo = float(meta["true_lat_deg"]), float(meta["true_lon_deg"])
    use_paths = [wave_paths[0]] if mode == "single_10min_burst" else wave_paths
    out_lines = []
    for wp in use_paths:
        for ln in pathlib.Path(wp).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if mode == "hf_dicke_only":
                rec.pop("vlf", None)
                rec.pop("vlf_tweek", None)
                rec.pop("gal_ladder", None)
            elif mode == "vlf_only":
                rec.pop("iris_bands", None)
                rec.pop("gal_ladder", None)
            elif mode == "upper_hf_unref_only":
                rec.pop("vlf", None)
                rec.pop("vlf_tweek", None)
                if isinstance(rec.get("iris_bands"), list):
                    rec["iris_bands"] = [b for b in rec["iris_bands"] if float(b.get("f_khz", 0.0)) >= 25000.0]
            out_lines.append(json.dumps(rec, separators=(",", ":")))
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(out_lines) + "\n")
        tp = tf.name
    try:
        res = mod.solve_coldstart_nav(tp, no_satellites=True, no_pilot=True, natural_only=True)  # type: ignore[attr-defined]
    finally:
        with contextlib_suppress_oserror():
            os.remove(tp)
    if not res.get("stacked_layers"):
        return None
    mla, mlo = float(res["map_lat_deg"]), float(res["map_lon_deg"])
    ela, elo = float(res["posterior_mean_lat_deg"]), float(res["posterior_mean_lon_deg"])
    return {
        "station_id": nid,
        "in_dev_42": bool(meta.get("in_dev_42", False)),
        "true_lat_deg": tla,
        "true_lon_deg": tlo,
        "map_lat_deg": mla,
        "map_lon_deg": mlo,
        "mean_lat_deg": ela,
        "mean_lon_deg": elo,
        "map_err_km": round(float(bf.geodesic_distance_km(mla, mlo, tla, tlo)), 1),
        "mean_err_km": round(float(bf.geodesic_distance_km(ela, elo, tla, tlo)), 1),
    }


def summarize_cohort(rows: list[dict], label: str, n_perm: int = 20000) -> dict:
    """Compute hemisphere recall, Fisher exact p-value, error quantiles, and label-permutation z-score."""
    if not rows:
        return {"cohort": label, "n": 0}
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

    out: dict = {
        "cohort": label,
        "n": len(rows),
        "north_recall": f"{nok}/{len(nr)} ({rn:.1f}%)" if nr else "0/0",
        "south_recall": f"{sok}/{len(sr)} ({rs:.1f}%)" if sr else "0/0",
        "balanced_hemisphere_pct": round(0.5 * (rn + rs), 1) if (nr and sr) else round((rs if sr else rn), 1),
        "fisher_exact_p": (float(f"{fp:.4g}") if fp is not None else None),
        "best_map_km": round(float(np.min(pkm)), 1),
        "p10_map_km": round(float(np.percentile(pkm, 10)), 1),
        "p25_map_km": round(float(np.percentile(pkm, 25)), 1),
        "best_mean_km": round(float(np.min(mkm)), 1),
        "p10_mean_km": round(float(np.percentile(mkm, 10)), 1),
        "p25_mean_km": round(float(np.percentile(mkm, 25)), 1),
        "median_map_km": round(float(np.median(pkm)), 1),
        "median_mean_km": round(float(np.median(mkm)), 1),
        "mean_geodesic_km": round(obs_mean, 1),
    }
    if len(rows) >= 5:
        tla = np.array([r["true_lat_deg"] for r in rows], dtype=np.float64)
        tlo = np.array([r["true_lon_deg"] for r in rows], dtype=np.float64)
        ela = np.array([r["mean_lat_deg"] for r in rows], dtype=np.float64)
        elo = np.array([r["mean_lon_deg"] for r in rows], dtype=np.float64)
        sl1, cl1, lo1 = np.sin(np.radians(tla)), np.cos(np.radians(tla)), np.radians(tlo)
        sl2, cl2, lo2 = np.sin(np.radians(ela)), np.cos(np.radians(ela)), np.radians(elo)
        if len(rows) <= 8:
            perms = list(itertools.permutations(range(len(rows))))
            p_means = np.empty(len(perms), dtype=np.float64)
            for b, perm in enumerate(perms):
                idx = np.array(perm, dtype=np.int64)
                cz = np.clip(sl1 * sl2[idx] + cl1 * cl2[idx] * np.cos(lo1 - lo2[idx]), -1.0, 1.0)
                p_means[b] = np.mean(6371.0088 * np.arccos(cz))
            p_perm = float(int(np.sum(p_means <= obs_mean + 1e-9))) / float(len(perms))
        else:
            rng = np.random.default_rng(42)
            p_means = np.empty(n_perm, dtype=np.float64)
            for b in range(n_perm):
                idx = rng.permutation(len(rows))
                cz = np.clip(sl1 * sl2[idx] + cl1 * cl2[idx] * np.cos(lo1 - lo2[idx]), -1.0, 1.0)
                p_means[b] = np.mean(6371.0088 * np.arccos(cz))
            p_perm = float(1 + int(np.sum(p_means <= obs_mean))) / float(n_perm + 1)
        std_p = float(np.std(p_means))
        z_sigma = (obs_mean - float(np.mean(p_means))) / std_p if std_p > 0.0 else 0.0
        out["permutation_null_mean_km"] = round(float(np.mean(p_means)), 1)
        out["permutation_z_sigma"] = round(float(z_sigma), 2)
        out["permutation_p"] = float(f"{p_perm:.4g}")
    return out


def _extract_archive(archive_path: pathlib.Path, dest_dir: pathlib.Path, max_waves: int = 9) -> tuple[dict, dict[str, list[str]]]:
    """Extract a multi-wave benchmark tar.xz archive into dest_dir and index per-station wave JSONL paths."""
    with tarfile.open(archive_path, mode="r:xz") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)
    gt = json.loads((dest_dir / "stations_ground_truth.json").read_text(encoding="utf-8"))
    stations = gt["stations"]
    by_nid: dict[str, list[str]] = {}
    for w_idx in range(1, max_waves + 1):
        wd = dest_dir / f"wave_{w_idx:02d}"
        if wd.is_dir():
            for p in sorted(wd.glob("*.jsonl")):
                if p.stem in stations:
                    by_nid.setdefault(p.stem, []).append(str(p))
    return gt, by_nid


def _solve_beam_trial(task: tuple[str, float, float, list[dict]]) -> dict:
    """Evaluate fixed baseline beam versus blind 4-beam marginalization (--beam-model auto) on one Galactic trial."""
    true_bm, tla, tlo, eps = task
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"ionosphere_epochs": eps}, tf)
        tp = tf.name
    try:
        s_base = bf.solve_coldstart_nav(tp, no_satellites=True, no_pilot=True, natural_only=True, beam_model="baseline")
        s_auto = bf.solve_coldstart_nav(tp, no_satellites=True, no_pilot=True, natural_only=True, beam_model="auto")
    finally:
        with contextlib_suppress_oserror():
            os.remove(tp)
    return {
        "true_beam": true_bm,
        "base_map_km": float(bf.geodesic_distance_km(float(s_base["map_lat_deg"]), float(s_base["map_lon_deg"]), tla, tlo)),
        "auto_map_km": float(bf.geodesic_distance_km(float(s_auto["map_lat_deg"]), float(s_auto["map_lon_deg"]), tla, tlo)),
        "id_ok": bool(s_auto.get("galactic_beam_model") == true_bm),
    }


def _build_48_beam_tasks() -> list[tuple[str, float, float, list[dict]]]:
    """Generate 48 multi-latitude multi-band Galactic trials across four canonical upper-hemisphere radiation patterns."""
    rng = np.random.default_rng(20261231)
    lats_test = [-52.0, -41.0, -34.6, -25.6, -22.4, -12.0, +13.6, +24.6, +35.0, +40.4, +47.9, +53.1]
    beam_names = ("baseline", "cosine", "cos2", "monopole_null")
    tasks: list[tuple[str, float, float, list[dict]]] = []
    for true_bm in beam_names:
        lst_g, t_true_all = bf._galactic_synchrotron_sky_map(np.array(lats_test), beam_mode=true_bm)
        for idx_l, tla in enumerate(lats_test):
            tlo = float(rng.uniform(-150.0, 150.0))
            eps = []
            for k_ep in range(96):
                tu = 1_735_689_600.0 + k_ep * 900.0
                lst_obs = (float(bf.j2000_solar_gmst(tu)[0]) + math.radians(tlo)) % (2.0 * math.pi)
                tg = float(np.interp(lst_obs, lst_g, t_true_all[idx_l], period=2.0 * math.pi))
                r446 = 60.0 + 0.4 * math.sin(2.0 * math.pi * k_ep / 31.0)
                f49 = 48.0 + 0.8 * (r446 - 60.0) + 1.6 * math.log1p(0.85 * tg) + float(rng.normal(0.0, 0.045))
                f151 = 53.0 + 0.8 * (r446 - 60.0) + 0.18 * tg + float(rng.normal(0.0, 0.012))
                eps.append({
                    "utc": tu,
                    "bands": [],
                    "galactic_dicke": {
                        "fl_49_db": round(f49, 4), "fl_151_db": round(f151, 4), "fl_446_db": round(r446, 4),
                        "fl_49_db_gauss_bins": 680, "fl_151_db_gauss_bins": 680, "fl_446_db_gauss_bins": 680,
                    },
                })
            tasks.append((true_bm, tla, tlo, eps))
    return tasks


def _run_hi4pi_21cm_benchmark(npz_path: pathlib.Path) -> list[dict]:
    """Reproduce the 30-site Northern/Southern equinox and solstice 21 cm neutral-hydrogen benchmarks from HI4PI spectra."""
    sites_30 = [
        ("Effelsberg_DE", +50.5248, +6.8836), ("Onsala_SE", +57.3958, +11.9178), ("Dwingeloo_NL", +52.8121, +6.3962),
        ("Jodrell_UK", +53.2363, -2.3071), ("Nancay_FR", +47.3758, +2.1925), ("Medicina_IT", +44.5205, +11.6469),
        ("GreenBank_US", +38.4331, -79.8398), ("OwensValley_US", +37.2339, -118.2825), ("HatCreek_US", +40.8178, -121.4733),
        ("DRAO_CA", +49.3208, -119.6208), ("Arecibo_PR", +18.3442, -66.7528), ("Nobeyama_JP", +35.9442, +138.4722),
        ("Miyun_CN", +40.5578, +116.9756), ("Gauribidanur_IN", +13.6042, +77.4361), ("Fairbanks_US", +64.8581, -147.8497),
        ("Parkes_AU", -32.9984, +148.2635), ("MRO_Murchison_AU", -26.7033, +116.6708), ("Hobart_AU", -42.8056, +147.4389),
        ("Narrabri_AU", -30.3128, +149.5501), ("Warkworth_NZ", -36.4333, +174.6625), ("Awarua_NZ", -46.5290, +168.3797),
        ("HartRAO_ZA", -25.8897, +27.6854), ("MeerKAT_ZA", -30.7130, +21.4430), ("VillaElisa_AR", -34.8689, -58.1394),
        ("ALMA_CL", -23.0292, -67.7547), ("Atibaia_BR", -23.1856, -46.5583), ("Cachoeira_BR", -22.6844, -44.9839),
        ("Mauritius_MU", -20.1397, +57.7219), ("Jicamarca_PE", -11.9514, -76.8744), ("Malang_ID", -7.9489, +112.6599),
    ]
    npz = np.load(npz_path)
    ra_s, dec_s, v_lsr_grid, tb_k = npz["ra_rad"], npz["dec_rad"], npz["v_lsr_kms"], npz["tb_k"]
    sx, sy, sz = np.cos(dec_s) * np.cos(ra_s), np.cos(dec_s) * np.sin(ra_s), np.sin(dec_s)
    v_sol = 20000.0 * np.array([
        math.cos(math.radians(30.0)) * math.cos(math.radians(270.95)),
        math.cos(math.radians(30.0)) * math.sin(math.radians(270.95)),
        math.sin(math.radians(30.0)),
    ])
    sig_b = math.radians(24.0) / 2.35482
    v_rx_axis = np.linspace(-160.0, 160.0, 129)
    sig_t = 125.0 / math.sqrt(11850.0 * 600.0)
    t_sid = 86164.0905

    summaries = []
    for label_s, iso_s, seed_s in (
        ("hi4pi_21cm_14d_december_solstice", "2026-12-21T00:00:00Z", 20261221),
        ("hi4pi_21cm_14d_march_equinox", "2026-03-20T00:00:00Z", 20260320),
    ):
        rng = np.random.default_rng(seed_s)
        t0_b = float(datetime.datetime.strptime(iso_s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp())
        rows_s = []
        for idx_site, (sname, tla, tlo) in enumerate(sites_30):
            t_site0 = t0_b + (idx_site * 2.75 * 3600.0) % 86400.0
            lo_off = float(rng.uniform(-10000.0, 10000.0))
            v_lo_kms = (bf.C_MPS / 1000.0) * (lo_off / bf.HI_REST_HZ)
            phi_r = math.radians(tla)
            # Build 10-minute blind horn scan at t_site0 + 14-day sidereal-difference series
            _ = rng.uniform(-10000.0, 10000.0) if False else 0.0  # keep deterministic draw sequence
            # Draw initial 10m noise to match single-pass + 14d sequence
            _ = rng.normal(0.0, sig_t, size=len(v_rx_axis))
            hi_eps, fast_eps = [], []
            for d_k in range(14):
                for sub_h in (0.0, 8.0 * 3600.0):
                    tk = t_site0 + sub_h + d_k * t_sid
                    gm = float(bf.j2000_solar_gmst(tk)[0])
                    lst = gm + math.radians(tlo)
                    zx, zy, zz = math.cos(phi_r) * math.cos(lst), math.cos(phi_r) * math.sin(lst), math.sin(phi_r)
                    cz = zx * sx + zy * sy + zz * sz
                    wb = np.where(cz > 0.15, np.exp(-0.5 * (np.arccos(np.clip(cz, -1.0, 1.0)) / sig_b) ** 2), 0.0)
                    wb /= float(np.sum(wb))
                    ve = bf.earth_heliocentric_velocity_mps(np.array([tk]))[0]
                    v_eq = bf.OMEGA_EARTH * 6378137.0 * math.cos(phi_r)
                    vr = np.array([-v_eq * math.sin(lst), +v_eq * math.cos(lst), 0.0])
                    vp_kms = ((v_sol + ve + vr)[0] * sx + (v_sol + ve + vr)[1] * sy + (v_sol + ve + vr)[2] * sz) / 1000.0
                    ant_tb = np.zeros_like(v_rx_axis)
                    for ix in np.where(wb > 1e-4)[0]:
                        ant_tb += wb[ix] * np.interp(v_rx_axis + float(vp_kms[ix]) + v_lo_kms, v_lsr_grid, tb_k[ix], left=0.0, right=0.0)
                    noisy = ant_tb + rng.normal(0.0, sig_t, size=len(v_rx_axis))
                    base = float(np.median(noisy[np.abs(v_rx_axis) >= 120.0]))
                    cln = np.maximum(0.0, noisy - base - 2.2 * sig_t)
                    vc = float(np.sum(cln * v_rx_axis) / np.sum(cln)) if float(np.sum(cln)) > 1e-6 else float(v_rx_axis[int(np.argmax(noisy))])
                    hi_eps.append({"t": round(tk, 2), "f_hi_hz": round(bf.HI_REST_HZ * (1.0 - (vc * 1000.0) / bf.C_MPS), 2)})
                    if d_k == 0 and sub_h == 0.0:
                        fast_eps.append({"utc": round(tk, 2), "hi_21cm_fast": {"v_kms": [round(float(x), 2) for x in v_rx_axis], "ratio": [round(float(x / 125.0), 6) for x in noisy]}})
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump({"ionosphere_epochs": fast_eps, "hi_21cm_epochs": hi_eps}, tf)
                tp = tf.name
            try:
                sol = bf.solve_coldstart_nav(tp, no_satellites=True, no_pilot=True, natural_only=True)
            finally:
                with contextlib_suppress_oserror():
                    os.remove(tp)
            mla, mlo = float(sol["map_lat_deg"]), float(sol["map_lon_deg"])
            ela, elo = float(sol["posterior_mean_lat_deg"]), float(sol["posterior_mean_lon_deg"])
            rows_s.append({
                "station_id": sname, "true_lat_deg": tla, "true_lon_deg": tlo,
                "map_lat_deg": mla, "map_lon_deg": mlo, "mean_lat_deg": ela, "mean_lon_deg": elo,
                "map_err_km": round(float(bf.geodesic_distance_km(mla, mlo, tla, tlo)), 1),
                "mean_err_km": round(float(bf.geodesic_distance_km(ela, elo, tla, tlo)), 1),
            })
        summaries.append(summarize_cohort(rows_s, label_s))
    return summaries


def main() -> None:
    """Unpack the benchmark archives and reproduce Table 5 (default) or Tables 4-6 plus e-CALLISTO and HI4PI (--all)."""
    bench_dir = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Reproduce the global WebSDR, e-CALLISTO equinox/solstice, and HI4PI 21 cm benchmarks.")
    ap.add_argument("--archive", default=str(bench_dir / "websdr_24h_1464.tar.xz"), help="Primary 1,464-capture 24 h archive")
    ap.add_argument("--doubleblind-archive", default=str(bench_dir / "websdr_24h_doubleblind_219.tar.xz"), help="Prospective 219-capture double-blind 24 h archive")
    ap.add_argument("--fourwave-archive", default=str(bench_dir / "websdr_4wave_624.tar.xz"), help="Overnight 4-wave 624-capture archive (Table 4 and 40 h cohort)")
    ap.add_argument("--observatory-archive", default=str(bench_dir / "observatory_equinox_and_hi21cm.tar.xz"), help="Four-season e-CALLISTO and HI4PI 21 cm archive")
    ap.add_argument("--all", action="store_true", help="Also reproduce Table 4, Table 6 ablations, 40 h cohort, e-CALLISTO 4-season, and HI4PI 21 cm benchmarks")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)), help="Parallel worker processes")
    ap.add_argument("--out", default="", help="Optional path to save full per-station and summary JSON output")
    args = ap.parse_args()

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="bf_bench_") as td:
        td_p = pathlib.Path(td)
        d1 = td_p / "primary"
        d1.mkdir(parents=True, exist_ok=True)
        gt1, by_nid1 = _extract_archive(pathlib.Path(args.archive), d1, max_waves=9)
        stations1 = gt1["stations"]
        nids1_ge5 = sorted(k for k, v in by_nid1.items() if len(v) >= 5)
        tasks1 = [(k, stations1[k], by_nid1[k]) for k in nids1_ge5]

        db_path = pathlib.Path(args.doubleblind_archive)
        gt2: dict = {}
        by_nid2: dict[str, list[str]] = {}
        stations2: dict = {}
        tasks2: list[tuple[str, dict, list[str]]] = []
        if db_path.is_file():
            d2 = td_p / "doubleblind"
            d2.mkdir(parents=True, exist_ok=True)
            gt2, by_nid2 = _extract_archive(db_path, d2, max_waves=9)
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
        pooled_paths: dict[str, list[str]] = {k: by_nid1[k] for k in nids1_ge5}
        if rows2_ge3:
            by_id1 = {r["station_id"]: r for r in rows1_ge5}
            by_id2 = {r["station_id"]: r for r in rows2_ge5}
            pooled_ge5 = []
            for k in sorted(set(by_id1) | set(by_id2)):
                use_2 = k in by_id2 and (k not in by_id1 or by_id2[k]["waves"] >= by_id1[k]["waves"])
                pooled_ge5.append(by_id2[k] if use_2 else by_id1[k])
                pooled_paths[k] = by_nid2[k] if use_2 else by_nid1[k]
            cohorts.extend([
                summarize_cohort(rows2_ge5, "prospective_doubleblind_24h_ge5_all"),
                summarize_cohort([r for r in rows2_ge5 if not r["in_dev_42"]], "prospective_doubleblind_24h_ge5_holdout"),
                summarize_cohort([r for r in rows2_ge5 if r["kind"] != "kiwi"], "prospective_doubleblind_wideband_spyserver_ge5"),
                summarize_cohort([r for r in rows2_ge3 if r["true_lat_deg"] < 0.0 and not r["in_dev_42"]], "prospective_doubleblind_south_holdout_ge3"),
                summarize_cohort(pooled_ge5, "pooled_24h_ge5_waves_all"),
                summarize_cohort([r for r in pooled_ge5 if not r["in_dev_42"]], "pooled_24h_ge5_waves_blind_holdout"),
            ])

        extra_tables: dict = {}
        if args.all:
            # 1) Split-half blind quality self-consistency on pooled 182 stations
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                sh_rows = list(pool.map(_solve_splithalf, [(r, pooled_paths[r["station_id"]]) for r in pooled_ge5]))
            n_ho_tot = sum(1 for r in sh_rows if not r["in_dev_42"])
            sh_p35 = summarize_cohort([r for r in sh_rows if r["split_half_hemi_agree"] and r["split_half_discrepancy_km"] <= 3500.0], "pooled_split_half_le_3500km")
            sh_h35 = summarize_cohort([r for r in sh_rows if (not r["in_dev_42"]) and r["split_half_hemi_agree"] and r["split_half_discrepancy_km"] <= 3500.0], "holdout_split_half_le_3500km")
            sh_p18 = summarize_cohort([r for r in sh_rows if r["split_half_hemi_agree"] and r["split_half_discrepancy_km"] <= 1800.0], "pooled_split_half_le_1800km")
            sh_p35["retained_stations"] = f"{sh_p35['n']}/{len(sh_rows)} ({100.0 * sh_p35['n'] / max(1, len(sh_rows)):.1f}%)"
            sh_h35["retained_stations"] = f"{sh_h35['n']}/{n_ho_tot} ({100.0 * sh_h35['n'] / max(1, n_ho_tot):.1f}%)"
            sh_p18["retained_stations"] = f"{sh_p18['n']}/{len(sh_rows)} ({100.0 * sh_p18['n'] / max(1, len(sh_rows)):.1f}%)"
            extra_tables["split_half_blind_vetted"] = [sh_p35, sh_h35, sh_p18]

            # 2) Table 4 (4-wave overnight convergence) and Table 5 40-hour (10-13 waves) cohort
            fw_path = pathlib.Path(args.fourwave_archive)
            if fw_path.is_file():
                d4 = td_p / "fourwave"
                d4.mkdir(parents=True, exist_ok=True)
                gt4, by_nid4 = _extract_archive(fw_path, d4, max_waves=4)
                st4 = gt4["stations"]
                nids_4w = sorted(k for k, v in by_nid4.items() if len(v) == 4)
                nids_ge3w = sorted(k for k, v in by_nid4.items() if len(v) >= 3)
                nids_40h = sorted(k for k in (set(by_nid4) & set(by_nid1)) if len(by_nid4[k]) + len(by_nid1[k]) >= 10)
                with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                    r4_1 = list(pool.map(_solve_station, [(k, st4[k], [by_nid4[k][0]]) for k in nids_4w]))
                    r4_2 = list(pool.map(_solve_station, [(k, st4[k], by_nid4[k][:2]) for k in nids_4w]))
                    r4_3 = list(pool.map(_solve_station, [(k, st4[k], by_nid4[k][:3]) for k in nids_4w]))
                    r4_4 = list(pool.map(_solve_station, [(k, st4[k], by_nid4[k]) for k in nids_4w]))
                    r4_ge3 = list(pool.map(_solve_station, [(k, st4[k], by_nid4[k]) for k in nids_ge3w]))
                    r_40h = list(pool.map(_solve_station, [(k, stations1[k], by_nid4[k] + by_nid1[k]) for k in nids_40h]))
                extra_tables["table4_fourwave"] = [
                    summarize_cohort(r4_1, "table4_1_wave_10min"),
                    summarize_cohort(r4_2, "table4_2_waves_3.8h"),
                    summarize_cohort(r4_3, "table4_3_waves_6.1h"),
                    summarize_cohort(r4_4, "table4_4_waves_8.3h_all"),
                    summarize_cohort([r for r in r4_4 if not r["in_dev_42"]], "table4_4_waves_8.3h_blind_holdout"),
                    summarize_cohort(r4_ge3, "table4_ge3_waves_all"),
                ]
                extra_tables["table5_40h_10to13_waves"] = summarize_cohort(r_40h, "40h_10_to_13_waves_all")

            # 3) Table 6 observable decomposition & untuned w = 1 baseline
            base_src = pathlib.Path(bf.__file__).read_text(encoding="utf-8")
            ab_dir = td_p / "ablat_mods"
            ab_dir.mkdir(parents=True, exist_ok=True)
            ab_defs = {
                "single_10min_burst": base_src,
                "vlf_only": base_src,
                "hf_dicke_only": base_src.replace("for f_hi_m, ser_hi in ((25.61, hi_25_mw), (28.95, hi_28_mw)):", "for f_hi_m, ser_hi in ():", 1),
                "upper_hf_unref_only": base_src.replace("if len(spy_rio_mw) >= min_w_occ:", "if False and len(spy_rio_mw) >= min_w_occ:", 1),
                "untuned_unit_weights": (
                    base_src.replace("wt_bm = 1.40 / math.sqrt(float(len(valid_fb_mw)))", "wt_bm = 1.0 / math.sqrt(float(len(valid_fb_mw)))", 1)
                    .replace("ll_coarse += 0.85 * _bayes_varpro_tw(yv_v2", "ll_coarse += 1.0 * _bayes_varpro_tw(yv_v2", 1)
                    .replace("ll_coarse += 0.55 * _bayes_varpro_tw(yv_fc", "ll_coarse += 1.0 * _bayes_varpro_tw(yv_fc", 1)
                    .replace("ll_coarse += 0.85 * _bayes_varpro_tw(yv_rh", "ll_coarse += 1.0 * _bayes_varpro_tw(yv_rh", 1)
                    .replace("ll_coarse += 1.50 * (ll_sun9 - float(np.max(ll_sun9)))", "ll_coarse += 1.0 * (ll_sun9 - float(np.max(ll_sun9)))", 1)
                    .replace("ll_coarse += 1.10 * _bayes_varpro_tw(yv_h", "ll_coarse += 1.0 * _bayes_varpro_tw(yv_h", 1)
                    .replace("ll_coarse += 0.85 * _bayes_varpro_tw(yv_sr", "ll_coarse += 1.0 * _bayes_varpro_tw(yv_sr", 1)
                ),
            }
            t6_rows = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                for m_name, m_src in ab_defs.items():
                    mp = ab_dir / f"bf_{m_name}.py"
                    mp.write_text(m_src, encoding="utf-8")
                    ab_res = [r for r in pool.map(_solve_ablation_station, [(k, stations1[k], by_nid1[k], m_name, str(mp)) for k in nids1_ge5]) if r is not None]
                    s_all = summarize_cohort(ab_res, f"table6_{m_name}_all")
                    s_ho = summarize_cohort([r for r in ab_res if not r["in_dev_42"]], f"table6_{m_name}_holdout")
                    s_all["holdout_balanced_pct"] = s_ho["balanced_hemisphere_pct"]
                    t6_rows.append(s_all)
            extra_tables["table6_ablations"] = t6_rows

            # 4) Four-season e-CALLISTO Equinox/Solstice wideband observatory & HI4PI 21 cm benchmarks
            obs_path = pathlib.Path(args.observatory_archive)
            if obs_path.is_file():
                d_obs = td_p / "observatory"
                d_obs.mkdir(parents=True, exist_ok=True)
                with tarfile.open(obs_path, mode="r:xz") as tf:
                    try:
                        tf.extractall(d_obs, filter="data")
                    except TypeError:
                        tf.extractall(d_obs)
                c_gt = json.loads((d_obs / "ecallisto" / "callisto_ground_truth.json").read_text(encoding="utf-8"))["seasons"]
                c_tasks = []
                for s_tag, s_obj in sorted(c_gt.items()):
                    s_dir = d_obs / "ecallisto" / s_tag
                    for site_id, meta in sorted(s_obj["stations"].items()):
                        wps = [str(s_dir / f"wave_{w:02d}" / f"{site_id}.jsonl") for w in range(1, 10) if (s_dir / f"wave_{w:02d}" / f"{site_id}.jsonl").is_file()]
                        if len(wps) >= 5:
                            c_tasks.append((f"{s_tag}:{site_id}", {**meta, "kind": "ecallisto", "in_dev_42": False}, wps))
                with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                    c_rows = [r for r in pool.map(_solve_station, c_tasks) if r["waves"] >= 5]
                extra_tables["ecallisto_4season_wideband"] = [
                    summarize_cohort(c_rows, "ecallisto_all_4seasons"),
                    summarize_cohort([r for r in c_rows if "2026_03_equinox" in r["station_id"]], "ecallisto_march_equinox"),
                    summarize_cohort([r for r in c_rows if "2026_12_solstice" in r["station_id"]], "ecallisto_december_solstice"),
                    summarize_cohort([r for r in c_rows if "solstice" in r["station_id"]], "ecallisto_both_solstices"),
                ]
                d_c21 = d_obs / "ecallisto_21d_equinox"
                if (d_c21 / "ground_truth_21d.json").is_file():
                    gt21 = json.loads((d_c21 / "ground_truth_21d.json").read_text(encoding="utf-8"))["stations"]
                    c21_tasks = [(sid, {**meta, "kind": "ecallisto_21d", "in_dev_42": False}, [str(d_c21 / f"{sid}.jsonl")]) for sid, meta in sorted(gt21.items())]
                    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                        c21_rows = list(pool.map(_solve_station, c21_tasks))
                    extra_tables["ecallisto_21d_equinox_multisite"] = {
                        "summary": summarize_cohort(c21_rows, f"ecallisto_21d_march_equinox_{len(c21_rows)}sites"),
                        "stations": c21_rows,
                    }
                d_hi_hw = d_obs / "hi21cm_hardware"
                if (d_hi_hw / "ground_truth_hi21cm_hardware.json").is_file():
                    gt_h = json.loads((d_hi_hw / "ground_truth_hi21cm_hardware.json").read_text(encoding="utf-8"))["cases"]
                    hi_hw_rows = []
                    for cid_h, m_h in sorted(gt_h.items()):
                        tla_h, tlo_h = float(m_h["true_lat_deg"]), float(m_h["true_lon_deg"])
                        sol_h = bf.solve_coldstart_nav(str(d_hi_hw / f"{cid_h}.jsonl"), no_satellites=True, no_pilot=True, natural_only=True)
                        prov_h = bf._build_provenance("locate", argparse.Namespace(ephem=False, tle=None, natural_only=True, no_satellites=True), sol_h)
                        if prov_h["human_signals_used"] or prov_h["alerts"]:
                            raise RuntimeError(f"Unexpected human-signal provenance alert on {cid_h}: {prov_h}")
                        mla_h, mlo_h = float(sol_h["map_lat_deg"]), float(sol_h["map_lon_deg"])
                        ela_h, elo_h = float(sol_h["posterior_mean_lat_deg"]), float(sol_h["posterior_mean_lon_deg"])
                        hi_hw_rows.append({
                            "case_id": cid_h,
                            "site": m_h["site"],
                            "true_lat_deg": tla_h,
                            "true_lon_deg": tlo_h,
                            "map_lat_deg": mla_h,
                            "map_lon_deg": mlo_h,
                            "mean_lat_deg": ela_h,
                            "mean_lon_deg": elo_h,
                            "map_err_km": round(float(bf.geodesic_distance_km(mla_h, mlo_h, tla_h, tlo_h)), 1),
                            "mean_err_km": round(float(bf.geodesic_distance_km(ela_h, elo_h, tla_h, tlo_h)), 1),
                            "hemi_ok": bool((ela_h >= 0.0) == (tla_h >= 0.0)),
                            "hemi_prob": round(float(sol_h["hemisphere_probability"]), 4),
                        })
                    extra_tables["hi21cm_hardware_multisite"] = hi_hw_rows
                d_leo = d_obs / "leo_hardware_multisite"
                if (d_leo / "ground_truth_leo.json").is_file():
                    gt_l = json.loads((d_leo / "ground_truth_leo.json").read_text(encoding="utf-8"))["cases"]
                    leo_rows = []
                    empty_hf = d_leo / "_empty_hf.json"
                    empty_hf.write_text(json.dumps({"ionosphere_epochs": []}), encoding="utf-8")
                    for cid, cmeta in sorted(gt_l.items()):
                        c_dir = d_leo / cid
                        pfs = [str(c_dir / pf) for pf in cmeta["pass_files"]]
                        tla_l, tlo_l = float(cmeta["true_lat_deg"]), float(cmeta["true_lon_deg"])
                        sol_l = bf.solve_coldstart_nav(str(empty_hf), pfs, no_satellites=False, no_pilot=True, natural_only=False)
                        lc_l = sol_l.get("leo_coplanar", {})
                        entry_l: dict = {
                            "case_id": cid,
                            "site": cmeta["site"],
                            "true_lat_deg": tla_l,
                            "true_lon_deg": tlo_l,
                            "used_passes": lc_l.get("used_passes"),
                            "fitted_h_km": lc_l.get("fitted_h_km"),
                            "fitted_inc_deg": lc_l.get("fitted_inc_deg"),
                            "fitted_n_pearls": lc_l.get("fitted_n_pearls"),
                            "best_abs_lat_deg": lc_l.get("best_abs_lat_deg"),
                            "abs_lat_err_deg": round(abs(float(lc_l.get("best_abs_lat_deg") or 0.0) - abs(tla_l)), 2),
                            "rms_hz": lc_l.get("rms_hz"),
                        }
                        if cmeta.get("has_colocated_sky") and (c_dir / "colocated_sky.jsonl").is_file():
                            sol_ls = bf.solve_coldstart_nav(str(c_dir / "colocated_sky.jsonl"), pfs, no_satellites=False, no_pilot=True, natural_only=False)
                            mla_ls, mlo_ls = float(sol_ls["map_lat_deg"]), float(sol_ls["map_lon_deg"])
                            ela_ls, elo_ls = float(sol_ls["posterior_mean_lat_deg"]), float(sol_ls["posterior_mean_lon_deg"])
                            entry_l["with_sky_mean_lat_deg"] = ela_ls
                            entry_l["with_sky_map_err_km"] = round(float(bf.geodesic_distance_km(mla_ls, mlo_ls, tla_l, tlo_l)), 1)
                            entry_l["with_sky_mean_err_km"] = round(float(bf.geodesic_distance_km(ela_ls, elo_ls, tla_l, tlo_l)), 1)
                            entry_l["with_sky_hemi_ok"] = bool((ela_ls >= 0.0) == (tla_l >= 0.0))
                            entry_l["with_sky_hemi_prob"] = round(float(sol_ls["hemisphere_probability"]), 4)
                        leo_rows.append(entry_l)
                    extra_tables["leo_hardware_multisite"] = leo_rows
                extra_tables["hi4pi_21cm_equinox_solstice"] = _run_hi4pi_21cm_benchmark(d_obs / "hi4pi_21cm" / "hi4pi_obs_192_sphere.npz")
                with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                    bm_res = list(pool.map(_solve_beam_trial, _build_48_beam_tasks()))
                bm_summary: dict = {}
                for bm_k in ("baseline", "cosine", "cos2", "monopole_null"):
                    sub_b = [x for x in bm_res if x["true_beam"] == bm_k]
                    bm_summary[bm_k] = {
                        "fixed_baseline_median_map_km": round(float(np.median([x["base_map_km"] for x in sub_b])), 1),
                        "blind_auto_median_map_km": round(float(np.median([x["auto_map_km"] for x in sub_b])), 1),
                        "beam_id_matches": f"{sum(1 for x in sub_b if x['id_ok'])}/{len(sub_b)}",
                    }
                bm_summary["overall_beam_id"] = f"{sum(1 for x in bm_res if x['id_ok'])}/{len(bm_res)}"
                extra_tables["beam_marginalization_48_trials"] = bm_summary

    report = {
        "wall_seconds": round(time.time() - t0, 2),
        "primary_unique_stations": gt1["unique_stations"],
        "primary_captures": gt1["total_captures"],
        "doubleblind_unique_stations": gt2.get("unique_stations", 0),
        "doubleblind_captures": gt2.get("total_captures", 0),
        "pooled_unique_stations": len(set(stations1) | set(stations2)),
        "pooled_captures": int(gt1["total_captures"]) + int(gt2.get("total_captures", 0)),
        "cohorts": cohorts,
        **({"extended_benchmarks": extra_tables} if extra_tables else {}),
    }
    if args.out:
        pathlib.Path(args.out).write_text(
            json.dumps({**report, "primary_stations": rows1_ge5, "doubleblind_stations": rows2_ge3, "pooled_stations": pooled_ge5}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
