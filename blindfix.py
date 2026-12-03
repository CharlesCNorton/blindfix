#!/usr/bin/env python3
"""blindfix.py -- Zero-almanac, zero-bit terrestrial geolocation, orbital Doppler gravimetry,
and 1,420.4058 MHz 21 cm neutral hydrogen radiometry using an RTL-SDR and optional Flipper Zero.

Commands:
    python blindfix.py selftest
    python blindfix.py pilot --allow-tx
    python blindfix.py leo-arc --segments 3 --seg-seconds 45 --allow-tx --out pass1.json
    python blindfix.py fit-orbit pass1.json --lat <deg>
    python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --allow-tx --out survey.json
    python blindfix.py blind-coldstart --survey-json survey.json --passes pass1.json pass2.json
    python blindfix.py tle-locate pass1.json pass2.json --tle catalog.tle
    python blindfix.py ephem --lat <deg> --lon <deg>
    python blindfix.py hi-folded --lat <deg> --lon <deg> --cycles 10 --allow-tx
    python blindfix.py hi-ref --lat <deg> --lon <deg> --out on.npz --allow-tx
    python blindfix.py hi-diff --on on.npz --off off.npz

Self-contained single-file implementation requiring Python 3.10+, numpy (scipy optional;
pyserial optional when --allow-tx drives a Flipper Zero on USB 0483:5740), and rtl_sdr.
Decodes zero satellite packet bits in blind-coldstart and tle-locate modes.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HI_REST_HZ = 1_420_405_751.77
C_MPS = 299_792_458.0
C_KMS = 299_792.458
GM_EARTH = 3.986004418e14
OMEGA_EARTH = 7.2921150e-5
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

FLIPPER_VID = 0x0483
FLIPPER_PID = 0x5740
FLIPPER_SCRATCH = "/ext/blindfix"

OOK650_HEADER = (
    "Filetype: Flipper SubGhz RAW File\n"
    "Version: 1\n"
    "Frequency: {freq}\n"
    "Preset: FuriHalSubGhzPresetOok650Async\n"
    "Protocol: RAW\n"
)


# ---------------------------------------------------------------------------
# Standalone hardware drivers (RTL-SDR + Flipper Zero USB CDC)
# ---------------------------------------------------------------------------

def find_rtl_sdr() -> str:
    env_bin = os.environ.get("RTL_SDR", "").strip()
    if env_bin and pathlib.Path(env_bin).is_file():
        return env_bin
    which_bin = shutil.which("rtl_sdr")
    if which_bin:
        return which_bin
    exe_name = "rtl_sdr.exe" if os.name == "nt" else "rtl_sdr"
    home = pathlib.Path.home()
    for pat in (f"rtl-sdr*/**/{exe_name}", f"Downloads/rtl-sdr*/**/{exe_name}"):
        hits = sorted(home.glob(pat))
        if hits:
            return str(hits[-1])
    raise SystemExit("rtl_sdr binary not found; add rtl_sdr to PATH or set RTL_SDR=/path/to/rtl_sdr")


def make_raw_sub(pulses_us: list[int], freq_hz: int = 433_920_000) -> str:
    lines = [OOK650_HEADER.format(freq=int(freq_hz)).rstrip("\n")]
    chunk: list[str] = []
    for v in pulses_us:
        chunk.append(str(int(v)))
        if len(chunk) >= 64:
            lines.append("RAW_Data: " + " ".join(chunk))
            chunk = []
    if chunk:
        lines.append("RAW_Data: " + " ".join(chunk))
    return "\n".join(lines) + "\n"


def find_flipper_port(explicit_port: str | None = None) -> str:
    if explicit_port:
        return explicit_port
    env_p = os.environ.get("FLIPPER_PORT", "").strip()
    if env_p:
        return env_p
    try:
        import serial.tools.list_ports as list_ports
    except ImportError as exc:
        raise SystemExit("pyserial is required for --allow-tx Flipper control (pip install pyserial)") from exc
    for p in list_ports.comports():
        if p.vid == FLIPPER_VID and p.pid == FLIPPER_PID:
            return p.device
    raise SystemExit("Flipper Zero (USB 0483:5740) not found; attach USB or pass --ppm <val> for passive mode")


class FlipperCLI:
    """Minimal standalone Flipper Zero serial CLI session."""

    PROMPT = b">: "
    CHUNK = 512

    def __init__(self, port: str | None = None, baud: int = 115200) -> None:
        import serial
        self.port = find_flipper_port(port)
        self.ser = serial.Serial(self.port, baudrate=baud, timeout=0.05, write_timeout=2.0)

    def __enter__(self) -> "FlipperCLI":
        self.sync_prompt()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.ser.close()
        except Exception:
            pass

    def _read_prompt(self, timeout: float = 5.0) -> tuple[bytes, bool]:
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if chunk:
                buf.extend(chunk)
            elif buf.endswith(self.PROMPT):
                return bytes(buf), True
        return bytes(buf), buf.endswith(self.PROMPT)

    def _read_until(self, token: bytes, timeout: float = 4.0) -> tuple[bytes, bool]:
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if chunk:
                buf.extend(chunk)
                if token in buf:
                    return bytes(buf), True
            elif buf.endswith(self.PROMPT):
                return bytes(buf), False
        return bytes(buf), False

    def _send(self, line: str) -> None:
        self.ser.reset_input_buffer()
        self.ser.write(line.encode("utf-8") + b"\r")
        self.ser.flush()

    def sync_prompt(self) -> None:
        self._read_prompt(2.0)
        self.ser.write(b"\x03")
        self.ser.flush()
        _, ok = self._read_prompt(2.5)
        if not ok:
            self.ser.write(b"\r" * self.CHUNK)
            self.ser.flush()
            _, ok = self._read_prompt(4.0)
        if not ok:
            raise TimeoutError(f"Flipper CLI prompt not reachable on {self.port}")
        time.sleep(0.05)
        self.ser.reset_input_buffer()

    def cmd(self, line: str, timeout: float = 8.0) -> str:
        self._send(line)
        raw, ok = self._read_prompt(timeout)
        if not ok:
            self.ser.write(b"\x03")
            self.ser.flush()
            self._read_prompt(2.0)
            raise TimeoutError(f"Flipper CLI command timed out: {line}")
        text = raw.decode("utf-8", errors="replace")
        if text.endswith(">: "):
            text = text[:-3]
        parts = text.split("\r\n", 1)
        return parts[1].strip() if len(parts) > 1 else text.strip()

    def begin(self, line: str) -> None:
        self._send(line)

    def end(self, timeout: float = 12.0) -> str:
        raw, ok = self._read_prompt(timeout)
        if not ok:
            self.ser.write(b"\x03")
            self.ser.flush()
            self._read_prompt(2.0)
        return raw.decode("utf-8", errors="replace")

    def mkdir(self, remote_dir: str) -> None:
        self.cmd(f"storage mkdir {remote_dir}", timeout=4.0)

    def remove(self, remote_path: str) -> None:
        try:
            self.cmd(f"storage remove {remote_path}", timeout=4.0)
        except Exception:
            pass

    def write_text(self, remote_path: str, content: str) -> None:
        self.remove(remote_path)
        data = content.encode("utf-8")
        for i in range(0, max(1, len(data)), self.CHUNK):
            piece = data[i : i + self.CHUNK]
            self._send(f"storage write_chunk {remote_path} {len(piece)}")
            raw_r, ready = self._read_until(b"Ready", timeout=4.0)
            if not ready:
                raise RuntimeError(f"Flipper storage write_chunk did not report Ready: {raw_r!r}")
            time.sleep(0.01)
            if self.ser.in_waiting:
                self.ser.read(self.ser.in_waiting)
            self.ser.write(piece)
            self.ser.flush()
            _, ok = self._read_prompt(timeout=6.0)
            if not ok:
                raise RuntimeError(f"Flipper storage write_chunk timed out at offset {i}")


def capture_iq(freq_hz: int, rate_hz: int, gain_db: float, seconds: float, tag: str = "cap") -> tuple[np.ndarray, float]:
    rtl = find_rtl_sdr()
    nsamp = int(round(rate_hz * seconds))
    with tempfile.TemporaryDirectory(prefix="bf_iq_") as tmpdir:
        iq_path = pathlib.Path(tmpdir) / f"{tag}.iq"
        p = subprocess.run(
            [rtl, "-d", "0", "-f", str(int(freq_hz)), "-s", str(int(rate_hz)), "-g", f"{gain_db:.1f}", "-n", str(nsamp), str(iq_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=seconds + 30.0,
            check=False,
        )
        t1 = time.time()
        if not iq_path.is_file() or iq_path.stat().st_size < 8192:
            err = (p.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"rtl_sdr capture failed ({tag}, rc={p.returncode}): {err}")
        raw = np.fromfile(iq_path, dtype=np.uint8)
    t_start = t1 - (len(raw) / 2.0) / rate_hz
    if raw.size > 65536:
        t_start += 32768.0 / rate_hz
        raw = raw[65536:]
    iq = (raw[0::2].astype(np.float32) - 127.5) + 1j * (raw[1::2].astype(np.float32) - 127.5)
    iq -= np.mean(iq)
    return iq, t_start


def measure_flipper_pilot_once(fz: FlipperCLI, sub_info: tuple[str, int, int]) -> dict:
    """Measure Flipper harmonic transfer standard (3 x 433.92 = 1,301.76 MHz, or 4 x 315.00 = 1,260.00 MHz on JP units)."""
    sub_path, _, f_harm_hz = sub_info
    rtl = find_rtl_sdr()
    rate = 1_024_000
    nfft = 131_072
    with tempfile.TemporaryDirectory(prefix="bf_pilot_") as tmpdir:
        iq_path = pathlib.Path(tmpdir) / "pilot.iq"
        p_rtl = subprocess.Popen(
            [rtl, "-d", "0", "-f", str(f_harm_hz), "-s", str(rate), "-g", "29.7", "-n", str(int(1.4 * rate)), str(iq_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.35)
        t_tx = time.time()
        fz.cmd(f"subghz tx_from_file {sub_path} 1 0", timeout=6.0)
        try:
            p_rtl.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            p_rtl.kill()
            p_rtl.wait(timeout=2.0)
        raw = np.fromfile(iq_path, dtype=np.uint8)
    time.sleep(0.20)
    if raw.size > 32768:
        raw = raw[32768:]
    iq = (raw[0::2].astype(np.float32) - 127.5) + 1j * (raw[1::2].astype(np.float32) - 127.5)
    iq -= np.mean(iq)
    nseg = len(iq) // nfft
    win = np.hanning(nfft).astype(np.float32)
    spec = (np.abs(np.fft.fftshift(np.fft.fft(iq[: nseg * nfft].reshape(nseg, nfft) * win, axis=1), axes=1)) ** 2).mean(axis=0)
    mid = nfft // 2
    spec[mid - 4 : mid + 5] = np.median(spec)
    df = rate / nfft
    span = int(60_000 / df)
    pk = (mid - span) + int(np.argmax(spec[mid - span : mid + span]))
    if 1 <= pk < nfft - 1:
        y0, y1, y2 = math.log(float(spec[pk - 1]) + 1e-18), math.log(float(spec[pk]) + 1e-18), math.log(float(spec[pk + 1]) + 1e-18)
        denom = 2.0 * (2.0 * y1 - y0 - y2)
        delta = (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    offset_hz = ((pk + delta) - mid) * df
    tone_lin = float(np.sum(spec[pk - 3 : pk + 4]))
    floor_lin = float(np.median(spec))
    ppm = 1e6 * offset_hz / float(f_harm_hz)
    return {
        "t": round(t_tx, 3),
        "harmonic_hz": f_harm_hz,
        "offset_hz": round(offset_hz, 2),
        "ppm": round(ppm, 5),
        "tone_db": round(10.0 * math.log10(tone_lin + 1e-18), 3),
        "floor_db": round(10.0 * math.log10(floor_lin + 1e-18), 3),
        "snr_db": round(10.0 * math.log10((tone_lin / (7.0 * floor_lin)) + 1e-18), 2),
    }


def _select_flipper_band(fz: FlipperCLI, sub_path: str) -> tuple[str, int, int]:
    """Select an unlocked sub-GHz band on the attached Flipper Zero across US/EU/AU (433.92 MHz) and JP (315.00 MHz) regions."""
    for f_fund, harm_k in [(433_920_000, 3), (315_000_000, 4), (868_350_000, 2), (915_000_000, 1)]:
        fz.write_text(sub_path, make_raw_sub([40000, -1000] * 18, freq_hz=f_fund))
        probe = fz.cmd(f"subghz tx_from_file {sub_path} 1 0", timeout=5.0)
        if "restricted" not in probe.lower() and "error" not in probe.lower() and "blocked" not in probe.lower():
            return (sub_path, f_fund, f_fund * harm_k)
    raise RuntimeError("All candidate ISM pilot frequencies were rejected by Flipper region lock; use --ppm <val> instead")


def with_pilot_session(allow_tx: bool, fixed_ppm: float | None, port: str | None, fn):
    if allow_tx:
        sub_path = f"{FLIPPER_SCRATCH}/_bf_pilot.sub"
        with FlipperCLI(port=port) as fz:
            fz.mkdir(FLIPPER_SCRATCH)
            sub_info = _select_flipper_band(fz, sub_path)
            try:
                return fn(fz, sub_info)
            finally:
                fz.remove(sub_path)
    if fixed_ppm is None:
        raise SystemExit("Pass --allow-tx for live Flipper crystal calibration or --ppm <val> for passive mode")
    return fn(None, ("", 0, 0))


# ---------------------------------------------------------------------------
# Numerical, Astronomical, and Orbital Physics Core
# ---------------------------------------------------------------------------

def psd_welch(iq: np.ndarray, nfft: int = 1024) -> np.ndarray:
    nseg = len(iq) // nfft
    win = np.hanning(nfft).astype(np.float32)
    p = (np.abs(np.fft.fftshift(np.fft.fft(iq[: nseg * nfft].reshape(nseg, nfft) * win, axis=1), axes=1)) ** 2).mean(axis=0).astype(np.float64)
    mid = nfft // 2
    p[mid - 2 : mid + 3] = 0.5 * (p[mid - 4] + p[mid + 4])
    return p


def solve_nls(res_fn, x0_arr, lo_arr=-np.inf, hi_arr=np.inf, soft_scale: float = 0.0, max_nfev: int = 200):
    try:
        from scipy.optimize import least_squares
        return least_squares(
            res_fn,
            x0=x0_arr,
            bounds=(lo_arr, hi_arr),
            loss=("soft_l1" if soft_scale > 0 else "linear"),
            f_scale=(soft_scale if soft_scale > 0 else 1.0),
            ftol=1e-6,
            xtol=1e-8,
            max_nfev=max_nfev,
        )
    except ImportError:
        x = np.clip(np.array(x0_arr, dtype=np.float64), lo_arr, hi_arr)
        lam = 1e-2
        for _ in range(min(80, max_nfev)):
            f0 = res_fn(x)
            w = 1.0 / np.sqrt(1.0 + (f0 / soft_scale) ** 2) if soft_scale > 0 else np.ones_like(f0)
            fw = f0 * w
            jac = np.zeros((len(f0), len(x)), dtype=np.float64)
            for j in range(len(x)):
                eps_j = max(1e-6, abs(x[j]) * 1e-5)
                xp = x.copy()
                xp[j] += eps_j
                jac[:, j] = (res_fn(xp) - f0) / eps_j
            jw = jac * w[:, None]
            a_mat = jw.T @ jw + lam * np.diag(np.maximum(np.diag(jw.T @ jw), 1e-6))
            step = -np.linalg.lstsq(a_mat, jw.T @ fw, rcond=None)[0]
            xn = np.clip(x + step, lo_arr, hi_arr)
            fn = res_fn(xn) * w
            if float(np.sum(fn ** 2)) < float(np.sum(fw ** 2)):
                x = xn
                lam = max(lam * 0.3, 1e-7)
                if float(np.linalg.norm(step)) < 1e-6:
                    break
            else:
                lam = min(lam * 5.0, 1e6)
        f_fin = res_fn(x)
        jac_fin = np.zeros((len(f_fin), len(x)), dtype=np.float64)
        for j in range(len(x)):
            eps_j = max(1e-6, abs(x[j]) * 1e-5)
            xp = x.copy()
            xp[j] += eps_j
            jac_fin[:, j] = (res_fn(xp) - f_fin) / eps_j

        class _Res:
            pass

        r_obj = _Res()
        r_obj.x, r_obj.fun, r_obj.jac = x, f_fin, jac_fin
        return r_obj


def local_earth_radius_m(lat_deg: float, alt_m: float = 0.0) -> float:
    b = WGS84_A * (1.0 - WGS84_F)
    lat_r = math.radians(lat_deg)
    r_ell = math.sqrt(
        ((WGS84_A * WGS84_A * math.cos(lat_r)) ** 2 + (b * b * math.sin(lat_r)) ** 2)
        / ((WGS84_A * math.cos(lat_r)) ** 2 + (b * math.sin(lat_r)) ** 2)
    )
    return r_ell + alt_m


def wgs84_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n_c = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    return np.array([
        (n_c + alt_m) * math.cos(lat) * math.cos(lon),
        (n_c + alt_m) * math.cos(lat) * math.sin(lon),
        (n_c * (1.0 - WGS84_E2) + alt_m) * math.sin(lat),
    ])


def astro_zenith_and_lsr(utc_dt: datetime.datetime, lat_deg: float, lon_deg: float) -> dict:
    y, m = utc_dt.year, utc_dt.month
    d = utc_dt.day + (utc_dt.hour + utc_dt.minute / 60.0 + utc_dt.second / 3600.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + (a // 4)
    jd = math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + b - 1524.5
    t_cent = (jd - 2451545.0) / 36525.0
    gmst_deg = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * t_cent * t_cent) % 360.0
    lst_deg = (gmst_deg + lon_deg) % 360.0
    ra_deg, dec_deg = lst_deg, lat_deg
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    u_eq = np.array([math.cos(dec_r) * math.cos(ra_r), math.cos(dec_r) * math.sin(ra_r), math.sin(dec_r)])
    r_gal = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [+0.4941094279, -0.4448296300, +0.7469822445],
        [-0.8676661490, -0.1980763734, +0.4559837762],
    ])
    u_gal = r_gal @ u_eq
    b_deg = math.degrees(math.asin(float(np.clip(u_gal[2], -1.0, 1.0))))
    l_deg = math.degrees(math.atan2(float(u_gal[1]), float(u_gal[0]))) % 360.0
    n_days = jd - 2451545.0
    g_rad = math.radians((357.528 + 0.9856003 * n_days) % 360.0)
    lam_sun = math.radians(((280.460 + 0.9856474 * n_days) % 360.0) + 1.915 * math.sin(g_rad) + 0.020 * math.sin(2 * g_rad))
    eps = math.radians(23.439 - 0.0000004 * n_days)
    v_orb_mag = 29.78 * (1.0 + 0.0167 * math.cos(g_rad))
    lam_vel = lam_sun - 0.5 * math.pi
    v_earth = v_orb_mag * np.array([math.cos(lam_vel), math.cos(eps) * math.sin(lam_vel), math.sin(eps) * math.sin(lam_vel)])
    v_sun_lsr = 20.0 * np.array([
        math.cos(math.radians(30.0)) * math.cos(math.radians(270.95)),
        math.cos(math.radians(30.0)) * math.sin(math.radians(270.95)),
        math.sin(math.radians(30.0)),
    ])
    v_proj = float(np.dot(v_earth + v_sun_lsr, u_eq))
    return {
        "utc": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "jd": round(jd, 5),
        "lst_hms": f"{int(lst_deg / 15.0):02d}h{int((lst_deg / 15.0 % 1) * 60):02d}m{((lst_deg / 15.0 * 60) % 1) * 60:04.1f}s",
        "zenith_ra_deg": round(ra_deg, 4),
        "zenith_dec_deg": round(dec_deg, 4),
        "galactic_l_deg": round(l_deg, 3),
        "galactic_b_deg": round(b_deg, 3),
        "v_obs_lsr_proj_kms": round(v_proj, 3),
    }


def interpolate_pilot_ppm(t_query: np.ndarray, pilots: list[dict]) -> np.ndarray:
    pt = np.array([p["t"] for p in pilots], dtype=np.float64)
    pp = np.array([p["ppm"] for p in pilots], dtype=np.float64)
    if len(pt) >= 3 and abs(pp[-1] - pp[0]) > 0.01:
        t0 = pt[0]
        span = max(10.0, float(pt[-1] - t0))
        sol = solve_nls(
            lambda x: (x[0] + x[1] * np.exp(-(pt - t0) / x[2])) - pp,
            np.array([pp[-1], pp[0] - pp[-1], 0.35 * span]),
            [float(np.min(pp)) - 2.0, -5.0, 3.0],
            [float(np.max(pp)) + 2.0, +5.0, 600.0],
        )
        return sol.x[0] + sol.x[1] * np.exp(-(t_query - t0) / sol.x[2])
    return np.interp(t_query, pt, pp)


def extract_lband_bursts(iq: np.ndarray, t_start: float, f_lo_hz: int, rate_hz: int) -> list[dict]:
    """Matched-filter burst + CW-preamble + z^4 carrier frequency extractor (zero packet bits decoded)."""
    nfft_c = 512
    nstep = len(iq) // nfft_c
    win_c = np.hanning(nfft_c).astype(np.float32)
    wf = np.abs(np.fft.fftshift(np.fft.fft(iq[: nstep * nfft_c].reshape(nstep, nfft_c) * win_c, axis=1), axes=1)) ** 2
    freqs_c = f_lo_hz + np.fft.fftshift(np.fft.fftfreq(nfft_c, 1.0 / rate_hz))
    b_idx = np.where((freqs_c >= f_lo_hz - 270_000.0) & (freqs_c <= f_lo_hz + 270_000.0))[0]
    wf_sub = wf[:, b_idx]
    f_sub = freqs_c[b_idx]
    wf_norm = wf_sub / (np.median(wf_sub, axis=0) + 1e-12)

    pad_f = np.pad(wf_norm.astype(np.float64), ((0, 0), (3, 3)), mode="edge")
    cs_f = np.pad(np.cumsum(pad_f, axis=1), ((0, 0), (1, 0)))
    wf_fs = (cs_f[:, 7:] - cs_f[:, :-7]) / 7.0
    pad_t = np.pad(wf_fs, ((12, 11), (0, 0)), mode="edge")
    cs_t = np.pad(np.cumsum(pad_t, axis=0), ((1, 0), (0, 0)))
    wf_ts = ((cs_t[24:, :] - cs_t[:-24, :]) / 24.0).astype(np.float32)

    bg_med = float(np.median(wf_ts))
    bg_sig = float(np.median(np.abs(wf_ts - bg_med))) * 1.4826 + 1e-9
    z_score = (wf_ts - bg_med) / bg_sig
    trig_t, trig_f = np.where(z_score >= 7.5)
    if len(trig_t) == 0:
        return []

    order = np.argsort(z_score[trig_t, trig_f])[::-1]
    used = np.zeros(len(order), dtype=bool)
    bursts = []
    w_len = 320
    nfft_p = 4096
    fs_d = rate_hz / 16.0
    f_grid = np.fft.fftshift(np.fft.fftfreq(nfft_p, 1.0 / fs_d))
    in_ch_idx = np.where(np.abs(f_grid) <= 22_000.0)[0]
    win_p = np.hanning(w_len)

    for pos, idx_o in enumerate(order):
        if used[pos]:
            continue
        it, jf = int(trig_t[idx_o]), int(trig_f[idx_o])
        z_pk = float(z_score[it, jf])
        used |= (np.abs(trig_t[order] - it) <= 140) & (np.abs(trig_f[order] - jf) <= 18)

        f_coarse = float(f_sub[jf])
        s0, s1 = max(0, (it - 40) * nfft_c), min(len(iq), (it + 80) * nfft_c)
        snip = iq[s0:s1]
        if len(snip) < 8192:
            continue

        t_vec = np.arange(len(snip), dtype=np.float64) / rate_hz
        bb = snip.astype(np.complex128) * np.exp(-2j * math.pi * (f_coarse - f_lo_hz) * t_vec)
        n_dec = len(bb) // 16
        bb_d = bb[: n_dec * 16].reshape(n_dec, 16).mean(axis=1)

        starts = np.arange(0, max(1, len(bb_d) - w_len), 64)
        segs = np.stack([bb_d[st : st + w_len] for st in starts], axis=0) * win_p[None, :]
        sp_all = np.abs(np.fft.fftshift(np.fft.fft(segs, n=nfft_p, axis=1), axes=1)) ** 2
        med_all = np.median(sp_all, axis=1) + 1e-18
        sp_in = sp_all[:, in_ch_idx]
        pk_cols = np.argmax(sp_in, axis=1)
        ratios = sp_in[np.arange(len(starts)), pk_cols] / med_all
        best_row = int(np.argmax(ratios))
        best_cw_snr = float(ratios[best_row])
        full_idx = int(in_ch_idx[int(pk_cols[best_row])])
        sp_row = sp_all[best_row]
        if 1 <= full_idx < nfft_p - 1:
            y0, y1, y2 = math.log(float(sp_row[full_idx - 1]) + 1e-18), math.log(float(sp_row[full_idx]) + 1e-18), math.log(float(sp_row[full_idx + 1]) + 1e-18)
            den = y0 - 2.0 * y1 + y2
            dlt = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        else:
            dlt = 0.0
        best_f_cw = float(f_grid[full_idx]) + dlt * (fs_d / nfft_p)
        best_step_t = (float(starts[best_row]) + 0.5 * w_len) / fs_d

        env = np.convolve(np.abs(bb_d) ** 2, np.ones(64) / 64.0, mode="same")
        active = env > 0.35 * np.max(env)
        z4_snr_db, f_z4 = 0.0, 0.0
        if int(np.sum(active)) >= 256:
            seg_act = bb_d[active]
            seg_u = seg_act / np.maximum(np.abs(seg_act), 1e-9) * np.sqrt(np.abs(seg_act))
            sp4 = np.abs(np.fft.fftshift(np.fft.fft(seg_u ** 4, n=8192))) ** 2
            fg4 = np.fft.fftshift(np.fft.fftfreq(8192, 1.0 / fs_d))
            m4 = np.abs(fg4) <= 60_000.0
            i4 = int(np.where(m4)[0][int(np.argmax(sp4[m4]))])
            med4 = float(np.median(sp4[m4])) + 1e-18
            z4_snr_db = 10.0 * math.log10(float(sp4[i4]) / med4 + 1e-18)
            f_z4 = float(fg4[i4]) / 4.0

        cw_snr_db = 10.0 * math.log10(best_cw_snr + 1e-18)
        if z_pk < 9.0 or max(cw_snr_db, z4_snr_db) < 14.2:
            continue
        bursts.append({
            "t": round(t_start + (s0 / rate_hz) + best_step_t, 4),
            "f_raw_hz": round(f_coarse + best_f_cw, 2),
            "f_z4_hz": round(f_coarse + f_z4, 2),
            "z_rad": round(z_pk, 2),
            "cw_snr_db": round(cw_snr_db, 2),
            "z4_snr_db": round(z4_snr_db, 2),
            "dur_ms": round(float(np.sum(active)) / fs_d * 1000.0, 2),
        })
        if len(bursts) >= 120:
            break

    bursts.sort(key=lambda x: x["t"])
    return bursts


def eci_rotating_doppler(
    t: np.ndarray,
    u0: float,
    raan: float,
    h_km: float,
    df0_hz: float,
    f_ref: float,
    lat_deg: float,
    alt_m: float = 0.0,
    inc_deg: float = 86.4,
    gm_val: float = GM_EARTH,
) -> tuple[np.ndarray, np.ndarray]:
    lat = math.radians(lat_deg)
    n_curv = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    r_xy = (n_curv + alt_m) * math.cos(lat)
    r_z = (n_curv * (1.0 - WGS84_E2) + alt_m) * math.sin(lat)

    r_orb = WGS84_A + h_km * 1000.0
    om = math.sqrt(gm_val / (r_orb ** 3))
    u = u0 + om * t
    inc = math.radians(inc_deg)
    cu, su = np.cos(u), np.sin(u)
    ci, si = np.cos(inc), math.sin(inc)
    co, so = np.cos(raan), np.sin(raan)
    xs = r_orb * (co * cu - so * su * ci)
    ys = r_orb * (so * cu + co * su * ci)
    zs = r_orb * (su * si)
    vu = r_orb * om
    vxs = vu * (-co * su - so * cu * ci)
    vys = vu * (-so * su + co * cu * ci)
    vzs = vu * (cu * si)

    th = OMEGA_EARTH * t
    ct, st = np.cos(th), np.sin(th)
    xo, yo, zo = r_xy * ct, r_xy * st, np.full_like(t, r_z)
    vxo, vyo, vzo = -r_xy * OMEGA_EARTH * st, r_xy * OMEGA_EARTH * ct, np.zeros_like(t)

    dx, dy, dz = xs - xo, ys - yo, zs - zo
    dvx, dvy, dvz = vxs - vxo, vys - vyo, vzs - vzo
    rho = np.sqrt(dx * dx + dy * dy + dz * dz)
    rdot = (dx * dvx + dy * dvy + dz * dvz) / np.maximum(rho, 1.0)
    f_tx = f_ref + df0_hz
    return f_tx - f_tx * (rdot / C_MPS), rho


def _normalize_burst_channels(bursts: list[dict], pilots: list[dict] | None) -> tuple[list[tuple[int, float, float, float, float]], float]:
    t_all = np.array([b["t"] for b in bursts], dtype=np.float64)
    if pilots and "f_raw_hz" in bursts[0]:
        ppm_all = interpolate_pilot_ppm(t_all, pilots)
        for b, ppm_val in zip(bursts, ppm_all):
            b["sdr_ppm_at_t"] = round(float(ppm_val), 5)
            b["f_corr_hz"] = round(float(b["f_raw_hz"]) / (1.0 + float(ppm_val) * 1e-6), 2)
    elif "f_corr_hz" not in bursts[0]:
        for b in bursts:
            b["f_corr_hz"] = float(b["f_raw_hz"])

    t0_ref = float(bursts[0]["t"])
    stl_channels = [1_626_083_333.33, 1_626_250_000.00, 1_626_416_666.67]
    f_med = float(np.median([b["f_corr_hz"] for b in bursts]))
    if 1_625_950_000.0 <= f_med <= 1_626_600_000.0:
        f_ref = 1_626_416_666.67
        pts = []
        for idx_b, b in enumerate(bursts):
            f_sky = float(b["f_corr_hz"])
            ch_near = min(stl_channels, key=lambda fc: abs(f_sky - fc))
            if abs(f_sky - ch_near) <= 45_000.0:
                f_eq = f_ref + (f_sky - ch_near) * (f_ref / ch_near)
                pts.append((idx_b, float(b["t"]) - t0_ref, f_eq, ch_near, float(b.get("cw_snr_db", 0.0))))
        return pts, f_ref
    f_ref = round(f_med, -3)
    pts = [(i, float(b["t"]) - t0_ref, float(b["f_corr_hz"]), f_ref, float(b.get("cw_snr_db", 0.0))) for i, b in enumerate(bursts)]
    return pts, f_ref


def fit_tracks_and_invert_orbit(bursts: list[dict], lat_deg: float, pilots: list[dict] | None = None) -> dict:
    if not bursts:
        return {"tracks": []}
    pts, f_ref = _normalize_burst_channels(bursts, pilots)
    if len(pts) < 5:
        return {"tracks": []}

    r_earth = local_earth_radius_m(lat_deg)
    tc = np.array([p[1] for p in pts], dtype=np.float64)
    fc = np.array([p[2] for p in pts], dtype=np.float64)
    used_mask = np.zeros(len(pts), dtype=bool)
    tracks_out = []

    lat_rad = math.radians(lat_deg)
    branches = [
        ("ascending_east",  lat_rad,  +0.03),
        ("ascending_west",  lat_rad,  -0.12),
        ("descending_east", math.pi - lat_rad, math.pi + 0.12),
        ("descending_west", math.pi - lat_rad, math.pi - 0.03),
    ]

    for _ in range(2):
        rem = np.where(~used_mask)[0]
        if len(rem) < 5:
            break
        tr_t, tr_f = tc[rem], fc[rem]

        # Estimate unconstrained spherical altitude first so constellation altitude is never assumed
        def res_sph_init(p: np.ndarray) -> np.ndarray:
            t_tca_p, psi_p, h_p, df0_p = p
            r_o = r_earth + h_p * 1000.0
            om = math.sqrt(GM_EARTH / (r_o ** 3))
            dt = tr_t - t_tca_p
            cpsi = math.cos(psi_p) * np.cos(om * dt)
            rho = np.sqrt(r_earth ** 2 + r_o ** 2 - 2.0 * r_earth * r_o * cpsi)
            rdot = (r_earth * r_o * math.cos(psi_p) * om * np.sin(om * dt)) / rho
            f_tx = f_ref + df0_p
            return (f_tx - f_tx * (rdot / C_MPS)) - tr_f

        s_h0 = solve_nls(
            res_sph_init,
            np.array([float(np.median(tr_t)), 0.05, 780.0, float(np.median(tr_f) - f_ref)]),
            [-250.0, 0.0001, 300.0, -50000.0],
            [350.0, 0.45, 2000.0, 50000.0],
            soft_scale=35.0,
        )
        h_seed = float(np.clip(s_h0.x[2], 400.0, 1500.0))

        best_branch = None
        for bname, u_i, raan_i in branches:
            sol_r = solve_nls(
                lambda p: eci_rotating_doppler(tr_t, p[0], p[1], h_seed, p[2], f_ref, lat_deg)[0] - tr_f,
                np.array([u_i, raan_i, float(np.median(tr_f) - f_ref)]),
                [u_i - 0.6, raan_i - 0.6, -50000.0],
                [u_i + 0.6, raan_i + 0.6, +50000.0],
                soft_scale=25.0,
            )
            res = np.abs(eci_rotating_doppler(tr_t, sol_r.x[0], sol_r.x[1], h_seed, sol_r.x[2], f_ref, lat_deg)[0] - tr_f)
            inl_local = np.where(res < 60.0)[0]
            if len(inl_local) < 5:
                continue
            ti, fi = tr_t[inl_local], tr_f[inl_local]
            sol_g = solve_nls(
                lambda p: eci_rotating_doppler(ti, p[0], p[1], h_seed, p[3], f_ref, lat_deg, gm_val=p[2] * GM_EARTH)[0] - fi,
                np.array([sol_r.x[0], sol_r.x[1], 1.0, sol_r.x[2]]),
                [u_i - 0.7, raan_i - 0.7, 0.4, -50000.0],
                [u_i + 0.7, raan_i + 0.7, 2.0, +50000.0],
            )
            rms_g = float(np.sqrt(np.mean(sol_g.fun ** 2)))
            score = (len(inl_local), -rms_g)
            if best_branch is None or score > best_branch[0]:
                best_branch = (score, bname, u_i, raan_i, inl_local, sol_r)

        if best_branch is None:
            break
        _, bname, u_i, raan_i, inl_local, sol_r = best_branch
        global_inl = rem[inl_local]
        used_mask[global_inl] = True
        ti, fi = tc[global_inl], fc[global_inl]
        if float(np.max(ti) - np.min(ti)) < 15.0:
            continue

        def res_sph_h(p: np.ndarray) -> np.ndarray:
            t_tca_p, psi_p, h_p, df0_p = p
            r_o = r_earth + h_p * 1000.0
            om = math.sqrt(GM_EARTH / (r_o ** 3))
            dt = ti - t_tca_p
            cpsi = math.cos(psi_p) * np.cos(om * dt)
            rho = np.sqrt(r_earth ** 2 + r_o ** 2 - 2.0 * r_earth * r_o * cpsi)
            rdot = (r_earth * r_o * math.cos(psi_p) * om * np.sin(om * dt)) / rho
            f_tx = f_ref + df0_p
            return (f_tx - f_tx * (rdot / C_MPS)) - fi

        sol_sph = solve_nls(res_sph_h, np.array([float(np.median(ti)), 0.04, h_seed, sol_r.x[2]]), [-220.0, 0.0001, 250.0, -50000.0], [280.0, 0.45, 2500.0, 50000.0])
        dof = max(1, len(ti) - 4)
        cov_sph = np.linalg.pinv(sol_sph.jac.T @ sol_sph.jac) * (float(np.sum(sol_sph.fun ** 2)) / dof)
        sig_sph = np.sqrt(np.maximum(0.0, np.diag(cov_sph)))
        h_fit_sph = float(sol_sph.x[2])

        sol_h_eci = solve_nls(
            lambda p: eci_rotating_doppler(ti, p[0], p[1], p[2], p[3], f_ref, lat_deg)[0] - fi,
            np.array([sol_r.x[0], sol_r.x[1], h_fit_sph, sol_r.x[2]]),
            [u_i - 0.7, raan_i - 0.7, 250.0, -50000.0],
            [u_i + 0.7, raan_i + 0.7, 2500.0, +50000.0],
        )
        # Solve GM ratio at the spherical free altitude (and at nominal 780 km if near the 780 km shell)
        h_gm_ref = 780.0 if abs(h_fit_sph - 780.0) <= 60.0 else h_fit_sph
        sol_gm = solve_nls(
            lambda p: eci_rotating_doppler(ti, p[0], p[1], h_gm_ref, p[3], f_ref, lat_deg, gm_val=p[2] * GM_EARTH)[0] - fi,
            np.array([sol_r.x[0], sol_r.x[1], 1.0, sol_r.x[2]]),
            [u_i - 0.7, raan_i - 0.7, 0.4, -50000.0],
            [u_i + 0.7, raan_i + 0.7, 2.0, +50000.0],
        )
        cov_g = np.linalg.pinv(sol_gm.jac.T @ sol_gm.jac) * (float(np.sum(sol_gm.fun ** 2)) / dof)
        sig_g = np.sqrt(np.maximum(0.0, np.diag(cov_g)))

        t_fine = np.linspace(float(np.min(ti)) - 60.0, float(np.max(ti)) + 60.0, 3001)
        _, rho_fine = eci_rotating_doppler(t_fine, sol_gm.x[0], sol_gm.x[1], h_gm_ref, sol_gm.x[3], f_ref, lat_deg, gm_val=sol_gm.x[2] * GM_EARTH)
        idx_min = int(np.argmin(rho_fine))
        rho_min_m = float(rho_fine[idx_min])
        r_oh = WGS84_A + h_gm_ref * 1000.0
        sin_el = (r_oh ** 2 - r_earth ** 2 - rho_min_m ** 2) / (2.0 * r_earth * rho_min_m)
        el_max_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
        rms_hz = float(np.sqrt(np.mean(sol_gm.fun ** 2)))

        tracks_out.append({
            "rank": len(tracks_out) + 1,
            "pass_branch": bname,
            "n_bursts": int(len(ti)),
            "arc_span_s": round(float(np.max(ti) - np.min(ti)), 2),
            "t_tca_rel_s": round(float(t_fine[idx_min]), 2),
            "slant_range_min_km": round(rho_min_m / 1000.0, 2),
            "max_elevation_deg": round(el_max_deg, 2),
            "spherical_free_altitude_km": round(h_fit_sph, 1),
            "spherical_altitude_1sigma_km": round(float(sig_sph[2]), 1),
            "eci_free_altitude_km": round(float(sol_h_eci.x[2]), 1),
            "gm_reference_altitude_km": round(h_gm_ref, 1),
            "gm_ratio": round(float(sol_gm.x[2]), 4),
            "gm_ratio_1sigma": round(float(sig_g[2]), 4),
            "gm_measured_m3_s2": float(f"{sol_gm.x[2] * GM_EARTH:.4e}"),
            "residual_rms_hz": round(rms_hz, 2),
            "residual_rms_mps": round(rms_hz / f_ref * C_MPS, 3),
        })

    return {"tracks": tracks_out}


def _extract_dominant_track_from_file(json_path: str) -> tuple[np.ndarray, np.ndarray, float]:
    d = json.loads(pathlib.Path(json_path).read_text(encoding="utf-8"))
    arc = d.get("leo_arc") or d.get("iridium_arc") or d
    pilots = arc.get("pilots") or []
    bursts = arc.get("bursts") or arc.get("bursts_sample") or []
    if not bursts:
        return np.array([]), np.array([]), 1_626_416_666.67
    pts, f_ref = _normalize_burst_channels(bursts, pilots)
    if len(pts) < 6:
        return np.array([]), np.array([]), f_ref
    t0_ref = float(bursts[0]["t"])
    ts_a = np.array([t0_ref + p[1] for p in pts], dtype=np.float64)
    fs_a = np.array([p[2] for p in pts], dtype=np.float64)
    dt = ts_a - ts_a[0]
    df_a = fs_a - fs_a[0]
    sl = (df_a[-1] - df_a[0]) / max(0.2, dt[-1] / 100.0)
    s1 = solve_nls(lambda c: np.polyval(c, dt / 100.0) - df_a, np.array([0.0, 0.0, 0.0, sl, 0.0]), -np.inf, np.inf, soft_scale=120.0)
    s2 = solve_nls(lambda c: np.polyval(c, dt / 100.0) - df_a, s1.x, -np.inf, np.inf, soft_scale=25.0)
    inl = np.abs(np.polyval(s2.x, dt / 100.0) - df_a) < 60.0
    return ts_a[inl], fs_a[inl], f_ref


def _tle_ecef(l1: str, l2: str, unix_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    j2 = 1.08262668e-3
    ep_yr = int(l1[18:20])
    yr = 2000 + ep_yr if ep_yr < 57 else 1900 + ep_yr
    t_ep = (datetime.datetime(yr, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=float(l1[20:32]) - 1.0)).timestamp()
    inc, raan0 = math.radians(float(l2[8:16])), math.radians(float(l2[17:25]))
    ecc = float("0." + l2[26:33].strip())
    argp0, m0 = math.radians(float(l2[34:42])), math.radians(float(l2[43:51]))
    n0 = float(l2[52:63]) * 2.0 * math.pi / 86400.0
    a1 = (GM_EARTH / (n0 * n0)) ** (1.0 / 3.0)
    p_slr = a1 * (1.0 - ecc * ecc)
    d1 = 0.75 * j2 * (WGS84_A / p_slr) ** 2 * (3.0 * math.cos(inc) ** 2 - 1.0) / ((1.0 - ecc * ecc) ** 1.5)
    n_bar = n0 / (1.0 + d1)
    a_bar = (GM_EARTH / (n_bar * n_bar)) ** (1.0 / 3.0)
    p_bar = a_bar * (1.0 - ecc * ecc)
    fac = 1.5 * n_bar * j2 * (WGS84_A / p_bar) ** 2
    dt = unix_times - t_ep
    raan = raan0 - fac * math.cos(inc) * dt
    argp = argp0 + 0.5 * fac * (5.0 * math.cos(inc) ** 2 - 1.0) * dt
    e_an = m0 + (n_bar + 0.5 * fac * math.sqrt(1.0 - ecc * ecc) * (3.0 * math.cos(inc) ** 2 - 1.0)) * dt
    m_an = e_an.copy()
    for _ in range(6):
        e_an = e_an - (e_an - ecc * np.sin(e_an) - m_an) / (1.0 - ecc * np.cos(e_an))
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + ecc) * np.sin(0.5 * e_an), np.sqrt(1.0 - ecc) * np.cos(0.5 * e_an))
    u = argp + nu
    si2 = math.sin(inc) ** 2
    r_osc = a_bar * (1.0 - ecc * np.cos(e_an)) - 0.25 * j2 * (WGS84_A ** 2 / p_bar) * ((3.0 * si2 - 2.0) - si2 * np.cos(2.0 * u))
    u_osc = u - 0.125 * j2 * (WGS84_A / p_bar) ** 2 * si2 * np.sin(2.0 * u)
    cu, su, co, so, ci, si = np.cos(u_osc), np.sin(u_osc), np.cos(raan), np.sin(raan), math.cos(inc), math.sin(inc)
    er = np.stack([co * cu - so * su * ci, so * cu + co * su * ci, su * si], axis=1)
    et = np.stack([-co * su - so * cu * ci, -so * su + co * cu * ci, cu * si], axis=1)
    r_m = r_osc[:, None] * er
    v_mps = (np.sqrt(GM_EARTH / p_bar) * ecc * np.sin(nu))[:, None] * er + (np.sqrt(GM_EARTH / p_bar) * (1.0 + ecc * np.cos(nu)))[:, None] * et
    d_jd = (unix_times / 86400.0 + 2440587.5) - 2451545.0
    th = np.radians((280.46061837 + 360.98564736629 * d_jd + 0.000387933 * (d_jd / 36525.0) ** 2) % 360.0)
    ct, st = np.cos(th), np.sin(th)
    x_e, y_e = ct * r_m[:, 0] + st * r_m[:, 1], -st * r_m[:, 0] + ct * r_m[:, 1]
    return np.stack([x_e, y_e, r_m[:, 2]], axis=1), np.stack([ct * v_mps[:, 0] + st * v_mps[:, 1] + OMEGA_EARTH * y_e, -st * v_mps[:, 0] + ct * v_mps[:, 1] - OMEGA_EARTH * x_e, v_mps[:, 2]], axis=1)


# ---------------------------------------------------------------------------
# Subcommand Implementations
# ---------------------------------------------------------------------------

def cmd_ephem(args: argparse.Namespace) -> None:
    print(json.dumps(astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), args.lat, args.lon), indent=2))


def cmd_pilot(args: argparse.Namespace) -> None:
    if not args.allow_tx:
        raise SystemExit("pilot transmits on an unlocked sub-GHz ISM band and requires --allow-tx")
    res = with_pilot_session(True, None, args.port, lambda fz, sub: measure_flipper_pilot_once(fz, sub))
    print(json.dumps(res, indent=2))


def cmd_hi_folded(args: argparse.Namespace) -> None:
    def _run(fz, sub):
        pilot = measure_flipper_pilot_once(fz, sub) if fz is not None else {"ppm": float(args.ppm), "t": time.time()}
        ephem = astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), args.lat, args.lon)
        rate, nfft, gain = 2_400_000, 1024, args.gain
        f_center_sdr = int(round(HI_REST_HZ * (1.0 + pilot["ppm"] * 1e-6)))
        hop_hz = int(round(args.throw_khz * 500.0))
        f_lo_a, f_lo_b = f_center_sdr - hop_hz, f_center_sdr + hop_hz
        acc_a = np.zeros(nfft, dtype=np.float64)
        acc_b = np.zeros(nfft, dtype=np.float64)
        for cyc in range(args.cycles):
            if cyc % 2 == 0:
                iq_a, _ = capture_iq(f_lo_a, rate, gain, args.dwell, "hia")
                iq_b, _ = capture_iq(f_lo_b, rate, gain, args.dwell, "hib")
            else:
                iq_b, _ = capture_iq(f_lo_b, rate, gain, args.dwell, "hib")
                iq_a, _ = capture_iq(f_lo_a, rate, gain, args.dwell, "hia")
            acc_a += psd_welch(iq_a, nfft)
            acc_b += psd_welch(iq_b, nfft)
        r_bb = acc_a / np.maximum(acc_b, 1e-12) - 1.0
        f_bb = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / rate))
        fit_mask = (np.abs(f_bb) <= 850_000.0) & (np.abs(f_bb - hop_hz) > 140_000.0) & (np.abs(f_bb + hop_hz) > 140_000.0)
        med_r = float(np.median(r_bb[fit_mask]))
        mad_r = float(np.median(np.abs(r_bb[fit_mask] - med_r))) * 1.4826 + 1e-9
        clean_fit = fit_mask & (np.abs(r_bb - med_r) <= 4.0 * mad_r)
        r_flat = r_bb - np.polyval(np.polyfit(f_bb[clean_fit] / 1e6, r_bb[clean_fit], deg=4), f_bb / 1e6)
        df_bin = rate / nfft
        shift_bins = int(round(hop_hz / df_bin))
        mid = nfft // 2
        half_span = int(round((hop_hz - 150_000.0) / df_bin))
        idx_offsets = np.arange(-half_span, half_span + 1)
        folded = 0.5 * (r_flat[mid + shift_bins + idx_offsets] - r_flat[mid - shift_bins + idx_offsets])
        folded_sm = np.convolve(folded, np.ones(8) / 8.0, mode="same") * args.tsys
        v_lsr = C_KMS * (-idx_offsets * df_bin) / HI_REST_HZ + ephem["v_obs_lsr_proj_kms"]
        wing_fl = np.convolve(r_flat, np.ones(8) / 8.0, mode="same") * args.tsys
        return {
            "ephemeris": ephem,
            "pilot": pilot,
            "cycles": args.cycles,
            "wing_1sigma_4kms_K": round(float(np.std(wing_fl[clean_fit])), 3),
            "profile": [{"v_lsr_kms": round(float(v_lsr[i]), 2), "T_K": round(float(folded_sm[i]), 3)} for i in range(0, len(v_lsr), 4)],
        }

    print(json.dumps(with_pilot_session(args.allow_tx, args.ppm, args.port, _run), indent=2))


def cmd_hi_ref(args: argparse.Namespace) -> None:
    def _run(fz, sub):
        pilot = measure_flipper_pilot_once(fz, sub) if fz is not None else {"ppm": float(args.ppm), "t": time.time()}
        ephem = astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), args.lat, args.lon)
        rate, nfft = 2_400_000, 1024
        f_center_sdr = int(round(HI_REST_HZ * (1.0 + pilot["ppm"] * 1e-6)))
        n_chunks = max(1, int(round(args.seconds / 10.0)))
        chunk_s = args.seconds / n_chunks
        acc = np.zeros(nfft, dtype=np.float64)
        for i in range(n_chunks):
            iq, _ = capture_iq(f_center_sdr, rate, args.gain, chunk_s, f"ref{i}")
            acc += psd_welch(iq, nfft)
        psd = acc / n_chunks
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_p, psd=psd, f_center_sdr=f_center_sdr, rate=rate, nfft=nfft, pilot_ppm=pilot["ppm"], ephemeris_json=json.dumps(ephem))
        return {"saved": str(out_p), "ephemeris": ephem, "pilot": pilot}

    print(json.dumps(with_pilot_session(args.allow_tx, args.ppm, args.port, _run), indent=2))


def cmd_hi_diff(args: argparse.Namespace) -> None:
    on_d = np.load(args.on, allow_pickle=False)
    off_d = np.load(args.off, allow_pickle=False)
    psd_on = on_d["psd"].astype(np.float64)
    psd_off = off_d["psd"].astype(np.float64)
    rate = float(on_d["rate"])
    nfft = int(on_d["nfft"])
    ephem_on = json.loads(str(on_d["ephemeris_json"]))
    ephem_off = json.loads(str(off_d["ephemeris_json"]))
    ratio = psd_on / np.maximum(psd_off, 1e-12) - 1.0
    f_bb = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / rate))
    v_lsr = C_KMS * (-f_bb) / HI_REST_HZ + ephem_on["v_obs_lsr_proj_kms"]
    wing = (np.abs(v_lsr) >= 110.0) & (np.abs(v_lsr) <= 190.0)
    base = np.polyval(np.polyfit(v_lsr[wing], ratio[wing], deg=2), v_lsr)
    temp_k = np.convolve((ratio - base) * args.tsys, np.ones(8) / 8.0, mode="same")
    core = (v_lsr >= -85.0) & (v_lsr <= 25.0)
    print(json.dumps({
        "on_ephemeris": ephem_on,
        "off_ephemeris": ephem_off,
        "wing_1sigma_4kms_K": round(float(np.std(temp_k[wing])), 3),
        "plane_mean_K": round(float(np.mean(temp_k[core])), 3),
        "plane_peak_K": round(float(np.max(temp_k[core])), 3),
        "profile": [{"v_lsr_kms": round(float(v_lsr[i]), 2), "T_K": round(float(temp_k[i]), 3)} for i in range(0, nfft, 8) if abs(v_lsr[i]) <= 180.0],
    }, indent=2))


def cmd_leo_arc(args: argparse.Namespace) -> None:
    def _run(fz, sub):
        f_lo = int(round(args.freq_mhz * 1e6))
        rate = 2_048_000
        pilots = [measure_flipper_pilot_once(fz, sub)] if fz is not None else [{"t": time.time(), "ppm": float(args.ppm)}]
        all_bursts: list[dict] = []
        for seg_i in range(args.segments):
            iq_seg, t_st = capture_iq(f_lo, rate, args.gain, args.seg_seconds, f"leo{seg_i}")
            if fz is not None:
                pilots.append(measure_flipper_pilot_once(fz, sub))
            else:
                pilots.append({"t": time.time(), "ppm": float(args.ppm)})
            all_bursts.extend(extract_lband_bursts(iq_seg, t_st, f_lo, rate))
            del iq_seg
        if all_bursts:
            t_all = np.array([b["t"] for b in all_bursts], dtype=np.float64)
            ppm_all = interpolate_pilot_ppm(t_all, pilots)
            for b, ppm_t in zip(all_bursts, ppm_all):
                b["sdr_ppm_at_t"] = round(float(ppm_t), 5)
                b["f_corr_hz"] = round(b["f_raw_hz"] / (1.0 + float(ppm_t) * 1e-6), 2)
        fit = fit_tracks_and_invert_orbit(all_bursts, args.lat, pilots=pilots) if args.lat is not None else {"tracks": []}
        res = {"pilots": pilots, "total_bursts": len(all_bursts), "orbit_inversion": fit, "bursts": all_bursts}
        if args.out:
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return {"pilots": pilots, "total_bursts": len(all_bursts), "tracks": fit["tracks"]}

    print(json.dumps(with_pilot_session(args.allow_tx, args.ppm, args.port, _run), indent=2))


def cmd_fit_orbit(args: argparse.Namespace) -> None:
    data = json.loads(pathlib.Path(args.json_file).read_text(encoding="utf-8"))
    arc = data.get("leo_arc") or data.get("iridium_arc") or data
    bursts = arc.get("bursts") or arc.get("bursts_sample") or []
    pilots = arc.get("pilots")
    print(json.dumps(fit_tracks_and_invert_orbit(bursts, args.lat, pilots=pilots), indent=2))


def cmd_tle_locate(args: argparse.Namespace) -> None:
    tle_lines = [ln.strip() for ln in pathlib.Path(args.tle).read_text(encoding="utf-8").splitlines() if ln.strip()]
    sats = [(tle_lines[i], tle_lines[i + 1], tle_lines[i + 2]) for i in range(0, len(tle_lines) - 2, 3) if tle_lines[i + 1].startswith("1 ")]
    t1, f1, f_ref = _extract_dominant_track_from_file(args.pass1)
    t2, f2, _ = _extract_dominant_track_from_file(args.pass2)
    sat_p1 = [(name, *_tle_ecef(l1, l2, t1)) for name, l1, l2 in sats]
    sat_p2 = [(name, *_tle_ecef(l1, l2, t2)) for name, l1, l2 in sats]
    seeds = []
    for s_b, (name_b, r2, v2) in enumerate(sat_p2):
        u_m = r2[len(r2) // 2] / np.linalg.norm(r2[len(r2) // 2])
        lat_s = math.degrees(math.asin(float(u_m[2])))
        lon_s = math.degrees(math.atan2(float(u_m[1]), float(u_m[0])))
        for dlon in [-3.5, +3.5]:
            sol = solve_nls(
                lambda p: (f_ref + p[2]) - (f_ref + p[2]) * (np.sum((r2 - wgs84_ecef(p[0], p[1])[None, :]) * v2, axis=1) / np.linalg.norm(r2 - wgs84_ecef(p[0], p[1])[None, :], axis=1) / C_MPS) - f2,
                np.array([np.clip(lat_s, -84, 84), ((lon_s + dlon + 180) % 360) - 180, float(np.median(f2) - f_ref)]),
                [-85.0, -180.0, -50000.0], [85.0, 180.0, 50000.0],
            )
            rms2 = float(np.sqrt(np.mean(sol.fun ** 2)))
            ro = wgs84_ecef(sol.x[0], sol.x[1])
            if rms2 < 40.0 and np.all(np.sum((r2 - ro[None, :]) * ro[None, :], axis=1) > 0):
                seeds.append((rms2, s_b, name_b, float(sol.x[0]), float(sol.x[1]), float(sol.x[2])))
    winners = []
    for _, s_b, name_b, lat0, lon0, df0_b in seeds:
        ro0 = wgs84_ecef(lat0, lon0)
        r2_b, v2_b = sat_p2[s_b][1], sat_p2[s_b][2]
        for _, (name_a, r1_a, v1_a) in enumerate(sat_p1):
            if np.mean(np.sum((r1_a - ro0[None, :]) * ro0[None, :], axis=1)) <= 0:
                continue
            dr1 = r1_a - ro0[None, :]
            df0_a = float(np.mean(f1 - (f_ref - f_ref * (np.sum(dr1 * v1_a, axis=1) / np.linalg.norm(dr1, axis=1) / C_MPS))))
            sol_j = solve_nls(
                lambda p: np.concatenate([
                    (f_ref + p[2]) - (f_ref + p[2]) * (np.sum((r1_a - wgs84_ecef(p[0], p[1])[None, :]) * v1_a, axis=1) / np.linalg.norm(r1_a - wgs84_ecef(p[0], p[1])[None, :], axis=1) / C_MPS) - f1,
                    (f_ref + p[3]) - (f_ref + p[3]) * (np.sum((r2_b - wgs84_ecef(p[0], p[1])[None, :]) * v2_b, axis=1) / np.linalg.norm(r2_b - wgs84_ecef(p[0], p[1])[None, :], axis=1) / C_MPS) - f2,
                ]),
                np.array([lat0, lon0, df0_a, df0_b]),
                [-85.0, -180.0, -60000.0, -60000.0], [85.0, 180.0, 60000.0, 60000.0],
            )
            ro_f = wgs84_ecef(sol_j.x[0], sol_j.x[1])
            if np.all(np.sum((r1_a - ro_f[None, :]) * ro_f[None, :], axis=1) > 0) and np.all(np.sum((r2_b - ro_f[None, :]) * ro_f[None, :], axis=1) > 0):
                rms_j = float(np.sqrt(np.mean(sol_j.fun ** 2)))
                if rms_j < 50.0:
                    winners.append((rms_j, name_a, name_b, float(sol_j.x[0]), float(sol_j.x[1])))
    winners.sort(key=lambda x: x[0])
    out, seen = [], set()
    for rms_j, na, nb, la, lo in winners:
        pk = (na, nb, round(la, 1), round(lo, 1))
        if pk not in seen:
            seen.add(pk)
            out.append({"rank": len(out) + 1, "sat_pass1": na, "sat_pass2": nb, "lat_deg": round(la, 5), "lon_deg": round(lo, 5), "joint_rms_hz": round(rms_j, 2)})
        if len(out) >= 5:
            break
    print(json.dumps({"solutions": out}, indent=2))


def cmd_coldstart_survey(args: argparse.Namespace) -> None:
    """Capture global zero-bit ITU cellular/FM ratios, 26-34 MHz MUF profile, 1090 MHz rate, 50/60 Hz hum, and LEO pass."""
    def _cap(fc: int, rate: int, gain: float, sec: float, tag: str) -> tuple[np.ndarray, float]:
        time.sleep(0.18)
        return capture_iq(fc, rate, gain, sec, tag)

    bands_cell = [
        ("B12_13_FCC_742M",  [734_000_000, 749_000_000]),
        ("B28_APT_773M",     [763_000_000, 778_000_000]),
        ("B20_CEPT_806M",    [796_000_000, 814_000_000]),
        ("B5_CLR_881M",      [874_000_000, 888_000_000]),
        ("B8_EGSM_942M",     [932_000_000, 952_000_000]),
    ]
    cell_pwr = {}
    for bname, flist in bands_cell:
        vals = [10.0 * math.log10(float(np.mean(np.abs(_cap(fc, 2_400_000, 25.4, 0.20, "cell")[0]) ** 2)) + 1e-12) for fc in flist]
        cell_pwr[bname] = round(float(np.mean(vals)), 2)
    r2_vs_r13 = 0.5 * (cell_pwr["B12_13_FCC_742M"] + cell_pwr["B5_CLR_881M"]) - 0.5 * (max(cell_pwr["B20_CEPT_806M"], cell_pwr["B28_APT_773M"]) + cell_pwr["B8_EGSM_942M"])

    odd_s, even_s = [], []
    for fc in [91_000_000, 95_000_000, 99_000_000, 103_000_000, 106_500_000]:
        iq, _ = _cap(fc, 2_400_000, 20.7, 0.20, "fm")
        sp = psd_welch(iq, 4096)
        freqs = fc + np.fft.fftshift(np.fft.fftfreq(4096, 1.0 / 2_400_000))
        fl = float(np.median(sp))
        for k100 in range(int((fc - 1_000_000) // 100_000), int((fc + 1_000_000) // 100_000) + 1):
            f_ch = k100 * 100_000.0
            if 88_100_000 <= f_ch <= 107_900_000:
                m = np.abs(freqs - f_ch) <= 35_000.0
                pdb = 10.0 * math.log10(float(np.mean(sp[m])) / (fl + 1e-18) + 1e-18)
                (odd_s if k100 % 2 == 1 else even_s).append(pdb)
    iq_jp, _ = _cap(82_000_000, 2_400_000, 20.7, 0.20, "fmjp")
    sp_jp = psd_welch(iq_jp, 4096)
    jp_p95 = float(np.percentile(10.0 * np.log10(sp_jp + 1e-12), 95) - np.median(10.0 * np.log10(sp_jp + 1e-12)))

    t_utc = time.time()
    hf_pts = []
    for fc in [26_200_000, 27_185_000, 28_400_000, 29_600_000, 34_000_000]:
        iq, _ = _cap(fc, 2_048_000, 49.6, 1.5, "hf")
        pb = psd_welch(iq, 4096)
        pdb = 10.0 * np.log10(pb + 1e-12)
        fl = float(np.median(pdb))
        hf_pts.append({"f_mhz": round(fc / 1e6, 3), "floor_db": round(fl, 2), "p95_excess_db": round(float(np.percentile(pdb, 95) - fl), 2)})

    iq1090, _ = _cap(1_090_000_000, 2_000_000, 49.6, 2.0, "env1090")
    amp = np.abs(iq1090)
    med_a = float(np.median(amp))
    sig_a = float(np.median(np.abs(amp - med_a))) * 1.4826 + 1e-6
    hits = np.where(amp > med_a + 7.0 * sig_a)[0]
    ev_cnt, last_i = 0, -1000
    for idx in hits:
        if int(idx) - last_i > 240:
            ev_cnt += 1
        last_i = int(idx)

    def _with_fz(fz, sub):
        grid_hz, ratio_db = 0, 0.0
        pilots = []
        if fz is not None:
            pilots.append(measure_flipper_pilot_once(fz, sub))
            f_cw = sub[1]
            sub_cw = f"{FLIPPER_SCRATCH}/_mcw.sub"
            fz.write_text(sub_cw, make_raw_sub([4_000_000, -100], freq_hz=f_cw))
            try:
                fz.begin(f"subghz tx_from_file {sub_cw} 1 0")
                time.sleep(0.8)
                iq_m, _ = _cap(f_cw, 1_024_000, 14.4, 2.2, "mcw")
                fz.end(timeout=10.0)
            finally:
                fz.remove(sub_cw)
            env = np.abs(iq_m[: (len(iq_m) // 512) * 512]).reshape(-1, 512).mean(axis=1)
            env -= np.mean(env)
            sp = np.abs(np.fft.rfft(env * np.hanning(len(env)), n=16384)) ** 2
            fg = np.fft.rfftfreq(16384, 1.0 / 2000.0)
            s60 = max(float(np.max(sp[np.abs(fg - 60) <= 1.2]) / np.median(sp[(fg > 65) & (fg < 85)])), float(np.max(sp[np.abs(fg - 120) <= 1.2]) / np.median(sp[(fg > 125) & (fg < 145)])))
            s50 = max(float(np.max(sp[np.abs(fg - 50) <= 1.2]) / np.median(sp[(fg > 55) & (fg < 75)])), float(np.max(sp[np.abs(fg - 100) <= 1.2]) / np.median(sp[(fg > 105) & (fg < 115)])))
            grid_hz = 60 if s60 > 1.5 * s50 else (50 if s50 > 1.5 * s60 else 0)
            ratio_db = round(10.0 * math.log10((s60 + 1e-9) / (s50 + 1e-9)), 2)
        else:
            pilots.append({"t": time.time(), "ppm": float(args.ppm)})
        f_leo = int(round(args.freq_mhz * 1e6))
        bursts = []
        for si in range(args.segments):
            iq_s, ts_s = _cap(f_leo, 2_048_000, 49.6, args.seg_seconds, f"cs_{si}")
            pilots.append(measure_flipper_pilot_once(fz, sub) if fz is not None else {"t": time.time(), "ppm": float(args.ppm)})
            bursts.extend(extract_lband_bursts(iq_s, ts_s, f_leo, 2_048_000))
            del iq_s
        return grid_hz, ratio_db, pilots, bursts

    grid_hz, ratio_db, pilots, bursts = with_pilot_session(args.allow_tx, args.ppm, args.port, _with_fz)
    payload = {
        "grid_and_pilot": {"detected_grid_hz": grid_hz, "ratio_60_over_50_db": ratio_db, "pilot": pilots[0]},
        "ionosphere": {"utc": t_utc, "bands": hf_pts, "airband_1090_bursts_per_sec": round(ev_cnt / 2.0, 1)},
        "broadcast_ecology": {
            "cellular_downlink_power_db": cell_pwr,
            "region2_minus_region13_cell_db": round(r2_vs_r13, 2),
            "fm_odd_200khz_hits": sum(1 for x in odd_s if x >= 12.0),
            "fm_even_200khz_hits": sum(1 for x in even_s if x >= 12.0),
            "fm_odd_minus_even_db": round(float(np.mean(odd_s) - np.mean(even_s)), 2),
            "fm_japan_76_87m_p95_db": round(jp_p95, 2),
        },
        "leo_arc": {"pilots": pilots, "bursts": bursts},
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(out_p), "bursts": len(bursts), "grid_hz": grid_hz, "region2_minus_region13_cell_db": round(r2_vs_r13, 2)}, indent=2))


def cmd_blind_coldstart(args: argparse.Namespace) -> None:
    """Constellation-agnostic, zero-almanac, zero-bit whole-Earth Bayesian cold-start position estimator."""
    raw_survey = json.loads(pathlib.Path(args.survey_json).read_text(encoding="utf-8"))
    grid_block = raw_survey.get("grid_and_pilot") or raw_survey.get("grid") or {"detected_grid_hz": 0}
    iono_block = raw_survey.get("ionosphere") or raw_survey.get("ionosphere_24_30mhz") or raw_survey.get("muf_and_circadian") or {}
    eco_block = raw_survey.get("broadcast_ecology") or raw_survey.get("itu") or {}

    extracted = [_extract_dominant_track_from_file(p) for p in args.passes]
    p_s = _extract_dominant_track_from_file(args.survey_json)
    if len(p_s[0]) >= 8:
        extracted.append(p_s)
    valid_passes = [(t, f, fr) for t, f, fr in extracted if len(t) >= 8]
    valid_passes.sort(key=lambda x: float(x[0][0]))

    lats = np.linspace(-80.0, 80.0, 321)
    lons = np.linspace(-180.0, 179.5, 720)
    f_ref = valid_passes[0][2] if valid_passes else 1_626_416_666.67

    # 1) Constellation-agnostic Integer-Pearl Coplanar |latitude| log-likelihood (free inc, free h, free N_pearls)
    ll_lat_1d = np.zeros_like(lats)
    leo_meta: dict = {"used_passes": 0}
    if len(valid_passes) >= 2:
        t0 = float(valid_passes[0][0][0])
        rp = [(t - t0, f) for t, f, _ in valid_passes if float(t[0] - t0) <= 4200.0]
        if len(rp) < 2:
            rp = [(t - t0, f) for t, f, _ in valid_passes[:2]]

        # Unconstrained spherical single-pass altitude seed so no constellation altitude is hardcoded
        r_e_nom = 6_371_000.0
        t_best_arc, f_best_arc = max(rp, key=lambda x: float(x[0][-1] - x[0][0]))
        t_b0 = t_best_arc - t_best_arc[0]

        def _sph_seed(p: np.ndarray) -> np.ndarray:
            ro = r_e_nom + p[2] * 1000.0
            om = math.sqrt(GM_EARTH / (ro ** 3))
            dt = t_b0 - p[0]
            cpsi = math.cos(p[1]) * np.cos(om * dt)
            rho = np.sqrt(r_e_nom ** 2 + ro ** 2 - 2.0 * r_e_nom * ro * cpsi)
            rdot = (r_e_nom * ro * math.cos(p[1]) * om * np.sin(om * dt)) / rho
            ftx = f_ref + p[3]
            return (ftx - ftx * (rdot / C_MPS)) - f_best_arc

        s_init = solve_nls(
            _sph_seed,
            np.array([0.5 * float(t_b0[-1]), 0.05, 800.0, float(np.median(f_best_arc) - f_ref)]),
            [-200.0, 0.0001, 400.0, -50000.0],
            [350.0, 0.45, 1600.0, 50000.0],
            soft_scale=35.0,
        )
        h_seed = float(np.clip(s_init.x[2], 450.0, 1450.0))
        t_orb_seed = 2.0 * math.pi * math.sqrt(((WGS84_A + h_seed * 1000.0) ** 3) / GM_EARTH)

        def _varpro_res(p: np.ndarray, lv: float, du_list: list[float]) -> np.ndarray:
            h_v, raan_v, u0_v, inc_v = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            chunks = []
            for (tk, fk), duk in zip(rp, du_list):
                fp0 = eci_rotating_doppler(tk, u0_v + duk, raan_v, h_v, 0.0, f_ref, lv, 0.0, inc_deg=inc_v)[0]
                diff = fp0 - fk
                df0_opt = float(np.clip(-np.mean(diff), -50000.0, 50000.0))
                chunks.append(diff + df0_opt)
            return np.concatenate(chunks)

        def _eval_lat(lv: float, r_bases: list[float], pearl_list: list[int], two_seeds: bool) -> tuple[float, int, float, float, float]:
            lr = math.radians(lv)
            best_ss, best_n, best_h, best_inc, best_rb = 1e18, 11, h_seed, 86.0, 0.0
            for r_base in r_bases:
                u_seed = lr if r_base == 0.0 else (math.pi - lr)
                rs_seeds = [r_base - 0.05, r_base + 0.05] if two_seeds else [r_base + 0.03]
                for n_pearls in pearl_list:
                    du_list = [0.0]
                    for pk_idx in range(1, len(rp)):
                        dt_mid = float(rp[pk_idx][0][len(rp[pk_idx][0]) // 2] - rp[0][0][len(rp[0][0]) // 2])
                        mp = max(pk_idx, int(round((dt_mid / t_orb_seed) * n_pearls)))
                        if len(du_list) > 1:
                            prev_m = int(round(-du_list[-1] * n_pearls / (2.0 * math.pi)))
                            mp = max(prev_m + 1, mp)
                        du_list.append(-mp * (2.0 * math.pi / n_pearls))
                    for rs in rs_seeds:
                        sol = solve_nls(
                            lambda p: _varpro_res(p, lv, du_list),
                            np.array([h_seed, rs, u_seed, 85.0]),
                            [400.0, r_base - 0.65, -np.pi, 48.0],
                            [1600.0, r_base + 0.65, 2 * np.pi, 112.0],
                            max_nfev=75,
                        )
                        ss = float(np.sum(sol.fun ** 2))
                        if ss < best_ss:
                            best_ss, best_n, best_h, best_inc, best_rb = ss, n_pearls, float(sol.x[0]), float(sol.x[3]), r_base
            return best_ss, best_n, best_h, best_inc, best_rb

        coarse = [(float(lv), *_eval_lat(float(lv), [0.0, math.pi], [9, 10, 11, 12, 13, 14], False)) for lv in np.arange(2.0, 77.0, 5.0)]
        best_c = min(coarse, key=lambda x: x[1])
        pk_c, win_n, win_rb = best_c[0], best_c[2], best_c[5]
        near_pearls = sorted({max(8, win_n - 1), win_n, min(16, win_n + 1)})
        med = [(float(lv), *_eval_lat(float(lv), [win_rb], near_pearls, True)) for lv in np.arange(max(1.0, pk_c - 6.0), min(80.0, pk_c + 6.5), 1.0)]
        pk_m = min(med, key=lambda x: x[1])[0]
        fine = [(float(lv), *_eval_lat(float(lv), [win_rb], near_pearls, True)) for lv in np.arange(max(0.5, pk_m - 2.0), min(80.0, pk_m + 2.25), 0.5)]
        merged = sorted({round(r[0], 2): r for r in (coarse + med + fine)}.values(), key=lambda x: x[0])
        lat_p = np.array([r[0] for r in merged])
        ss_p = np.array([r[1] for r in merged])
        best_r = min(merged, key=lambda x: x[1])
        nt = sum(len(x[1]) for x in rp)
        dof = max(1, nt - (4 + len(rp)))
        ll_lat_1d = np.interp(np.abs(lats), lat_p, -0.5 * (ss_p - best_r[1]) / (best_r[1] / dof))
        leo_meta = {
            "used_passes": len(rp),
            "orbital_branch": "ascending" if win_rb == 0.0 else "descending",
            "best_abs_lat_deg": round(best_r[0], 2),
            "fitted_n_pearls": best_r[2],
            "fitted_h_km": round(best_r[3], 1),
            "fitted_inc_deg": round(best_r[4], 2),
            "rms_hz": round(math.sqrt(best_r[1] / nt), 2),
        }

    # 2) Universal spherical-shell F2 EUV grazing shadow + oblique MUF & circadian clock
    def _sun_el(ts: float) -> np.ndarray:
        n = (ts / 86400.0 + 2440587.5) - 2451545.0
        L = math.radians((280.460 + 0.9856474 * n) % 360.0)
        g = math.radians((357.528 + 0.9856003 * n) % 360.0)
        lam = L + math.radians(1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g))
        eps = math.radians(23.439 - 0.0000004 * n)
        alpha = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
        delta = math.asin(math.sin(eps) * math.sin(lam))
        gmst = math.radians((280.46061837 + 360.98564736629 * n) % 360.0)
        H = gmst + np.radians(lons)[None, :] - alpha
        phi = np.radians(lats)[:, None]
        return np.degrees(np.arcsin(np.clip(np.sin(phi) * math.sin(delta) + np.cos(phi) * math.cos(delta) * np.cos(H), -1.0, 1.0)))

    utc_obs = float(iono_block.get("utc", time.time()))
    el_sun = _sun_el(utc_obs)
    del_dt = (_sun_el(utc_obs + 300.0) - el_sun) * 12.0
    el_f2_shutoff = -math.degrees(math.acos((6371.0 + 160.0) / (6371.0 + 290.0)))
    psi_oblique_mid = math.degrees(math.acos((6371.0 * math.cos(math.radians(12.0))) / (6371.0 + 290.0))) - 12.0
    el_mid = el_sun + psi_oblique_mid

    hf_list = iono_block.get("bands") or iono_block.get("hf_profile") or []
    p27 = next((b["p95_excess_db"] for b in hf_list if abs(b.get("f_mhz", b.get("center_mhz", 0.0)) - 27.185) < 0.3), 0.0)
    p28 = next((b["p95_excess_db"] for b in hf_list if abs(b.get("f_mhz", b.get("center_mhz", 0.0)) - 28.4) < 0.3), 0.0)

    ll_iono = np.zeros_like(el_sun)
    if p27 >= 2.2:
        ll_iono += np.where(el_mid < el_f2_shutoff - 4.0, -0.08 * ((el_mid - (el_f2_shutoff - 4.0)) ** 2), 0.0)
    if p27 > p28 + 1.0 and p28 < 2.2:
        air_rate = float(iono_block.get("airband_1090_bursts_per_sec", 0.0))
        is_evening = air_rate >= 12.0
        el_mid_hi = 1.5
        el_mid_center = 0.5 * (el_mid_hi + el_f2_shutoff)
        ll_iono += (
            (np.where(del_dt < 0, 0.0, -5.0) if is_evening else 0.0)
            + np.where(el_mid > el_mid_hi, -0.5 * ((el_mid - el_mid_hi) / 3.5) ** 2, 0.0)
            + np.where(el_mid < el_f2_shutoff, -0.5 * ((el_mid - el_f2_shutoff) / 3.5) ** 2, 0.0)
            - 0.5 * ((el_mid - el_mid_center) / 4.8) ** 2
        )
    elif p27 < 2.0 and p28 < 2.0:
        ll_iono += np.where(el_mid > el_f2_shutoff + 2.0, -0.06 * ((el_mid - (el_f2_shutoff + 2.0)) ** 2), 0.0)
    else:
        ll_iono += np.where(el_mid < 0.0, -0.08 * (el_mid ** 2), 0.0)

    # 3) Global ITU Region 1/2/3 + 50/60 Hz Power-Grid + FM Raster physical-layer classifier
    lat2, lon2 = lats[:, None], lons[None, :]
    itu_region2 = (lon2 >= -168.0) & (lon2 <= -30.0) & (lat2 >= -56.0) & (lat2 <= 75.0)
    itu_region1 = (lon2 > -30.0) & (lon2 < 60.0) & (lat2 >= -36.0) & (lat2 <= 72.0)
    itu_region3 = ((lon2 >= 60.0) | (lon2 < -168.0)) & (lat2 >= -50.0) & (lat2 <= 55.0)

    amer_60 = (
        ((lat2 >= 7.0) & (lat2 <= 72.0) & (lon2 >= -168.0) & (lon2 <= -52.0))
        | ((lat2 >= -18.4) & (lat2 <= 12.5) & (lon2 >= -81.5) & (lon2 <= -68.0))
        | ((lat2 >= -5.0) & (lat2 <= 12.5) & (lon2 >= -68.0) & (lon2 <= -51.0))
        | ((lat2 >= -18.0) & (lat2 <= 5.5) & (lon2 >= -74.0) & (lon2 <= -34.5))
        | ((lat2 >= -33.8) & (lat2 < -18.0) & (lon2 >= -54.5) & (lon2 <= -34.5))
    )
    kr_box = (lat2 >= 33.0) & (lat2 <= 38.6) & (lon2 >= 124.5) & (lon2 <= 131.0)
    w_jp_60 = (lat2 >= 30.0) & (lat2 <= 37.2) & (lon2 >= 129.0) & (lon2 <= 138.5)
    tw_box = (lat2 >= 21.8) & (lat2 <= 25.5) & (lon2 >= 119.8) & (lon2 <= 122.2)
    ph_box = (lat2 >= 4.5) & (lat2 <= 21.2) & (lon2 >= 116.8) & (lon2 <= 126.7)
    sa_60 = (lat2 >= 16.0) & (lat2 <= 32.2) & (lon2 >= 34.5) & (lon2 <= 55.7)
    grid60_m = amer_60 | kr_box | w_jp_60 | tw_box | ph_box | sa_60

    ll_eco = np.zeros_like(el_sun)
    g_hz = int(grid_block.get("detected_grid_hz", 0))
    if g_hz == 60:
        ll_eco += np.where(grid60_m, 0.0, -6.0)
    elif g_hz == 50:
        ll_eco += np.where(~grid60_m, 0.0, -6.0)

    cell_map = eco_block.get("cellular_downlink_power_db") or {}
    b12 = cell_map.get("B12_13_FCC_742M", cell_map.get("B12_13_Americas_742M"))
    b28 = cell_map.get("B28_APT_773M", cell_map.get("B28_APAC_EU_773M"))
    b20 = cell_map.get("B20_CEPT_806M", cell_map.get("B20_EU_Africa_806M"))
    cell_diff = float(eco_block.get("region2_minus_region13_cell_db", eco_block.get("region2_minus_region1_cell_db", 0.0)))
    if cell_diff >= 3.0:
        ll_eco += np.where(itu_region2 | kr_box, 0.0, -7.0)
    elif cell_diff <= -3.0:
        latam_apt = itu_region2 & (lat2 <= 32.5)
        ll_eco += np.where(itu_region1 | itu_region3 | latam_apt, 0.0, -7.0)

    if b12 is not None and b28 is not None:
        b12_over_b28 = float(b12) - float(b28)
        fcc_b12_zone = (lat2 >= 17.5) & (lat2 <= 72.0) & (lon2 >= -168.0) & (lon2 <= -52.0)
        if b12_over_b28 >= 4.0:
            ll_eco += np.where(fcc_b12_zone, 0.0, -4.5)
        elif b12_over_b28 <= -4.0:
            ll_eco += np.where(~fcc_b12_zone, 0.0, -4.5)

    if b20 is not None and b28 is not None and (b12 is None or float(b12) - float(b28) < 2.0):
        b20_over_b28 = float(b20) - float(b28)
        if b20_over_b28 >= 3.5:
            ll_eco += np.where(itu_region1, 0.0, -5.0)
        elif b20_over_b28 <= -3.5:
            apt_zone = itu_region3 | (itu_region2 & (lat2 <= 32.5))
            ll_eco += np.where(apt_zone, 0.0, -5.0)

    fm_odd_hits = int(eco_block.get("fm_odd_200khz_hits", eco_block.get("fm_odd_hits_12db", 0)))
    fm_even_hits = int(eco_block.get("fm_even_200khz_hits", eco_block.get("fm_even_hits_12db", 0)))
    fm_diff = float(eco_block.get("fm_odd_minus_even_db", 0.0))
    if fm_diff > 1.0 and fm_odd_hits >= 4:
        ll_eco += np.where(itu_region2 | kr_box, 0.0, -5.0)
    elif fm_diff < 0.5 and fm_even_hits >= 3:
        ll_eco += np.where(~itu_region2, 0.0, -4.5)

    jp_box = (lat2 >= 30.0) & (lat2 <= 46.0) & (lon2 >= 129.0) & (lon2 <= 146.0)
    jp_p95 = float(eco_block.get("fm_japan_76_87m_p95_db", 5.0))
    if jp_p95 >= 10.0:
        ll_eco += np.where(jp_box, 0.0, -6.0)
    elif jp_p95 < 4.0:
        ll_eco += np.where(jp_box, -4.0, 0.0)

    ll_tot = ll_lat_1d[:, None] + ll_iono + ll_eco
    i_pk, j_pk = np.unravel_index(int(np.argmax(ll_tot)), ll_tot.shape)
    post_global = np.exp(ll_tot - np.max(ll_tot))
    post_global /= np.sum(post_global)
    la_pk, lo_pk = float(lats[i_pk]), float(lons[j_pk])
    dlon_w = ((lon2 - lo_pk + 180.0) % 360.0) - 180.0
    basin_mask = (np.abs(lat2 - la_pk) <= 25.0) & (np.abs(dlon_w) <= 45.0)
    post = np.where(basin_mask, post_global, 0.0)
    basin_mass = float(np.sum(post))
    post = post / max(basin_mass, 1e-18)
    la_mean = float(np.sum(post * lat2))
    lo_mean = ((lo_pk + float(np.sum(post * dlon_w)) + 180.0) % 360.0) - 180.0
    la_sd = float(np.sqrt(np.sum(post * ((lat2 - la_mean) ** 2))))
    lo_sd = float(np.sqrt(np.sum(post * (dlon_w ** 2))))

    hemi_modes = []
    for h_label, h_mask in [("N", lat2 >= 0.0), ("S", lat2 < 0.0)]:
        p_h = float(np.sum(np.where(h_mask, post_global, 0.0)))
        if p_h >= 0.01:
            ll_h = np.where(h_mask, ll_tot, -1e18)
            ih, jh = np.unravel_index(int(np.argmax(ll_h)), ll_h.shape)
            hemi_modes.append({
                "hemisphere": h_label,
                "map_lat_deg": round(float(lats[ih]), 2),
                "map_lon_deg": round(float(lons[jh]), 2),
                "probability": round(p_h, 4),
            })
    hemi_modes.sort(key=lambda m: m["probability"], reverse=True)

    print(json.dumps({
        "leo_coplanar": leo_meta,
        "map_lat_deg": round(la_pk, 2),
        "map_lon_deg": round(lo_pk, 2),
        "posterior_mean_lat_deg": round(la_mean, 2),
        "posterior_mean_lon_deg": round(lo_mean, 2),
        "uncertainty_1sigma_deg": [round(la_sd, 2), round(lo_sd, 2)],
        "dominant_basin_probability": round(basin_mass, 4),
        "hemisphere_modes": hemi_modes,
    }, indent=2))


def cmd_selftest(_args: argparse.Namespace) -> None:
    """Hardware-free global verification across 3 continents, both hemispheres, ascending/descending planes, and 2 constellations."""
    rng = np.random.default_rng(42)
    f_ref = 1_626_416_666.67

    # 1) Single-pass Keplerian gravimetry test
    lat_g = 34.08
    t_arc = np.linspace(-95.0, 105.0, 48)
    f_syn, _ = eci_rotating_doppler(t_arc, math.radians(lat_g), 0.04, 780.0, -1850.0, f_ref, lat_g, inc_deg=86.4)
    bursts = [{"t": float(1_704_330_600.0 + tv), "f_raw_hz": float(fv + rng.normal(0.0, 8.0)), "cw_snr_db": 24.0} for tv, fv in zip(t_arc, f_syn)]
    tr = fit_tracks_and_invert_orbit(bursts, lat_g)["tracks"][0]
    ok_grav = abs(tr["gm_ratio"] - 1.0) < 0.02 and abs(tr["spherical_free_altitude_km"] - 780.0) < 35.0

    # 2) Three-continent blind cold-start suite: North America, Europe (descending), Southern Hemisphere Oceania (1,050 km N=12 shell)
    cases = [
        {
            "site": "Socorro_NM_Region2_60Hz",
            "lat": 34.08, "lon": -107.62, "t_utc": 1_704_330_600.0,  # 2024-01-04T01:10Z winter dusk
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
            "grid_hz": 60, "cell": {"B12_13_FCC_742M": 10.8, "B28_APT_773M": 3.1, "B20_CEPT_806M": 1.2, "B5_CLR_881M": 6.4, "B8_EGSM_942M": 1.0},
            "r2_diff": 7.5, "fm_odd": 7, "fm_even": 1, "fm_diff": 2.4, "jp_p95": 1.5,
        },
        {
            "site": "Munich_DE_Region1_50Hz_Descending",
            "lat": 48.14, "lon": 11.58, "t_utc": 1_700_066_400.0,  # 2023-11-15T16:40Z autumn dusk
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": True,
            "grid_hz": 50, "cell": {"B12_13_FCC_742M": 1.1, "B28_APT_773M": 4.2, "B20_CEPT_806M": 10.6, "B5_CLR_881M": 1.3, "B8_EGSM_942M": 8.9},
            "r2_diff": -8.55, "fm_odd": 5, "fm_even": 5, "fm_diff": 0.1, "jp_p95": 1.6,
        },
        {
            "site": "Wellington_NZ_SouthHemisphere_Region3_1050km_12Pearls",
            "lat": -41.29, "lon": 174.78, "t_utc": 1_704_360_900.0,  # 2024-01-04T09:35Z austral summer dusk
            "n_pearls": 12, "h_km": 1050.0, "inc_deg": 87.9, "descending": False,
            "grid_hz": 50, "cell": {"B12_13_FCC_742M": 1.0, "B28_APT_773M": 11.2, "B20_CEPT_806M": 1.4, "B5_CLR_881M": 2.0, "B8_EGSM_942M": 8.4},
            "r2_diff": -8.3, "fm_odd": 4, "fm_even": 4, "fm_diff": 0.0, "jp_p95": 1.7,
        },
    ]

    bench_results = []
    all_ok = ok_grav
    for c in cases:
        r_orb = WGS84_A + c["h_km"] * 1000.0
        t_pearl = 2.0 * math.pi / math.sqrt(GM_EARTH / (r_orb ** 3)) / c["n_pearls"]
        u0_base = (math.pi - math.radians(c["lat"])) if c["descending"] else math.radians(c["lat"])
        raan_base = (math.pi - 0.04) if c["descending"] else 0.04
        with tempfile.TemporaryDirectory(prefix="bf_st_") as td:
            pass_files = []
            for idx_m, m_slot in enumerate([0, 2, 5]):
                du = -m_slot * (2.0 * math.pi / c["n_pearls"])
                t_rel = m_slot * t_pearl + np.linspace(-75.0, 80.0, 38)
                fp, _ = eci_rotating_doppler(t_rel, u0_base + du, raan_base, c["h_km"], -1500.0 + 350.0 * idx_m, f_ref, c["lat"], inc_deg=c["inc_deg"])
                pf = pathlib.Path(td) / f"p{idx_m}.json"
                pf.write_text(json.dumps({
                    "pilots": [{"t": c["t_utc"], "ppm": 0.0}, {"t": c["t_utc"] + 5000.0, "ppm": 0.0}],
                    "bursts": [{"t": float(c["t_utc"] + tv), "f_raw_hz": float(fv + rng.normal(0.0, 8.0))} for tv, fv in zip(t_rel, fp)],
                }), encoding="utf-8")
                pass_files.append(str(pf))
            sf = pathlib.Path(td) / "survey.json"
            sf.write_text(json.dumps({
                "grid_and_pilot": {"detected_grid_hz": c["grid_hz"]},
                "ionosphere": {
                    "utc": c["t_utc"],
                    "airband_1090_bursts_per_sec": 35.0,
                    "bands": [{"f_mhz": 27.185, "p95_excess_db": 4.2}, {"f_mhz": 28.4, "p95_excess_db": 1.1}],
                },
                "broadcast_ecology": {
                    "cellular_downlink_power_db": c["cell"],
                    "region2_minus_region13_cell_db": c["r2_diff"],
                    "fm_odd_200khz_hits": c["fm_odd"],
                    "fm_even_200khz_hits": c["fm_even"],
                    "fm_odd_minus_even_db": c["fm_diff"],
                    "fm_japan_76_87m_p95_db": c["jp_p95"],
                },
            }), encoding="utf-8")
            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                cmd_blind_coldstart(argparse.Namespace(survey_json=str(sf), passes=pass_files))
            bc = json.loads(buf_out.getvalue())

        dlon = abs(((bc["map_lon_deg"] - c["lon"] + 180.0) % 360.0) - 180.0)
        dlat = abs(bc["map_lat_deg"] - c["lat"])
        case_ok = (bc["leo_coplanar"]["fitted_n_pearls"] == c["n_pearls"]) and (dlat <= 2.5) and (dlon <= 8.5)
        all_ok = all_ok and case_ok
        bench_results.append({
            "site": c["site"],
            "true_lat_lon": [c["lat"], c["lon"]],
            "map_lat_lon": [bc["map_lat_deg"], bc["map_lon_deg"]],
            "recovered_pearls_h_inc": [bc["leo_coplanar"]["fitted_n_pearls"], bc["leo_coplanar"]["fitted_h_km"], bc["leo_coplanar"]["fitted_inc_deg"]],
            "ok": bool(case_ok),
        })

    out = {
        "selftest_ok": bool(all_ok),
        "gravimetry": {
            "recovered_altitude_km": tr["spherical_free_altitude_km"],
            "recovered_gm_ratio": tr["gm_ratio"],
            "residual_rms_hz": tr["residual_rms_hz"],
        },
        "global_coldstart_benchmarks": bench_results,
    }
    print(json.dumps(out, indent=2))
    if not all_ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# CLI Entrypoint (with optional generic BLINDFIX_SSH_HOST forwarding)
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Zero-almanac, zero-bit terrestrial geolocation, orbital Doppler gravimetry, and 21 cm radiometry.")
    ap.add_argument("--port", default=None, help="Optional Flipper serial port override")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("selftest", help="Run hardware-free 3-continent verification of Keplerian gravimetry and blind cold-start geolocation.")
    p_st.set_defaults(func=cmd_selftest)

    p_pi = sub.add_parser("pilot", help="Measure Flipper sub-GHz harmonic crystal calibration tone.")
    p_pi.add_argument("--allow-tx", action="store_true")
    p_pi.set_defaults(func=cmd_pilot)

    p_la = sub.add_parser("leo-arc", help="Capture Flipper-calibrated LEO L-band Doppler arc.")
    p_la.add_argument("--freq-mhz", type=float, default=1626.25, help="Center frequency in MHz (default: 1626.25)")
    p_la.add_argument("--segments", type=int, default=3)
    p_la.add_argument("--seg-seconds", type=float, default=45.0)
    p_la.add_argument("--gain", type=float, default=49.6)
    p_la.add_argument("--lat", type=float, default=None, help="Optional observer latitude for immediate orbit inversion")
    p_la.add_argument("--out", default="")
    p_la.add_argument("--allow-tx", action="store_true")
    p_la.add_argument("--ppm", type=float, default=None)
    p_la.set_defaults(func=cmd_leo_arc)

    p_fo = sub.add_parser("fit-orbit", help="Run spherical & rotating-Earth Keplerian orbital inversion on saved burst JSON.")
    p_fo.add_argument("json_file")
    p_fo.add_argument("--lat", type=float, required=True)
    p_fo.set_defaults(func=cmd_fit_orbit)

    p_cs = sub.add_parser("coldstart-survey", help="Record ITU cellular/FM ratios, 26-34 MHz MUF, 1090 MHz activity, 50/60 Hz hum, and LEO pass.")
    p_cs.add_argument("--out", required=True)
    p_cs.add_argument("--freq-mhz", type=float, default=1626.25, help="LEO pass center frequency in MHz (default: 1626.25)")
    p_cs.add_argument("--segments", type=int, default=2)
    p_cs.add_argument("--seg-seconds", type=float, default=45.0)
    p_cs.add_argument("--allow-tx", action="store_true")
    p_cs.add_argument("--ppm", type=float, default=None)
    p_cs.set_defaults(func=cmd_coldstart_survey)

    p_bc = sub.add_parser("blind-coldstart", help="Constellation-agnostic, zero-almanac, zero-bit whole-Earth cold-start locator.")
    p_bc.add_argument("--survey-json", required=True)
    p_bc.add_argument("--passes", nargs="*", default=[])
    p_bc.set_defaults(func=cmd_blind_coldstart)

    p_tl = sub.add_parser("tle-locate", help="Blind whole-Earth two-pass Doppler geolocation against an offline TLE catalog.")
    p_tl.add_argument("pass1")
    p_tl.add_argument("pass2")
    p_tl.add_argument("--tle", required=True)
    p_tl.set_defaults(func=cmd_tle_locate)

    p_ep = sub.add_parser("ephem", help="Print zenith J2000 RA/Dec, Galactic (l, b), LST, and LSR radial velocity.")
    p_ep.add_argument("--lat", type=float, required=True)
    p_ep.add_argument("--lon", type=float, required=True)
    p_ep.set_defaults(func=cmd_ephem)

    p_hf = sub.add_parser("hi-folded", help="In-band symmetric dual-LO folded 1,420.4058 MHz radiometry.")
    p_hf.add_argument("--lat", type=float, required=True)
    p_hf.add_argument("--lon", type=float, required=True)
    p_hf.add_argument("--cycles", type=int, default=10)
    p_hf.add_argument("--dwell", type=float, default=2.0)
    p_hf.add_argument("--throw-khz", type=float, default=560.0)
    p_hf.add_argument("--gain", type=float, default=49.6)
    p_hf.add_argument("--tsys", type=float, default=580.0)
    p_hf.add_argument("--allow-tx", action="store_true")
    p_hf.add_argument("--ppm", type=float, default=None)
    p_hf.set_defaults(func=cmd_hi_folded)

    p_hr = sub.add_parser("hi-ref", help="Record a zero-hop fixed-LO 1,420.4058 MHz reference PSD archive.")
    p_hr.add_argument("--lat", type=float, required=True)
    p_hr.add_argument("--lon", type=float, required=True)
    p_hr.add_argument("--out", required=True)
    p_hr.add_argument("--seconds", type=float, default=20.0)
    p_hr.add_argument("--gain", type=float, default=49.6)
    p_hr.add_argument("--allow-tx", action="store_true")
    p_hr.add_argument("--ppm", type=float, default=None)
    p_hr.set_defaults(func=cmd_hi_ref)

    p_hd = sub.add_parser("hi-diff", help="Difference two fixed-LO 21 cm archives (Galactic plane minus halo).")
    p_hd.add_argument("--on", required=True)
    p_hd.add_argument("--off", required=True)
    p_hd.add_argument("--tsys", type=float, default=580.0)
    p_hd.set_defaults(func=cmd_hi_diff)

    return ap


def main() -> None:
    ssh_host = os.environ.get("BLINDFIX_SSH_HOST", "").strip()
    if ssh_host:
        remote_py = os.environ.get("BLINDFIX_REMOTE_PYTHON", "python3")
        remote_sc = os.environ.get("BLINDFIX_REMOTE_SCRIPT", "blindfix.py")
        quoted = " ".join(subprocess.list2cmdline([a]) for a in sys.argv[1:])
        rc = subprocess.call(["ssh", "-o", "BatchMode=yes", ssh_host, f"{remote_py} {remote_sc} {quoted}"])
        raise SystemExit(rc)
    ap = build_parser()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
