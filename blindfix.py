#!/usr/bin/env python3
"""blindfix: almanac-free and map-free RF geolocation, global WebSDR interferometry, passive Earth-system sensing, orbital Doppler gravimetry, 21 cm neutral-hydrogen spectroscopy, and planetary cosmography."""
from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import contextlib
import datetime
import gzip
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import wave

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

# Physical, astronomical, and WGS84 constants
HI_REST_HZ = 1_420_405_751.77
C_MPS = 299_792_458.0
C_KMS = 299_792.458
GM_EARTH = 3.986004418e14
OMEGA_EARTH = 7.2921150e-5
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_J2 = 1.08262668e-3
WGS84_J3 = -2.53265648e-6
MEAN_EARTH_R_KM = 6_371.0
THERMOSPHERE_EUV_KM = 160.0
F2_PEAK_KM = 290.0
NEUTRAL_SCALE_H_KM = 55.0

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
# Hardware Drivers (RTL-SDR and Flipper Zero USB CDC)
# ---------------------------------------------------------------------------

def find_rtl_sdr() -> str:
    """Locate the rtl_sdr executable from RTL_SDR, PATH, or standard user install directories."""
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
    """Format microsecond pulse durations into a Flipper Zero OOK650 RAW .sub payload."""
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
    """Resolve the Flipper Zero USB CDC serial port from explicit argument, FLIPPER_PORT, or USB VID/PID."""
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
    """Standalone Flipper Zero USB CDC serial command-line session."""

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

    def write_text(self, remote_path: str, content: str) -> None:
        try:
            self.cmd(f"storage remove {remote_path}", timeout=4.0)
        except Exception:
            pass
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

    def mkdir(self, remote_dir: str) -> None:
        self.cmd(f"storage mkdir {remote_dir}", timeout=4.0)

    def remove(self, remote_path: str) -> None:
        try:
            self.cmd(f"storage remove {remote_path}", timeout=4.0)
        except Exception:
            pass


def load_iq_samples(iq_path: pathlib.Path, fmt: str = "") -> np.ndarray:
    """Decode raw complex IQ or stereo WAV captures across cu8, cs8, cs16, cf32, and wav formats."""
    fmt_c = fmt.strip().lower()
    if fmt_c == "wav" or iq_path.suffix.lower() == ".wav":
        with wave.open(str(iq_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            buf = wf.readframes(nf)
        if sw == 1:
            arr = np.frombuffer(buf, dtype=np.uint8).astype(np.float32) - 128.0
        elif sw == 2:
            arr = np.frombuffer(buf, dtype=np.int16).astype(np.float32)
        else:
            arr = np.frombuffer(buf, dtype=np.int32).astype(np.float32)
        if nch >= 2:
            arr = arr.reshape(-1, nch)
            iq = arr[:, 0] + 1j * arr[:, 1]
        else:
            iq = arr.astype(np.complex64)
    elif fmt_c == "cf32" or iq_path.suffix.lower() in (".cf32", ".fc32", ".cfile"):
        iq = np.fromfile(iq_path, dtype=np.complex64).copy()
    elif fmt_c == "cs16" or iq_path.suffix.lower() in (".cs16", ".sc16", ".s16"):
        raw16 = np.fromfile(iq_path, dtype=np.int16).astype(np.float32)
        iq = raw16[0::2] + 1j * raw16[1::2]
    elif fmt_c == "cs8" or iq_path.suffix.lower() in (".cs8", ".sc8", ".s8"):
        raw8 = np.fromfile(iq_path, dtype=np.int8).astype(np.float32)
        iq = raw8[0::2] + 1j * raw8[1::2]
    else:
        raw = np.fromfile(iq_path, dtype=np.uint8)
        iq = (raw[0::2].astype(np.float32) - 127.5) + 1j * (raw[1::2].astype(np.float32) - 127.5)
    return iq


def capture_iq(freq_hz: int, rate_hz: int, gain_db: float, seconds: float, tag: str = "cap") -> tuple[np.ndarray, float]:
    """Capture DC-centered complex IQ samples and start UTC timestamp via BLINDFIX_IQ_CMD or rtl_sdr."""
    trim_samp = 262_144 if rate_hz >= 1_000_000 else 32_768
    nsamp = int(round(rate_hz * seconds)) + trim_samp
    custom_cmd = os.environ.get("BLINDFIX_IQ_CMD", "").strip()
    custom_fmt = os.environ.get("BLINDFIX_IQ_FMT", "").strip()
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with tempfile.TemporaryDirectory(prefix="bf_iq_") as tmpdir:
        ext = ".wav" if custom_fmt.lower() == "wav" else ".iq"
        iq_path = pathlib.Path(tmpdir) / f"{tag}{ext}"
        if custom_cmd:
            cmd_str = custom_cmd.format(
                freq_hz=int(freq_hz),
                freq_mhz=f"{freq_hz / 1e6:.6f}",
                rate_hz=int(rate_hz),
                gain_db=f"{gain_db:.1f}",
                seconds=f"{seconds:.3f}",
                nsamp=nsamp,
                out_path=str(iq_path),
            )
            argv = shlex.split(cmd_str, posix=(os.name != "nt"))
            p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(80.0, seconds * 4.5 + 30.0), check=False, creationflags=no_win)
        else:
            rtl = find_rtl_sdr()
            p = subprocess.run(
                [rtl, "-d", "0", "-f", str(int(freq_hz)), "-s", str(int(rate_hz)), "-g", f"{gain_db:.1f}", "-n", str(nsamp), str(iq_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=seconds + 30.0,
                check=False,
                creationflags=no_win,
            )
        t1 = time.time()
        if not iq_path.is_file() or iq_path.stat().st_size < 4096:
            err = (p.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"IQ capture failed ({tag}, rc={p.returncode}): {err}")
        iq = load_iq_samples(iq_path, custom_fmt)
    t_start = t1 - len(iq) / float(rate_hz)
    if len(iq) > trim_samp + 16384:
        t_start += float(trim_samp) / float(rate_hz)
        iq = iq[trim_samp:]
    iq -= np.mean(iq)
    return iq, t_start


def measure_flipper_pilot_once(fz: FlipperCLI, sub_info: tuple[str, int, int]) -> dict:
    """Measure the Flipper Zero L-band harmonic pilot offset and signal-to-noise ratio."""
    sub_path, _, f_harm_hz = sub_info
    rtl = find_rtl_sdr()
    rate = 1_024_000
    nfft = 131_072
    with tempfile.TemporaryDirectory(prefix="bf_pilot_") as tmpdir:
        iq_path = pathlib.Path(tmpdir) / "pilot.iq"
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        p_rtl = subprocess.Popen(
            [rtl, "-d", "0", "-f", str(f_harm_hz), "-s", str(rate), "-g", "29.7", "-n", str(int(1.4 * rate)), str(iq_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=no_win,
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
    delta = refined_subbin_delta(spec, pk, log_domain=True)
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
    """Probe the attached Flipper Zero hardware for an unlocked sub-GHz transmission band."""
    for f_fund, harm_k in [(433_920_000, 3), (315_000_000, 4), (868_350_000, 2), (915_000_000, 1)]:
        fz.write_text(sub_path, make_raw_sub([40000, -1000] * 18, freq_hz=f_fund))
        probe = fz.cmd(f"subghz tx_from_file {sub_path} 1 0", timeout=5.0)
        if "restricted" not in probe.lower() and "error" not in probe.lower() and "blocked" not in probe.lower():
            return (sub_path, f_fund, f_fund * harm_k)
    raise RuntimeError("All candidate sub-GHz pilot frequencies were rejected by Flipper firmware; pass --ppm <val> instead")


def with_pilot_session(allow_tx: bool, fixed_ppm: float | None, port: str | None, fn):
    """Execute callback fn inside an optional Flipper Zero sub-GHz harmonic pilot session."""
    if allow_tx:
        sub_path = f"{FLIPPER_SCRATCH}/_bf_pilot.sub"
        with FlipperCLI(port=port) as fz:
            fz.mkdir(FLIPPER_SCRATCH)
            sub_info = _select_flipper_band(fz, sub_path)
            try:
                return fn(fz, sub_info)
            finally:
                fz.remove(sub_path)
    return fn(None, ("", 0, 0))


# ---------------------------------------------------------------------------
# Numerical, Astronomical, Ionospheric, and Orbital Core
# ---------------------------------------------------------------------------

def psd_welch(iq: np.ndarray, nfft: int = 1024) -> np.ndarray:
    """Compute Hanning-windowed Welch power spectral density with an interpolated DC notch."""
    nseg = len(iq) // nfft
    win = np.hanning(nfft).astype(np.float32)
    p = (np.abs(np.fft.fftshift(np.fft.fft(iq[: nseg * nfft].reshape(nseg, nfft) * win, axis=1), axes=1)) ** 2).mean(axis=0).astype(np.float64)
    mid = nfft // 2
    p[mid - 2 : mid + 3] = 0.5 * (p[mid - 4] + p[mid + 4])
    return p


def solve_nls(res_fn, x0_arr, lo_arr=-np.inf, hi_arr=np.inf, soft_scale: float = 0.0, max_nfev: int = 200):
    """Solve box-constrained nonlinear least squares via Trust-Region Reflective or damped Levenberg-Marquardt."""
    lo_a = np.asarray(lo_arr, dtype=np.float64)
    hi_a = np.asarray(hi_arr, dtype=np.float64)
    x0_safe = np.clip(
        np.asarray(x0_arr, dtype=np.float64),
        np.where(np.isfinite(lo_a), lo_a + 1e-7, -np.inf),
        np.where(np.isfinite(hi_a), hi_a - 1e-7, +np.inf),
    )
    try:
        from scipy.optimize import least_squares
        return least_squares(
            res_fn,
            x0=x0_safe,
            bounds=(lo_arr, hi_arr),
            loss=("soft_l1" if soft_scale > 0 else "linear"),
            f_scale=(soft_scale if soft_scale > 0 else 1.0),
            ftol=1e-6,
            xtol=1e-8,
            max_nfev=max_nfev,
        )
    except ImportError:
        x = x0_safe.copy()
        lam = 1e-3
        nfev = 1
        f0 = res_fn(x)
        w = 1.0 / np.sqrt(1.0 + (f0 / soft_scale) ** 2) if soft_scale > 0 else np.ones_like(f0)
        fw = f0 * w
        cost = float(np.sum(fw ** 2))
        jac = np.zeros((len(f0), len(x)), dtype=np.float64)
        need_jac = True
        while nfev < max_nfev:
            if need_jac:
                for j in range(len(x)):
                    eps_j = max(1e-7, min(10.0, abs(x[j])) * 1e-5)
                    xp = x.copy()
                    xp[j] += eps_j
                    jac[:, j] = (res_fn(xp) - f0) / eps_j
                nfev += len(x)
                jw = jac * w[:, None]
                jtj = jw.T @ jw
                jtf = jw.T @ fw
                diag_jtj = np.maximum(np.diag(jtj), 1e-6)
                need_jac = False
            a_mat = jtj + lam * np.diag(diag_jtj)
            step = -np.linalg.lstsq(a_mat, jtf, rcond=None)[0]
            xn = np.clip(x + step, lo_a, hi_a)
            if float(np.linalg.norm(xn - x)) <= 1e-8 * (1.0 + float(np.linalg.norm(x))):
                break
            fn_raw = res_fn(xn)
            nfev += 1
            wn = 1.0 / np.sqrt(1.0 + (fn_raw / soft_scale) ** 2) if soft_scale > 0 else np.ones_like(fn_raw)
            fwn = fn_raw * wn
            cost_n = float(np.sum(fwn ** 2))
            if cost_n < cost:
                rel_imp = (cost - cost_n) / max(1e-12, cost)
                x, f0, w, fw, cost = xn, fn_raw, wn, fwn, cost_n
                lam = max(lam * 0.3, 1e-7)
                need_jac = True
                if rel_imp < 1e-6:
                    break
            else:
                lam *= 5.0
                if lam > 1e7:
                    break
        if need_jac:
            for j in range(len(x)):
                eps_j = max(1e-7, min(10.0, abs(x[j])) * 1e-5)
                xp = x.copy()
                xp[j] += eps_j
                jac[:, j] = (res_fn(xp) - f0) / eps_j

        class _Res:
            pass

        r_obj = _Res()
        r_obj.x, r_obj.fun, r_obj.jac = x, f0, jac
        return r_obj


def local_earth_radius_m(lat_deg: float, alt_m: float = 0.0) -> float:
    """Return WGS84 geocentric radius plus altitude in meters at geodetic latitude lat_deg."""
    b = WGS84_A * (1.0 - WGS84_F)
    lat_r = math.radians(lat_deg)
    r_ell = math.sqrt(
        ((WGS84_A * WGS84_A * math.cos(lat_r)) ** 2 + (b * b * math.sin(lat_r)) ** 2)
        / ((WGS84_A * math.cos(lat_r)) ** 2 + (b * math.sin(lat_r)) ** 2)
    )
    return r_ell + alt_m


def parabolic_peak_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    """Return the sub-sample vertex offset in [-0.5, +0.5] of a three-point parabola."""
    denom = float(y_m1) - 2.0 * float(y_0) + float(y_p1)
    if abs(denom) <= 1e-12:
        return 0.0
    return float(np.clip(0.5 * (float(y_m1) - float(y_p1)) / denom, -0.5, 0.5))


def refined_subbin_delta(arr: np.ndarray, idx: int, log_domain: bool = False) -> float:
    """Compute a bounded three-point parabolic sub-bin peak offset in linear or log-power space."""
    if not (0 < idx < len(arr) - 1):
        return 0.0
    if log_domain:
        return parabolic_peak_offset(
            math.log(float(arr[idx - 1]) + 1e-18),
            math.log(float(arr[idx]) + 1e-18),
            math.log(float(arr[idx + 1]) + 1e-18),
        )
    if (float(arr[idx - 1]) - 2.0 * float(arr[idx]) + float(arr[idx + 1])) >= -1e-12:
        return 0.0
    return parabolic_peak_offset(float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1]))


def decimate_power_envelope(iq: np.ndarray, fs_hz: float, target_fs_hz: float) -> tuple[np.ndarray, float]:
    """Compute a Z-normalized decimated |IQ|^2 power envelope near target_fs_hz."""
    dec = max(1, int(round(float(fs_hz) / float(target_fs_hz))))
    fs_out = float(fs_hz) / float(dec)
    n_blk = len(iq) // dec
    env = (np.abs(iq[: n_blk * dec]) ** 2).reshape(n_blk, dec).mean(axis=1).astype(np.float64)
    env = (env - float(np.mean(env))) / (float(np.std(env)) + 1e-12)
    return env, fs_out


def kaiser_sinc_resample(
    iq: np.ndarray,
    fs_in: float,
    fs_out: float,
    t0_shift_s: float = 0.0,
    n_out: int | None = None,
) -> np.ndarray:
    """Resample complex IQ and shift sub-sample UTC phase center with a 16-tap Kaiser-windowed sinc filter."""
    if len(iq) < 18:
        return np.asarray(iq, dtype=np.complex64).copy()
    dur_avail = (len(iq) - 9.0) / float(fs_in) - float(t0_shift_s)
    if n_out is None:
        n_out = max(0, int(math.floor(dur_avail * float(fs_out))))
    if n_out <= 0:
        return np.zeros(0, dtype=np.complex64)
    idx_f = (float(t0_shift_s) + np.arange(n_out, dtype=np.float64) / float(fs_out)) * float(fs_in)
    i_base = np.floor(idx_f).astype(np.int64)
    frac = idx_f - i_base
    taps = np.arange(-7, 9, dtype=np.float64)
    u = frac[:, None] - taps[None, :]
    w = np.sinc(u) * (np.i0(6.0 * np.sqrt(np.maximum(0.0, 1.0 - (u / 8.0) ** 2))) / float(np.i0(6.0)))
    w /= np.sum(w, axis=1, keepdims=True)
    gather = np.clip(i_base[:, None] + taps.astype(np.int64)[None, :], 0, len(iq) - 1)
    return np.sum(w * np.asarray(iq)[gather], axis=1)


def unit_sphere_vec(lat_deg, lon_deg) -> np.ndarray:
    """Convert spherical (lat_deg, lon_deg) scalars or arrays into unit Cartesian 3-vectors."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    ca = np.cos(la)
    return np.stack([ca * np.cos(lo), ca * np.sin(lo), np.sin(la)], axis=-1)


def great_circle_azimuth_deg(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Compute forward spherical azimuth in [0, 360) degrees from (lat1_deg, lon1_deg) to (lat2_deg, lon2_deg)."""
    p1, l1 = np.radians(lat1_deg), np.radians(lon1_deg)
    p2, l2 = np.radians(lat2_deg), np.radians(lon2_deg)
    dl = l2 - l1
    az = (np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) + 360.0) % 360.0
    return float(az) if np.ndim(az) == 0 else az


def skywave_slant_path_km(d_gc_km, h_ion_km, n_hops: int = 1):
    """Compute spherical multi-hop ionospheric group slant path in kilometers for virtual height h_ion_km."""
    d_arr = np.asarray(d_gc_km, dtype=np.float64)
    re = MEAN_EARTH_R_KM
    hops = max(1, int(n_hops))
    h_v = np.maximum(0.0, np.asarray(h_ion_km, dtype=np.float64))
    s_half = np.sin(d_arr / (4.0 * hops * re))
    out = 2.0 * hops * np.sqrt(h_v * h_v + 4.0 * re * (re + h_v) * (s_half * s_half))
    return float(out) if (np.ndim(d_gc_km) == 0 and np.ndim(h_ion_km) == 0) else out


def _midpoint_twilight_state(la_e: float, lo_e: float, st_lats: np.ndarray, st_lons: np.ndarray, t_utc: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1-hop midpoint solar zenith angles in degrees and smooth day-to-night transition weights."""
    u_e = unit_sphere_vec(float(la_e), float(lo_e))
    u_st = unit_sphere_vec(st_lats, st_lons)
    u_mid = u_st + u_e[None, :]
    nrm = np.linalg.norm(u_mid, axis=1, keepdims=True)
    u_mid = np.where(nrm > 1e-9, u_mid / np.maximum(nrm, 1e-9), u_st)
    gm_r, ra_s, sd_s, *_ = j2000_solar_gmst(float(t_utc))
    gm_f, ra_f, sd_f = float(gm_r), float(ra_s), float(sd_s)
    cd_f = math.sqrt(max(0.0, 1.0 - sd_f * sd_f))
    lon_sun = ra_f - gm_f
    u_sun = np.array([cd_f * math.cos(lon_sun), cd_f * math.sin(lon_sun), sd_f], dtype=np.float64)
    cos_chi = np.clip(u_mid @ u_sun, -1.0, 1.0)
    chi_deg = np.degrees(np.arccos(cos_chi))
    w_night = 1.0 / (1.0 + np.exp(-np.clip((chi_deg - 96.5) / 4.5, -30.0, 30.0)))
    return chi_deg, w_night


def geodesic_distance_km(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Compute spherical Haversine great-circle distance in kilometers for scalars or NumPy arrays."""
    p1, l1 = np.radians(lat1_deg), np.radians(lon1_deg)
    p2, l2 = np.radians(lat2_deg), np.radians(lon2_deg)
    hv = np.sin(0.5 * (p2 - p1)) ** 2 + np.cos(p1) * np.cos(p2) * (np.sin(0.5 * (l2 - l1)) ** 2)
    d_km = 2.0 * MEAN_EARTH_R_KM * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, hv))))
    if np.ndim(d_km) == 0:
        return float(d_km)
    return d_km


def great_circle_destination(lat0_deg: float, lon0_deg: float, dist_km, az_deg):
    """Compute forward great-circle destination (lat_deg, lon_deg) from origin, distance, and azimuth."""
    phi0_r, lam0_r = math.radians(lat0_deg), math.radians(lon0_deg)
    alpha = np.asarray(dist_km, dtype=np.float64) / MEAN_EARTH_R_KM
    az_r = np.radians(az_deg)
    sin_p = math.sin(phi0_r) * np.cos(alpha) + math.cos(phi0_r) * np.sin(alpha) * np.cos(az_r)
    lat_d = np.degrees(np.arcsin(np.clip(sin_p, -1.0, 1.0)))
    dlon_r = np.arctan2(np.sin(az_r) * np.sin(alpha) * math.cos(phi0_r), np.cos(alpha) - math.sin(phi0_r) * sin_p)
    lon_d = ((np.degrees(lam0_r + dlon_r) + 180.0) % 360.0) - 180.0
    if np.ndim(lat_d) == 0 and np.ndim(lon_d) == 0:
        return float(lat_d), float(lon_d)
    return lat_d, lon_d


def j2000_solar_gmst(unix_ts):
    """Evaluate J2000 solar ephemeris and Greenwich Mean Sidereal Time in radians for Unix timestamps."""
    n_d = (np.asarray(unix_ts, dtype=np.float64) / 86400.0 + 2440587.5) - 2451545.0
    mean_l = np.radians((280.460 + 0.9856474 * n_d) % 360.0)
    mean_g = np.radians((357.528 + 0.9856003 * n_d) % 360.0)
    lam_sun = mean_l + np.radians(1.915 * np.sin(mean_g) + 0.020 * np.sin(2.0 * mean_g))
    eps = np.radians(23.439 - 0.0000004 * n_d)
    ra_sun = np.arctan2(np.cos(eps) * np.sin(lam_sun), np.cos(lam_sun))
    sin_dec_sun = np.sin(eps) * np.sin(lam_sun)
    sin_dec_apex = -np.sin(eps) * np.cos(lam_sun)
    gmst_rad = np.radians((280.46061837 + 360.98564736629 * n_d) % 360.0)
    return gmst_rad, ra_sun, sin_dec_sun, sin_dec_apex, eps, mean_g, lam_sun


def local_solar_hour_angle(unix_ts, lon_deg):
    """Compute apparent local solar phase tau in radians (0 at midnight, pi at solar noon)."""
    gmst_r, ra_s, *_ = j2000_solar_gmst(unix_ts)
    return gmst_r + np.radians(lon_deg) - ra_s + math.pi


def earth_heliocentric_velocity_mps(unix_ts) -> np.ndarray:
    """Compute vectorized J2000 equatorial Earth heliocentric orbital velocity in meters per second."""
    _, _, _, _, eps, g_rad, lam_sun = j2000_solar_gmst(unix_ts)
    v_mag = 29_780.0 * (1.0 + 0.0167 * np.cos(g_rad))
    lam_v = lam_sun - 0.5 * math.pi
    return np.stack([v_mag * np.cos(lam_v), v_mag * np.cos(eps) * np.sin(lam_v), v_mag * np.sin(eps) * np.sin(lam_v)], axis=-1)


def wgs84_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """Convert WGS84 geodetic (lat_deg, lon_deg, alt_m) coordinates into ECEF meters."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n_c = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    return np.array([
        (n_c + alt_m) * math.cos(lat) * math.cos(lon),
        (n_c + alt_m) * math.cos(lat) * math.sin(lon),
        (n_c * (1.0 - WGS84_E2) + alt_m) * math.sin(lat),
    ])


def spherical_segment_distance_km(u_pts: np.ndarray, u_tx: np.ndarray, u_rx: np.ndarray) -> np.ndarray:
    """Compute spherical distance in kilometers from unit 3-vectors u_pts to minor great-circle arc u_tx -> u_rx."""
    n_gc = np.cross(u_tx, u_rx)
    n_norm = float(np.linalg.norm(n_gc))
    if n_norm < 1e-9:
        dots = np.clip(u_tx @ u_pts, -1.0, 1.0)
        return MEAN_EARTH_R_KM * np.arccos(dots)
    n_hat = n_gc / n_norm
    one_d = u_pts.ndim == 1
    up = u_pts[:, None] if one_d else u_pts
    ndot = n_hat @ up  # (N,)
    u_proj = up - n_hat[:, None] * ndot[None, :]
    p_norm = np.maximum(1e-9, np.linalg.norm(u_proj, axis=0))
    u_proj /= p_norm[None, :]
    c_arc = float(np.clip(np.dot(u_tx, u_rx), -1.0, 1.0))
    on_seg = ((u_tx @ u_proj) >= c_arc - 1e-7) & ((u_rx @ u_proj) >= c_arc - 1e-7)
    d_gc = MEAN_EARTH_R_KM * np.arcsin(np.minimum(1.0, np.abs(ndot)))
    d_end = MEAN_EARTH_R_KM * np.minimum(np.arccos(np.clip(u_tx @ up, -1.0, 1.0)), np.arccos(np.clip(u_rx @ up, -1.0, 1.0)))
    out = np.where(on_seg, d_gc, d_end)
    return float(out[0]) if one_d else out


def _chapman_production(sin_el: np.ndarray, psi_oblique: float, r_p: float, tau_90: float) -> np.ndarray:
    """Evaluate spherical grazing-incidence Chapman EUV photoionization production profile."""
    el_mid = np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0))) + psi_oblique
    chi = np.radians(np.clip(90.0 - el_mid, 0.0, 135.0))
    cos_chi = np.cos(chi)
    ch_pos = 1.0 / np.sqrt(np.maximum(cos_chi * cos_chi, 0.0) + 1.0 / (r_p + 1.0))
    h_min = (MEAN_EARTH_R_KM + F2_PEAK_KM) * np.sin(chi) - MEAN_EARTH_R_KM
    tau_opt = np.where(
        el_mid >= 0.0,
        tau_90 * ch_pos,
        np.where(h_min < 110.0, 60.0, tau_90 * ch_pos * np.exp(np.clip((F2_PEAK_KM - h_min) / NEUTRAL_SCALE_H_KM, 0.0, 40.0))),
    )
    return np.exp(-np.clip(tau_opt, 0.0, 60.0)) * np.power(np.maximum(cos_chi + 0.18, 0.03), 0.45)


def chapman_muf_points(unix_ts: float, lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Integrate the 24-hour spherical Chapman MUF recurrence at K discrete (lat, lon) coordinates."""
    psi_oblique = math.degrees(math.acos((MEAN_EARTH_R_KM * math.cos(math.radians(12.0))) / (MEAN_EARTH_R_KM + F2_PEAK_KM))) - 12.0
    r_p = (MEAN_EARTH_R_KM + F2_PEAK_KM) / NEUTRAL_SCALE_H_KM
    tau_90 = math.exp(-(F2_PEAK_KM - THERMOSPHERE_EUV_KM) / NEUTRAL_SCALE_H_KM)
    dt = 1_800.0
    alpha_step = 1.0 - math.exp(-dt / 6_000.0)
    gmst_r, ra_s, s_dec, *_ = j2000_solar_gmst(unix_ts)
    dec_sun = math.asin(float(np.clip(s_dec, -1.0, 1.0)))
    phi = np.radians(np.asarray(lats_deg, dtype=np.float64))
    lon_r = np.radians(np.asarray(lons_deg, dtype=np.float64))
    s_phi_s_dec = np.sin(phi) * math.sin(dec_sun)
    c_phi_c_dec = np.cos(phi) * math.cos(dec_sun)
    om_sid = 2.0 * math.pi / 86164.0905
    base_h = (float(gmst_r) - float(ra_s)) + lon_r
    ne = np.zeros_like(phi)
    for step in range(-56, 1):
        q_prod = _chapman_production(s_phi_s_dec + c_phi_c_dec * np.cos(base_h + om_sid * (step * dt)), psi_oblique, r_p, tau_90)
        ne += alpha_step * (q_prod - ne)
    return 9.5 + 29.0 * np.sqrt(np.maximum(ne, 1e-6))


def chapman_muf_grid(unix_ts: float, lats_deg: np.ndarray, lons_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the 24-hour spherical Chapman photoionization-recombination ODE across a (lat, lon) grid."""
    psi_oblique = math.degrees(math.acos((MEAN_EARTH_R_KM * math.cos(math.radians(12.0))) / (MEAN_EARTH_R_KM + F2_PEAK_KM))) - 12.0
    r_p = (MEAN_EARTH_R_KM + F2_PEAK_KM) / NEUTRAL_SCALE_H_KM
    tau_90 = math.exp(-(F2_PEAK_KM - THERMOSPHERE_EUV_KM) / NEUTRAL_SCALE_H_KM)
    tau_loss = 6_000.0
    dt = 1_800.0
    alpha_step = 1.0 - math.exp(-dt / tau_loss)

    gmst_r, ra_s, s_dec, *_ = j2000_solar_gmst(unix_ts)
    ra_sun = float(ra_s)
    dec_sun = math.asin(float(np.clip(s_dec, -1.0, 1.0)))
    gmst_now = float(gmst_r)

    phi = np.radians(lats_deg)[:, None]
    s_phi_s_dec = np.sin(phi) * math.sin(dec_sun)
    c_phi_c_dec = np.cos(phi) * math.cos(dec_sun)
    lon_rad = np.radians(lons_deg)[None, :]
    om_sid = 2.0 * math.pi / 86164.0905
    n_lon = len(lons_deg)

    is_ring = False
    if n_lon >= 180:
        d_mod = ((np.diff(lons_deg) + 180.0) % 360.0) - 180.0
        is_ring = bool(np.allclose(d_mod, 360.0 / float(n_lon), atol=1e-4))

    if is_ring:
        q0 = _chapman_production(s_phi_s_dec + c_phi_c_dec * np.cos((gmst_now - ra_sun) + lon_rad), psi_oblique, r_p, tau_90)
        dphi = om_sid * dt
        ks = np.arange(n_lon // 2 + 1, dtype=np.float64)
        z = (1.0 - alpha_step) * np.exp(-1j * ks * dphi)
        h_now = alpha_step * (1.0 - (z ** 57)) / (1.0 - z)
        h_prev = np.exp(-1j * ks * dphi) * alpha_step * (1.0 - (z ** 56)) / (1.0 - z)
        q_fft = np.fft.rfft(q0, axis=1)
        ne = np.fft.irfft(q_fft * h_now[None, :], n=n_lon, axis=1)
        ne_prev = np.fft.irfft(q_fft * h_prev[None, :], n=n_lon, axis=1)
    else:
        ne = np.zeros((len(lats_deg), n_lon), dtype=np.float64)
        ne_prev = ne.copy()
        for step in range(-56, 1):
            if step == 0:
                ne_prev = ne.copy()
            h_ang = (gmst_now + om_sid * (step * dt)) + lon_rad - ra_sun
            q_prod = _chapman_production(s_phi_s_dec + c_phi_c_dec * np.cos(h_ang), psi_oblique, r_p, tau_90)
            ne += alpha_step * (q_prod - ne)

    muf_now = 9.5 + 29.0 * np.sqrt(np.maximum(ne, 1e-6))
    muf_prev = 9.5 + 29.0 * np.sqrt(np.maximum(ne_prev, 1e-6))
    d_muf_dt_hr = (muf_now - muf_prev) / (dt / 3600.0)
    if n_lon > 1:
        dlon_step = max(1e-4, abs(float(((lons_deg[1] - lons_deg[0] + 180.0) % 360.0) - 180.0)))
        d_muf_dlon = np.abs(np.roll(muf_now, -1, axis=1) - np.roll(muf_now, 1, axis=1)) / (2.0 * dlon_step)
    else:
        d_muf_dlon = np.ones_like(muf_now) * 0.25
    return muf_now, d_muf_dt_hr, d_muf_dlon


def astro_zenith_and_lsr(utc_dt: datetime.datetime, lat_deg: float, lon_deg: float) -> dict:
    """Compute zenith J2000 equatorial and Galactic coordinates, local sidereal time, and projected LSR velocity."""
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
    """Interpolate oscillator ppm drift across pilot measurements with an exponential thermal-relaxation curve."""
    good = [p for p in pilots if float(p.get("snr_db", 40.0)) >= 20.0] or pilots
    med_p = float(np.median([float(p["ppm"]) for p in good]))
    good = [p for p in good if abs(float(p["ppm"]) - med_p) <= 1.5] or good
    pt = np.array([float(p["t"]) for p in good], dtype=np.float64)
    pp = np.array([float(p["ppm"]) for p in good], dtype=np.float64)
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
    """Extract L-band TDMA burst timestamps and sub-Hz CW-preamble or fourth-power carrier frequencies."""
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
        dlt = refined_subbin_delta(sp_all[best_row], full_idx, log_domain=True)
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


def extract_vhf_uhf_leo_bursts(iq: np.ndarray, t_start: float, f_lo_hz: int, rate_hz: int) -> list[dict]:
    """Extract sub-Hz VHF/UHF LEO Doppler tracks via narrowband FFT peaks and sub-band Costas carrier recovery."""
    z = np.asarray(iq, dtype=np.complex64)
    z = z - np.mean(z)
    fs = float(rate_hz)
    f_c = float(f_lo_hz)
    f_scale = max(0.05, f_c / 1_626_250_000.0)
    max_rate = 540.0 * f_scale
    min_neg_rate = -max(2.2, 26.0 * f_scale)
    raw_dets: list[tuple[float, float, float]] = []

    # Narrowband 0.5 s Hanning FFT peak detector (62.5 Hz bins) with conjugate-mirror spur veto
    ch = int(round(0.5 * fs))
    nfft = 32768
    if len(z) >= 4 * ch and ch >= nfft:
        n_fr = len(z) // ch
        win = np.hanning(nfft).astype(np.float32)
        f_grid = f_c + np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))
        df_b = fs / float(nfft)
        bw_lim = 580_000.0 if f_c < 250_000_000.0 else 720_000.0
        b_mask = np.where(np.abs(f_grid - f_c) <= bw_lim)[0]
        c0, c1 = int(b_mask[0]), int(b_mask[-1]) + 1
        lin_thr = 10.0 ** (13.5 / 10.0)
        for fi in range(n_fr):
            t_f = float(t_start) + (fi + 0.5) * (ch / fs)
            seg = z[fi * ch : (fi + 1) * ch]
            ns = len(seg) // nfft
            p = (np.abs(np.fft.fftshift(np.fft.fft(seg[: ns * nfft].reshape(ns, nfft) * win, axis=1), axes=1)) ** 2).mean(axis=0).astype(np.float64)
            mid = nfft // 2
            p[mid - 5 : mid + 6] = np.median(p[mid - 36 : mid + 37])
            p_sub = p[c0:c1]
            n_blk = len(p_sub) // 64
            if n_blk < 4:
                continue
            p_trim = p_sub[: n_blk * 64]
            fl_sub = np.repeat(np.median(p_trim.reshape(n_blk, 64), axis=1) + 1e-30, 64)
            rat = p_trim / fl_sub
            cand = np.where((rat >= lin_thr) & (rat <= 10.0 ** (52.0 / 10.0)))[0]
            if len(cand) == 0:
                continue
            taken_b: list[int] = []
            for idx_l in cand[np.argsort(rat[cand])[::-1]][:18]:
                il = int(idx_l)
                b_abs = c0 + il
                if any(abs(b_abs - u) < 6 for u in taken_b) or b_abs <= 4 or b_abs >= nfft - 5:
                    continue
                if float(np.max(rat[max(0, il - 24) : min(len(rat), il + 25)])) > 10.0 ** (52.0 / 10.0):
                    continue
                if not (p[b_abs] >= p[b_abs - 1] and p[b_abs] >= p[b_abs + 1]):
                    continue
                # Veto symmetric fractional-N synthesizer spurs appearing simultaneously at +f_bb and -f_bb
                b_mir = nfft - b_abs
                if 24 <= b_mir < nfft - 24 and abs(b_mir - b_abs) >= 16:
                    mir_pk = float(np.max(p[b_mir - 16 : b_mir + 17]))
                    mir_fl = float(np.median(p[max(0, b_mir - 64) : min(nfft, b_mir + 65)])) + 1e-30
                    if mir_pk / mir_fl >= 6.0:
                        continue
                dlt = refined_subbin_delta(p, b_abs, log_domain=True)
                raw_dets.append((t_f, float(f_grid[b_abs]) + dlt * df_b, 10.0 * math.log10(float(rat[il]) + 1e-18)))
                taken_b.append(b_abs)

    # Alias-free FFT sub-band Costas z^2/z^4 suppressed-carrier recovery for BPSK and pi/4-DQPSK downlinks
    n_1s_full = int(round(fs))
    nfr_full = len(z) // n_1s_full
    if nfr_full >= 4:
        nfft_c = 1024
        ns_c = len(z) // nfft_c
        win_c = np.hanning(nfft_c).astype(np.float32)
        psd_c = (np.abs(np.fft.fftshift(np.fft.fft(z[: ns_c * nfft_c].reshape(ns_c, nfft_c) * win_c, axis=1), axes=1)) ** 2).mean(axis=0).astype(np.float64)
        psd_c[nfft_c // 2 - 2 : nfft_c // 2 + 3] = np.median(psd_c)
        fg_c = f_c + np.fft.fftshift(np.fft.fftfreq(nfft_c, 1.0 / fs))
        fl_c = np.repeat(np.median(psd_c.reshape(32, 32), axis=1) + 1e-30, 32)
        snr_c = 10.0 * np.log10(psd_c / fl_c + 1e-18)
        bw_c = 420_000.0 if f_c < 250_000_000.0 else 650_000.0
        act_c = np.where((np.abs(fg_c - f_c) <= bw_c) & (snr_c >= 6.5) & (snr_c <= 48.0))[0]
        sel_chs: list[float] = []
        used_ch: list[int] = []
        for ic in act_c[np.argsort(snr_c[act_c])[::-1]]:
            ic_i = int(ic)
            if float(np.max(snr_c[max(0, ic_i - 4) : min(nfft_c, ic_i + 5)])) > 48.0:
                continue
            ic_mir = nfft_c - ic_i
            if 4 <= ic_mir < nfft_c - 4 and abs(ic_mir - ic_i) >= 4 and float(np.max(snr_c[ic_mir - 3 : ic_mir + 4])) >= 9.0:
                continue
            if any(abs(ic_i - u) <= 3 for u in used_ch):
                continue
            used_ch.append(ic_i)
            sel_chs.append(float(fg_c[ic_i]))
            if len(sel_chs) >= 10:
                break
        if sel_chs:
            nb_sub = 16384  # 16,384 Hz sub-band slice per 1.0 s FFT (1.0 Hz bin spacing)
            fs_d = float(nb_sub)
            n_sub = nb_sub // 4
            win_sub = np.hanning(n_sub).astype(np.float64)
            nf_z = 8192
            fg_z = np.fft.fftshift(np.fft.fftfreq(nf_z, 1.0 / fs_d))
            df_z = fs_d / float(nf_z)
            lin_thr_z = 10.0 ** (14.5 / 10.0)
            win_1s = np.hanning(n_1s_full).astype(np.float32)
            taper_sub = np.hanning(nb_sub).astype(np.float32)
            mid_full = n_1s_full // 2
            for kf in range(nfr_full):
                x_1s = np.fft.fftshift(np.fft.fft(z[kf * n_1s_full : (kf + 1) * n_1s_full] * win_1s))
                for fc_sub in sel_chs:
                    b_c = mid_full + int(round((fc_sub - f_c) * (n_1s_full / fs)))
                    if b_c - nb_sub // 2 < 8 or b_c + nb_sub // 2 >= n_1s_full - 8:
                        continue
                    x_sl = x_1s[b_c - nb_sub // 2 : b_c + nb_sub // 2] * taper_sub
                    bbd = np.fft.ifft(np.fft.ifftshift(x_sl))
                    bbd_u = (bbd / np.maximum(np.abs(bbd), 1e-12) * np.sqrt(np.abs(bbd))).astype(np.complex128)
                    for pwr in (2, 4):
                        zp = bbd_u ** pwr
                        zp -= np.mean(zp)
                        blk = zp[: 4 * n_sub].reshape(4, n_sub) * win_sub[None, :]
                        sp_z = (np.abs(np.fft.fftshift(np.fft.fft(blk, n=nf_z, axis=1), axes=1)) ** 2).mean(axis=0)
                        mid_z = nf_z // 2
                        sp_z[mid_z - 4 : mid_z + 5] = np.median(sp_z[mid_z - 40 : mid_z + 41])
                        med_z = float(np.median(sp_z)) + 1e-30
                        pk_z = int(np.argmax(sp_z))
                        rat_z = float(sp_z[pk_z]) / med_z
                        if rat_z >= lin_thr_z and 3 <= pk_z < nf_z - 3:
                            dlt_z = refined_subbin_delta(sp_z, pk_z, log_domain=True)
                            f_hit = f_c + float(b_c - mid_full) * (fs / n_1s_full) + (float(fg_z[pk_z]) + dlt_z * df_z) / float(pwr)
                            raw_dets.append((float(t_start) + (kf + 0.5) * 1.0, f_hit, 10.0 * math.log10(rat_z)))

    if len(raw_dets) < 5:
        return []

    raw_dets.sort(key=lambda x: x[0])
    n_d = len(raw_dets)
    parent = list(range(n_d))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tol_f = max(4.5, 35.0 * f_scale)
    for i in range(n_d):
        ti, fi, _ = raw_dets[i]
        for j in range(i + 1, n_d):
            tj, fj, _ = raw_dets[j]
            dt = tj - ti
            if dt > 12.0:
                break
            if dt < 0.15:
                continue
            rate_ij = (fj - fi) / dt
            if -max_rate <= rate_ij <= +max(3.0, 20.0 * f_scale) and abs(fj - fi) <= max_rate * dt + tol_f:
                parent[_find(i)] = _find(j)

    comps: dict[int, list[int]] = {}
    for i in range(n_d):
        comps.setdefault(_find(i), []).append(i)

    moving_bursts: list[dict] = []
    for idxs in comps.values():
        if len(idxs) < 5:
            continue
        ts_c = np.array([raw_dets[k][0] for k in idxs], dtype=np.float64)
        fs_c = np.array([raw_dets[k][1] for k in idxs], dtype=np.float64)
        sn_c = np.array([raw_dets[k][2] for k in idxs], dtype=np.float64)
        if float(ts_c[-1] - ts_c[0]) < 2.2:
            continue
        best_inl = np.zeros(len(idxs), dtype=bool)
        t_rel = ts_c - ts_c[0]
        step_pair = max(1, len(idxs) // 25)
        for a_i in range(0, len(idxs), step_pair):
            for b_i in range(len(idxs) - 1, a_i, -step_pair):
                dt_ab = float(t_rel[b_i] - t_rel[a_i])
                if dt_ab < 2.0:
                    break
                slp_ab = float(fs_c[b_i] - fs_c[a_i]) / dt_ab
                if not (-max_rate <= slp_ab <= min_neg_rate):
                    continue
                pred = fs_c[a_i] + slp_ab * (t_rel - t_rel[a_i])
                inl = np.abs(fs_c - pred) <= max(6.0, 45.0 * f_scale + 0.04 * (dt_ab ** 2) * f_scale)
                if int(np.sum(inl)) > int(np.sum(best_inl)):
                    best_inl = inl
        if int(np.sum(best_inl)) < 5:
            continue
        t_in, f_in, s_in = ts_c[best_inl], fs_c[best_inl], sn_c[best_inl]
        if float(t_in[-1] - t_in[0]) < 2.2:
            continue
        deg_f = 2 if float(t_in[-1] - t_in[0]) >= 8.0 and len(t_in) >= 7 else 1
        c_poly = np.polyfit(t_in - t_in[0], f_in, deg_f)
        rms_p = float(np.sqrt(np.mean((f_in - np.polyval(c_poly, t_in - t_in[0])) ** 2)))
        avg_slp = float(f_in[-1] - f_in[0]) / float(t_in[-1] - t_in[0])
        if avg_slp <= min_neg_rate and rms_p <= max(4.5, 35.0 * f_scale):
            for tv, fv, sv in zip(t_in, f_in, s_in):
                moving_bursts.append({
                    "t": round(float(tv), 4),
                    "f_raw_hz": round(float(fv), 2),
                    "cw_snr_db": round(float(sv), 2),
                    "z_rad": round(float(sv), 2),
                })

    moving_bursts.sort(key=lambda b: float(b["t"]))
    return moving_bursts


def extract_leo_bursts_anyband(iq: np.ndarray, t_start: float, f_lo_hz: int, rate_hz: int) -> list[dict]:
    """Dispatch LEO Doppler burst extraction across VHF, UHF, and L-band center frequencies."""
    if int(f_lo_hz) >= 900_000_000:
        return extract_lband_bursts(iq, t_start, f_lo_hz, rate_hz)
    return extract_vhf_uhf_leo_bursts(iq, t_start, f_lo_hz, rate_hz)


def oblate_rotating_doppler(
    t: np.ndarray,
    u0: float,
    raan: float,
    r_eq_m: float,
    a_bar_m: float,
    f_ref_hz: float,
    lat_deg: float,
    inc_deg: float,
    omega_spin: float,
    j2_val: float,
    e2_surf: float,
    *,
    gm_val: float | None = None,
    om_u_override: float | None = None,
    alt_m: float = 0.0,
    df0_hz: float = 0.0,
    ecc_frozen: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate first-order secular-J2 and frozen-eccentricity oblate-planet Doppler shift for a rotating observer."""
    lat = math.radians(lat_deg)
    n_curv = r_eq_m / math.sqrt(max(0.2, 1.0 - e2_surf * (math.sin(lat) ** 2)))
    r_xy = (n_curv + alt_m) * math.cos(lat)
    r_z = (n_curv * (1.0 - e2_surf) + alt_m) * math.sin(lat)

    inc = math.radians(inc_deg)
    ci, si = math.cos(inc), math.sin(inc)
    si2 = si * si
    gam = 0.5 * j2_val * ((r_eq_m / a_bar_m) ** 2)
    if om_u_override is not None:
        om_u = float(om_u_override)
        n_bar = om_u / max(0.5, 1.0 + 3.0 * gam * (4.0 * ci * ci - 1.0))
    else:
        n_bar = math.sqrt(float(gm_val) / (a_bar_m ** 3))
        om_u = n_bar * (1.0 + 3.0 * gam * (4.0 * ci * ci - 1.0))
    raan_dot = -3.0 * gam * n_bar * ci
    raan_t = raan + raan_dot * t
    u = u0 + om_u * t
    r_orb = a_bar_m * (1.0 - 0.5 * gam * (3.0 * si2 - 2.0))

    co, so = np.cos(raan_t), np.sin(raan_t)
    if ecc_frozen == 0.0:
        cu, su = np.cos(u), np.sin(u)
        er_x, er_y, er_z = co * cu - so * su * ci, so * cu + co * su * ci, su * si
        et_x, et_y, et_z = -co * su - so * cu * ci, -so * su + co * cu * ci, cu * si
        xs, ys, zs = r_orb * er_x, r_orb * er_y, r_orb * er_z
        vt = r_orb * om_u
        vxs, vys, vzs = vt * et_x - raan_dot * ys, vt * et_y + raan_dot * xs, vt * et_z
    else:
        e_f = float(ecc_frozen)
        m_anom = u - 0.5 * math.pi
        ecc_a = m_anom + e_f * np.sin(m_anom)
        for _ in range(3):
            ecc_a = ecc_a - (ecc_a - e_f * np.sin(ecc_a) - m_anom) / (1.0 - e_f * np.cos(ecc_a))
        ce, se = np.cos(ecc_a), np.sin(ecc_a)
        rt_e = math.sqrt(max(1e-12, 1.0 - e_f * e_f))
        omc = 1.0 - e_f * ce
        cu, su = -(rt_e * se) / omc, (ce - e_f) / omc
        er_x, er_y, er_z = co * cu - so * su * ci, so * cu + co * su * ci, su * si
        et_x, et_y, et_z = -co * su - so * cu * ci, -so * su + co * cu * ci, cu * si
        r_ef = r_orb * omc
        vr_ef = r_orb * e_f * se * (om_u / omc)
        vt_ef = (r_orb * om_u * rt_e) / omc
        xs, ys, zs = r_ef * er_x, r_ef * er_y, r_ef * er_z
        vxs = vr_ef * er_x + vt_ef * et_x - raan_dot * ys
        vys = vr_ef * er_y + vt_ef * et_y + raan_dot * xs
        vzs = vr_ef * er_z + vt_ef * et_z

    th = omega_spin * t
    ct, st = np.cos(th), np.sin(th)
    xo, yo, zo = r_xy * ct, r_xy * st, np.full_like(t, r_z)
    vxo, vyo = -r_xy * omega_spin * st, r_xy * omega_spin * ct
    dx, dy, dz = xs - xo, ys - yo, zs - zo
    dvx, dvy, dvz = vxs - vxo, vys - vyo, vzs
    rho = np.sqrt(dx * dx + dy * dy + dz * dz)
    rdot = (dx * dvx + dy * dvy + dz * dvz) / np.maximum(rho, 1.0)
    f_tx = f_ref_hz + df0_hz
    return f_tx - f_tx * (rdot / C_MPS), rho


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
    ecc_frozen: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Earth-orbit secular-J2 and frozen-eccentricity Doppler shift for a rotating WGS84 observer."""
    return oblate_rotating_doppler(
        t, u0, raan, WGS84_A, WGS84_A + h_km * 1000.0, f_ref, lat_deg, inc_deg,
        OMEGA_EARTH, WGS84_J2, WGS84_E2, gm_val=gm_val, alt_m=alt_m, df0_hz=df0_hz, ecc_frozen=ecc_frozen,
    )


def j2_secular_rates(h_km: float, inc_deg: float, gm_val: float = GM_EARTH) -> tuple[float, float, float, float, float]:
    """Return semi-major axis, mean motion, J2 factor, argument-of-latitude rate, and RAAN precession rate."""
    a_m = WGS84_A + h_km * 1000.0
    n_bar = math.sqrt(gm_val / (a_m ** 3))
    ci = math.cos(math.radians(inc_deg))
    gam = 0.5 * WGS84_J2 * ((WGS84_A / a_m) ** 2)
    om_u = n_bar * (1.0 + 3.0 * gam * (4.0 * ci * ci - 1.0))
    raan_dot = -3.0 * gam * n_bar * ci
    return a_m, n_bar, gam, om_u, raan_dot


def orbital_tangent_seed(lat_deg: float, inc_deg: float, branch: int = 0, clamp: float = 0.96) -> tuple[float, float]:
    """Compute spherical-triangle ascending or descending orbital node seeds (raan_rel, u_tca) at lat_deg."""
    lr, ir = math.radians(lat_deg), math.radians(inc_deg)
    t_inc = math.tan(ir)
    lam = math.asin(float(np.clip(math.tan(lr) / t_inc if abs(t_inc) > 0.1 else 0.0, -clamp, clamp)))
    u_asc = math.atan2(math.cos(lr) * math.cos(ir) * math.sin(lam) + math.sin(lr) * math.sin(ir), math.cos(lr) * math.cos(lam))
    if branch == 0:
        return -lam, u_asc
    return math.pi + lam, math.pi - u_asc


def spherical_shell_doppler(
    t_rel: np.ndarray,
    t_tca: float,
    psi_rad: float,
    h_km: float,
    f_ref_hz: float,
    df0_hz: float = 0.0,
    r_earth_m: float = MEAN_EARTH_R_KM * 1000.0,
    df1_hz_s: float = 0.0,
    t_mid: float = 0.0,
) -> np.ndarray:
    """Evaluate closed-form non-rotating spherical-shell Keplerian Doppler shift for initial pass seeding."""
    ro = r_earth_m + h_km * 1000.0
    om = math.sqrt(GM_EARTH / (ro ** 3))
    dt = t_rel - t_tca
    cpsi = math.cos(psi_rad) * np.cos(om * dt)
    rho = np.sqrt(r_earth_m ** 2 + ro ** 2 - 2.0 * r_earth_m * ro * cpsi)
    rdot = (r_earth_m * ro * math.cos(psi_rad) * om * np.sin(om * dt)) / rho
    ftx = f_ref_hz + df0_hz + df1_hz_s * (t_rel - t_mid)
    return ftx - ftx * (rdot / C_MPS)


def extract_iq_carrier_track(
    iq: np.ndarray,
    rate_hz: float,
    t0_utc: float,
    f_center_hz: float = 0.0,
    step_s: float = 0.5,
    nfft: int = 32768,
    min_snr_db: float = 8.0,
    zero_dc_halfwidth: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice complex IQ into uniform frames and extract sub-bin log-parabolic dominant carrier frequencies."""
    ch = max(min(len(iq), nfft), int(round(step_s * rate_hz)))
    if ch < 64 or len(iq) < ch:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    nfft_eff = min(nfft, ch)
    n_sl = len(iq) // ch
    win = np.hanning(nfft_eff).astype(np.float64)
    f_bb = np.fft.fftshift(np.fft.fftfreq(nfft_eff, 1.0 / rate_hz))
    df_b = rate_hz / float(nfft_eff)
    t_list, f_list = [], []
    for si in range(n_sl):
        sl = iq[si * ch : (si + 1) * ch]
        ns = max(1, len(sl) // nfft_eff)
        po = (np.abs(np.fft.fftshift(np.fft.fft(sl[: ns * nfft_eff].reshape(ns, nfft_eff) * win, axis=1), axes=1)) ** 2).mean(axis=0)
        if zero_dc_halfwidth > 0 and nfft_eff > 4 * zero_dc_halfwidth:
            mid = nfft_eff // 2
            po[mid - zero_dc_halfwidth : mid + zero_dc_halfwidth + 1] = np.median(po)
        pk_i = int(np.argmax(po))
        med_o = float(np.median(po)) + 1e-18
        if min_snr_db <= 0.0 or 10.0 * math.log10(float(po[pk_i]) / med_o + 1e-18) >= min_snr_db:
            dlt = refined_subbin_delta(po, pk_i, log_domain=True)
            t_list.append(t0_utc + (si + 0.5) * (ch / float(rate_hz)))
            f_list.append(f_center_hz + float(f_bb[pk_i]) + dlt * df_b)
    return np.array(t_list, dtype=np.float64), np.array(f_list, dtype=np.float64)


def _normalize_burst_channels(bursts: list[dict], pilots: list[dict] | None) -> tuple[list[tuple[int, float, float, float, float]], float]:
    """Fold multi-channel FDMA bursts onto a single reference carrier via kinematic graph segmentation and Huber-RANSAC Doppler ratios."""
    t_all = np.array([float(b["t"]) for b in bursts], dtype=np.float64)
    if pilots and "f_raw_hz" in bursts[0]:
        ppm_all = interpolate_pilot_ppm(t_all, pilots)
        for b, ppm_val in zip(bursts, ppm_all):
            b["sdr_ppm_at_t"] = round(float(ppm_val), 5)
            b["f_corr_hz"] = round(float(b["f_raw_hz"]) / (1.0 + float(ppm_val) * 1e-6), 2)
    elif "f_corr_hz" not in bursts[0]:
        for b in bursts:
            b["f_corr_hz"] = float(b["f_raw_hz"])

    f_all = np.array([float(b["f_corr_hz"]) for b in bursts], dtype=np.float64)
    snrs = np.array([float(b.get("cw_snr_db", 0.0)) for b in bursts], dtype=np.float64)
    t0_ref = float(t_all[0])
    t_rel = t_all - t0_ref
    n = len(t_rel)
    if n < 5:
        f_ref = round(float(np.median(f_all)), -3) if n else 1.0
        return [(i, float(t_rel[i]), float(f_all[i]), f_ref, float(snrs[i])) for i in range(n)], f_ref

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    f_med_norm = float(np.median(f_all))
    f_sc_n = 1.0 if abs(f_med_norm - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, f_med_norm / 1_626_250_000.0)

    for i in range(n):
        for j in range(i + 1, n):
            dt = t_rel[j] - t_rel[i]
            if dt > 45.0:
                break
            df = f_all[j] - f_all[i]
            if dt < 0.03:
                if abs(df) <= max(45.0, 600.0 * f_sc_n):
                    parent[_find(i)] = _find(j)
            else:
                if abs(df) <= max(2400.0, 26_000.0 * f_sc_n) and (-750.0 * f_sc_n * dt - max(25.0, 250.0 * f_sc_n)) <= df <= (max(8.0, 50.0 * f_sc_n) * dt + max(25.0, 250.0 * f_sc_n)):
                    parent[_find(i)] = _find(j)

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)
    comp_list = [np.array(sorted(v)) for v in sorted(comps.values(), key=len, reverse=True)]
    c0 = comp_list[0]
    f_ref = round(float(np.median(f_all[c0])), -3)
    if len(comp_list) == 1 or len(c0) < 5:
        return [(i, float(t_rel[i]), float(f_all[i]), f_ref, float(snrs[i])) for i in range(n)], f_ref

    tc0, dfc0 = t_rel[c0], f_all[c0] - f_ref
    t_mid = 0.5 * float(t_rel[0] + t_rel[-1])
    t_half = max(5.0, 0.5 * float(t_rel[-1] - t_rel[0]))
    tau0 = (tc0 - t_mid) / t_half
    deg_p = 7 if len(tc0) >= 14 and t_half > 65.0 else (5 if len(tc0) >= 10 and t_half > 25.0 else 3)
    x0_p = np.zeros(deg_p + 1)
    x0_p[-2] = (dfc0[-1] - dfc0[0]) * (t_half / max(1.0, float(tc0[-1] - tc0[0])))
    x0_p[-1] = float(np.median(dfc0))
    s_cur = solve_nls(lambda c: np.polyval(c, tau0) - dfc0, x0_p, -np.inf, np.inf, soft_scale=120.0)
    s_cur = solve_nls(lambda c: np.polyval(c, tau0) - dfc0, s_cur.x, -np.inf, np.inf, soft_scale=18.0)

    matched: list[tuple[np.ndarray, float]] = [(c0, 1.0)]
    for ck in comp_list[1:]:
        tk, fk = t_rel[ck], f_all[ck]
        in_span = (tk >= tc0[0] - 25.0) & (tk <= tc0[-1] + 25.0)
        if int(np.sum(in_span)) >= 2:
            tk_s, fk_s = tk[in_span], fk[in_span]
            fp0 = f_ref + np.polyval(s_cur.x, (tk_s - t_mid) / t_half)
            ratios = fk_s / fp0
            best_inl = np.zeros(len(ratios), dtype=bool)
            for r_cand in ratios:
                inl_c = np.abs(fk_s / float(r_cand) - fp0) <= max(6.0, 60.0 * f_sc_n)
                if int(np.sum(inl_c)) > int(np.sum(best_inl)):
                    best_inl = inl_c
            if int(np.sum(best_inl)) >= 2:
                matched.append((ck, float(np.median(ratios[best_inl]))))

    if len(matched) > 1:
        for _ in range(2):
            t_j = np.concatenate([t_rel[ck] for ck, _ in matched])
            df_j = np.concatenate([f_all[ck] / rk - f_ref for ck, rk in matched])
            deg_j = 7 if len(t_j) >= 18 and t_half > 65.0 else deg_p
            x_init = np.pad(s_cur.x, (deg_j + 1 - len(s_cur.x), 0)) if deg_j > deg_p else s_cur.x
            s_cur = solve_nls(lambda c: np.polyval(c, (t_j - t_mid) / t_half) - df_j, x_init, -np.inf, np.inf, soft_scale=max(2.0, 18.0 * f_sc_n))
            deg_p = deg_j
            refined: list[tuple[np.ndarray, float]] = [(c0, 1.0)]
            for ck, rk in matched[1:]:
                fp_k = f_ref + np.polyval(s_cur.x, (t_rel[ck] - t_mid) / t_half)
                inl_k = np.abs(f_all[ck] / rk - fp_k) <= max(5.5, 55.0 * f_sc_n)
                if int(np.sum(inl_k)) >= 2:
                    refined.append((ck, float(np.median(f_all[ck][inl_k] / fp_k[inl_k]))))
            matched = refined

    pts = []
    for ck, rho_opt in matched:
        for idx_b in ck:
            pts.append((int(idx_b), float(t_rel[idx_b]), float(f_all[idx_b]) / rho_opt, f_ref * rho_opt, float(snrs[idx_b])))
    pts.sort(key=lambda x: x[1])
    return pts, f_ref


def fit_tracks_and_invert_orbit(
    bursts: list[dict],
    lat_deg: float,
    pilots: list[dict] | None = None,
    ignore_pilots: bool = False,
) -> dict:
    """Segment multi-channel bursts and invert single-pass orbital branch, altitude, and planetary GM."""
    if not bursts:
        return {"tracks": []}
    eff_pilots = None if ignore_pilots else pilots
    if ignore_pilots:
        bursts = [{k: v for k, v in b.items() if k != "f_corr_hz"} for b in bursts]
    pts, f_ref = _normalize_burst_channels(bursts, eff_pilots)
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

        s_h0 = solve_nls(
            lambda p: spherical_shell_doppler(tr_t, float(p[0]), float(p[1]), float(p[2]), f_ref, float(p[3]), r_earth) - tr_f,
            np.array([float(np.median(tr_t)), 0.05, 800.0, float(np.median(tr_f) - f_ref)]),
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

        sol_sph = solve_nls(
            lambda p: spherical_shell_doppler(ti, float(p[0]), float(p[1]), float(p[2]), f_ref, float(p[3]), r_earth) - fi,
            np.array([float(np.median(ti)), 0.04, h_seed, sol_r.x[2]]),
            [-220.0, 0.0001, 250.0, -50000.0],
            [280.0, 0.45, 2500.0, 50000.0],
        )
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
        h_ref_gm = h_fit_sph
        sol_gm = solve_nls(
            lambda p: eci_rotating_doppler(ti, p[0], p[1], h_fit_sph, p[3], f_ref, lat_deg, gm_val=p[2] * GM_EARTH)[0] - fi,
            np.array([sol_r.x[0], sol_r.x[1], 1.0, sol_r.x[2]]),
            [u_i - 0.7, raan_i - 0.7, 0.4, -50000.0],
            [u_i + 0.7, raan_i + 0.7, 2.0, +50000.0],
        )
        cov_g = np.linalg.pinv(sol_gm.jac.T @ sol_gm.jac) * (float(np.sum(sol_gm.fun ** 2)) / dof)
        sig_g = np.sqrt(np.maximum(0.0, np.diag(cov_g)))

        t_fine = np.linspace(float(np.min(ti)) - 60.0, float(np.max(ti)) + 60.0, 3001)
        _, rho_fine = eci_rotating_doppler(t_fine, sol_gm.x[0], sol_gm.x[1], h_fit_sph, sol_gm.x[3], f_ref, lat_deg, gm_val=sol_gm.x[2] * GM_EARTH)
        idx_min = int(np.argmin(rho_fine))
        rho_min_m = float(rho_fine[idx_min])
        r_oh = WGS84_A + h_fit_sph * 1000.0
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
            "gm_reference_altitude_km": round(h_ref_gm, 1),
            "gm_ratio": round(float(sol_gm.x[2]), 4),
            "gm_ratio_1sigma": round(float(sig_g[2]), 4),
            "gm_measured_m3_s2": float(f"{sol_gm.x[2] * GM_EARTH:.4e}"),
            "residual_rms_hz": round(rms_hz, 2),
            "residual_rms_mps": round(rms_hz / f_ref * C_MPS, 3),
        })

    return {"tracks": tracks_out}


def _load_json_or_jsonl_records(json_path: str) -> tuple[dict | None, list[dict]]:
    """Parse either a top-level JSON document or a newline-delimited JSONL record stream."""
    raw = pathlib.Path(json_path).read_text(encoding="utf-8-sig").strip()
    if not raw:
        return None, []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, [parsed]
        if isinstance(parsed, list):
            return None, [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass
    recs: list[dict] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if s:
            with contextlib.suppress(Exception):
                obj = json.loads(s)
                if isinstance(obj, dict):
                    recs.append(obj)
    return None, recs


def _extract_dominant_track_from_file(json_path: str, ignore_pilots: bool = False) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Extract the primary outlier-gated Keplerian Doppler track and pilot flag from a pass JSON file."""
    d, _ = _load_json_or_jsonl_records(json_path)
    if not isinstance(d, dict):
        return np.array([]), np.array([]), 1_626_416_666.67, False
    arc = d.get("leo_arc") or d
    raw_pilots = arc.get("pilots") or []
    pilots = [] if ignore_pilots else raw_pilots
    p_vals = [float(x["ppm"]) for x in pilots if isinstance(x, dict) and "ppm" in x]
    has_live_pilot = (not ignore_pilots) and (len(p_vals) >= 2)
    bursts = arc.get("bursts") or []
    if ignore_pilots:
        bursts = [{k: v for k, v in b.items() if k != "f_corr_hz"} for b in bursts]
    if not bursts:
        return np.array([]), np.array([]), 1_626_416_666.67, False
    pts, f_ref = _normalize_burst_channels(bursts, pilots)
    if len(pts) < 6:
        return np.array([]), np.array([]), f_ref, has_live_pilot
    t0_ref = float(bursts[0]["t"])
    ts_a = np.array([t0_ref + p[1] for p in pts], dtype=np.float64)
    fs_a = np.array([p[2] for p in pts], dtype=np.float64)
    dt = ts_a - ts_a[0]
    dt_mid = 0.5 * float(dt[-1])
    r_e = MEAN_EARTH_R_KM * 1000.0

    def _sph_fit(p: np.ndarray) -> np.ndarray:
        return spherical_shell_doppler(dt, float(p[0]), float(p[1]), float(p[2]), f_ref, float(p[3]), r_e, float(p[4]), dt_mid) - fs_a

    f_sc_tr = 1.0 if abs(f_ref - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, f_ref / 1_626_250_000.0)
    drift_lim = (0.05 if has_live_pilot else 15.0) * f_sc_tr
    p0 = np.array([dt_mid, 0.05, 780.0, float(np.median(fs_a) - f_ref), 0.0])
    lo = [-250.0, 1e-4, 350.0, -120000.0, -drift_lim]
    hi = [float(dt[-1]) + 250.0, 0.55, 1800.0, 120000.0, +drift_lim]
    s1 = solve_nls(_sph_fit, p0, lo, hi, soft_scale=max(6.0, 80.0 * f_sc_tr))
    s2 = solve_nls(_sph_fit, s1.x, lo, hi, soft_scale=max(2.0, 25.0 * f_sc_tr))
    inl = np.abs(_sph_fit(s2.x)) < max(12.0, (120.0 if has_live_pilot else 160.0) * f_sc_tr)
    ts_in, fs_in = ts_a[inl], fs_a[inl]
    if len(ts_in) >= 8 and float(ts_in[-1] - ts_in[0]) >= 20.0 and float(fs_in[-1] - fs_in[0]) <= -max(65.0, 800.0 * f_sc_tr):
        return ts_in, fs_in, f_ref, has_live_pilot

    # Separate simultaneous narrowband VHF/UHF (< 900 MHz) channels before spherical-shell Doppler gating
    if f_ref < 900_000_000.0 and len(bursts) >= 8:
        t_raw = np.array([float(b["t"]) for b in bursts], dtype=np.float64)
        f_raw = np.array([float(b.get("f_corr_hz", b["f_raw_hz"])) for b in bursts], dtype=np.float64)
        ord_f = np.argsort(f_raw)
        ch_grps: list[list[int]] = []
        cur_g = [int(ord_f[0])]
        for idx_g in ord_f[1:]:
            if float(f_raw[int(idx_g)] - f_raw[cur_g[-1]]) <= max(4500.0, 3.3e-5 * f_ref):
                cur_g.append(int(idx_g))
            else:
                ch_grps.append(sorted(cur_g, key=lambda k: t_raw[k]))
                cur_g = [int(idx_g)]
        ch_grps.append(sorted(cur_g, key=lambda k: t_raw[k]))
        ch_grps.sort(key=len, reverse=True)
        best_sub: tuple[np.ndarray, np.ndarray, float, bool] | None = None
        for grp in ch_grps[:4]:
            if len(grp) < 8:
                continue
            tg, fg = t_raw[grp], f_raw[grp]
            if float(tg[-1] - tg[0]) < 20.0:
                continue
            fr_g = round(float(np.median(fg)), -3)
            fsc_g = max(0.05, fr_g / 1_626_250_000.0)
            dt_g = tg - tg[0]
            dm_g = 0.5 * float(dt_g[-1])
            dl_g = (0.05 if has_live_pilot else 15.0) * fsc_g
            p0_g = np.array([dm_g, 0.05, 780.0, float(np.median(fg) - fr_g), 0.0])
            lo_g, hi_g = [-250.0, 1e-4, 350.0, -120000.0, -dl_g], [float(dt_g[-1]) + 250.0, 0.55, 1800.0, 120000.0, +dl_g]
            sg1 = solve_nls(lambda p: spherical_shell_doppler(dt_g, float(p[0]), float(p[1]), float(p[2]), fr_g, float(p[3]), r_e, float(p[4]), dm_g) - fg, p0_g, lo_g, hi_g, soft_scale=max(6.0, 80.0 * fsc_g))
            sg2 = solve_nls(lambda p: spherical_shell_doppler(dt_g, float(p[0]), float(p[1]), float(p[2]), fr_g, float(p[3]), r_e, float(p[4]), dm_g) - fg, sg1.x, lo_g, hi_g, soft_scale=max(2.0, 25.0 * fsc_g))
            res_g = spherical_shell_doppler(dt_g, float(sg2.x[0]), float(sg2.x[1]), float(sg2.x[2]), fr_g, float(sg2.x[3]), r_e, float(sg2.x[4]), dm_g) - fg
            inl_g = np.abs(res_g) < max(12.0, (120.0 if has_live_pilot else 160.0) * fsc_g)
            t_ig, f_ig = tg[inl_g], fg[inl_g]
            if len(t_ig) >= 8 and float(t_ig[-1] - t_ig[0]) >= 20.0 and float(f_ig[-1] - f_ig[0]) <= -max(65.0, 800.0 * fsc_g):
                if best_sub is None or len(t_ig) > len(best_sub[0]):
                    best_sub = (t_ig, f_ig, fr_g, has_live_pilot)
        if best_sub is not None:
            return best_sub

    return np.array([]), np.array([]), f_ref, has_live_pilot


def _extract_iono_epochs_from_file(json_path: str) -> list[dict]:
    """Load ionospheric and fast pure-natural sky-survey epoch records from a JSON or JSONL file."""
    d, recs = _load_json_or_jsonl_records(json_path)
    epochs: list[dict] = []
    if isinstance(d, dict):
        if isinstance(d.get("ionosphere_epochs"), list):
            epochs.extend(x for x in d["ionosphere_epochs"] if isinstance(x, dict))
        if isinstance(d.get("fast_natural_cycles"), list):
            epochs.extend(x for x in d["fast_natural_cycles"] if isinstance(x, dict))
        blk = d.get("ionosphere")
        if isinstance(blk, dict) and ("bands" in blk or "iris_bands" in blk):
            epochs.append(blk)
        if not epochs and "utc" in d and any(k in d for k in ("bands", "iris_bands", "vlf", "vlf_tweek", "gal_ladder", "galactic_dicke", "riometer_cna_db", "hi_21cm_fast")):
            epochs.append(d)
        return epochs
    for r in recs:
        if "utc" in r and any(k in r for k in ("bands", "iris_bands", "vlf", "vlf_tweek", "gal_ladder", "galactic_dicke", "riometer_cna_db", "hi_21cm_fast")):
            epochs.append(r)
    return epochs


def _extract_hi_epochs_from_file(json_path: str) -> list[dict]:
    """Load 21 cm neutral-hydrogen line centroid records from a survey JSON or JSONL file."""
    d, recs = _load_json_or_jsonl_records(json_path)
    if isinstance(d, dict) and isinstance(d.get("hi_21cm_epochs"), list):
        return list(d["hi_21cm_epochs"])
    return [r for r in recs if "f_hi_hz" in r]


def _hi_rolling_median_1d(arr: np.ndarray, half_w: int = 7) -> np.ndarray:
    """Apply a symmetric 1D running median filter with edge padding."""
    pad = np.pad(arr, half_w, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half_w + 1)
    return np.median(win, axis=1)


def _hi_excise_rf_spurs(profs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract static per-bin RF baselines and mask static comb teeth and intermittent narrowband spurs."""
    n_ep, n_bins = profs.shape
    med = np.median(profs, axis=0)
    std = np.std(profs, axis=0)
    hp_med = med - _hi_rolling_median_1d(med, half_w=7)
    hp_sig = 1.4826 * float(np.median(np.abs(hp_med))) + 1e-12
    hp_std = std - _hi_rolling_median_1d(std, half_w=7)
    std_sig = 1.4826 * float(np.median(np.abs(hp_std))) + 1e-12
    med_noise = 1.253 * float(np.median(std)) / math.sqrt(max(1, n_ep))
    bad_core = (
        (np.abs(hp_med) > max(3.0 * hp_sig, 8.0 * med_noise))
        | (hp_std > 3.5 * std_sig)
    )
    bad = np.convolve(bad_core.astype(np.int32), np.ones(5, dtype=np.int32), mode="same") > 0
    if int(np.sum(~bad)) < max(16, n_bins // 4):
        bad = np.zeros(n_bins, dtype=bool)
    return profs - med[None, :], bad, med


def _extract_sidereal_hi_epochs_from_stack(stack_path: pathlib.Path) -> tuple[list[dict], dict]:
    """Co-add multi-day 21 cm spectral stacks by sidereal slot with static-comb and spur excision."""
    cand_paths = [stack_path, stack_path.with_suffix(stack_path.suffix + ".bak")]
    utc = gmst = profs = f_edges = None
    for cp in cand_paths:
        if not cp.is_file():
            continue
        try:
            with np.load(str(cp), allow_pickle=False) as z:
                utc = np.asarray(z["utc"], dtype=np.float64)
                gmst = np.asarray(z["gmst_rad"], dtype=np.float64)
                profs = np.asarray(z["profiles"], dtype=np.float64)
                f_edges = np.asarray(z["f_edges_hz"], dtype=np.float64)
            break
        except Exception:
            continue
    if utc is None or profs is None or f_edges is None:
        return [], {}
    if profs.ndim != 2 or len(utc) < 12 or profs.shape[0] != len(utc) or len(f_edges) != profs.shape[1] + 1:
        return [], {}
    order = np.argsort(utc)
    utc, gmst, profs = utc[order], gmst[order] % (2.0 * math.pi), profs[order]
    n_ep, n_bins = profs.shape
    span_hr = float(utc[-1] - utc[0]) / 3600.0
    fc = 0.5 * (f_edges[:-1] + f_edges[1:])
    df_bin = float(abs(fc[1] - fc[0])) if n_bins >= 2 else 2343.75
    resid, bad, _ = _hi_excise_rf_spurs(profs)
    good = ~bad
    good_f = good.astype(np.float64)
    meta = {
        "stack_file": stack_path.name,
        "epochs_stacked": int(n_ep),
        "span_hr": round(span_hr, 2),
        "spur_bins_masked": int(np.sum(bad)),
        "coadd_detections": 0,
        "status": "accumulating_sidereal_baseline" if (span_hr < 36.0 or n_ep < 48) else "active",
    }
    if span_hr < 36.0 or n_ep < 48:
        return [], meta

    t_sid = 86164.0905
    n_slots = 24
    block_days = 1 if span_hr < 240.0 else 3
    block_idx = np.floor((utc - utc[0]) / (block_days * t_sid)).astype(np.int64)
    slot_idx = np.floor(gmst / (2.0 * math.pi / n_slots)).astype(np.int64) % n_slots
    k_smooth = max(5, int(round(37_500.0 / max(df_bin, 100.0))))
    if k_smooth % 2 == 0:
        k_smooth += 1
    ker = np.ones(k_smooth, dtype=np.float64)
    n_good_win = np.convolve(good_f, ker, mode="same")
    min_good_win = max(4.0, 0.5 * float(k_smooth))
    core_m = (np.abs(fc) <= 105_000.0) & (n_good_win >= min_good_win)
    if int(np.sum(core_m)) < 16:
        core_m = n_good_win >= min_good_win
    if not np.any(core_m):
        return [], meta
    core_idx = np.where(core_m)[0]

    coadd_epochs: list[dict] = []
    for b_id in sorted(set(block_idx.tolist())):
        for s_id in range(n_slots):
            sel = (block_idx == b_id) & (slot_idx == s_id)
            n_cell = int(np.sum(sel))
            if n_cell < 3:
                continue
            c_raw = np.median(resid[sel], axis=0)
            bin_med = float(np.median(c_raw[good]))
            bin_sig = 1.4826 * float(np.median(np.abs(c_raw[good] - bin_med))) + 1e-12
            sm = np.convolve((c_raw - bin_med) * good_f, ker, mode="same") / np.maximum(n_good_win, 1.0)
            sig_local = np.maximum(bin_sig / np.sqrt(np.maximum(n_good_win, 1.0)), 1e-12)
            snr_arr = sm / sig_local
            pk_full = int(core_idx[int(np.argmax(snr_arr[core_m]))])
            pk_f = float(fc[pk_full])
            pk_val = float(sm[pk_full])
            pk_snr = float(snr_arr[pk_full])
            wing_m = (np.abs(fc - pk_f) >= 45_000.0) & (n_good_win >= min_good_win)
            if int(np.sum(wing_m)) >= 20:
                w_med = float(np.median(sm[wing_m]))
                w_sig = 1.4826 * float(np.median(np.abs(sm[wing_m] - w_med))) + 1e-12
                pk_snr = min(pk_snr, (pk_val - w_med) / w_sig)
            if pk_snr < 5.0 or pk_val <= 0.0:
                continue
            loc_m = good & (np.abs(fc - pk_f) <= 20_000.0)
            raw_loc_pk = float(np.max(c_raw[loc_m] - bin_med)) if np.any(loc_m) else 0.0
            if raw_loc_pk / max(pk_val, 1e-12) > 2.8:
                continue
            cent_m = (np.abs(fc - pk_f) <= 30_000.0) & (sm > 0.35 * pk_val) & (n_good_win >= min_good_win)
            if int(np.sum(cent_m)) < 4:
                continue
            w_c = np.maximum(0.0, sm[cent_m])
            f_cent = float(HI_REST_HZ + np.sum(w_c * fc[cent_m]) / max(float(np.sum(w_c)), 1e-12))
            coadd_epochs.append({
                "t": round(float(np.median(utc[sel])), 2),
                "f_hi_hz": round(f_cent, 2),
                "snr_sigma": round(float(pk_snr), 2),
                "n_coadd": n_cell,
                "gmst_slot": int(s_id),
            })

    if len(coadd_epochs) >= 4:
        t_c = np.array([e["t"] for e in coadd_epochs], dtype=np.float64)
        f_c = np.array([e["f_hi_hz"] for e in coadd_epochs], dtype=np.float64)
        if float(np.ptp(t_c)) > 3.0 * t_sid and float(np.std(f_c)) < 25.0:
            coadd_epochs = []
            meta["status"] = "static_frequency_rejected"
    meta["coadd_detections"] = len(coadd_epochs)
    return coadd_epochs, meta


def gaussian_kurtosis_floor_db(iq: np.ndarray, nfft: int = 1024, sk_max: float = 0.20) -> tuple[float, int]:
    """Estimate circularly symmetric Gaussian noise floor in dB after excising non-Gaussian Spectral-Kurtosis bins."""
    z = np.asarray(iq, dtype=np.complex64)
    z = z - np.mean(z)
    step = nfft // 2
    if len(z) < 4 * nfft:
        pb = psd_welch(z, min(nfft, max(64, len(z) // 2)))
        return float(np.percentile(10.0 * np.log10(pb + 1e-12), 20)), int(len(pb))
    win = np.hanning(nfft).astype(np.float32)
    starts = range(0, len(z) - nfft + 1, step)
    frames = np.stack([z[s : s + nfft] for s in starts], axis=0) * win
    p_mat = (np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)) ** 2).astype(np.float64)
    mid = nfft // 2
    p_mat[:, mid - 3 : mid + 4] = np.median(p_mat[:, max(0, mid - 16) : min(nfft, mid + 17)], axis=1, keepdims=True)
    c0, c1 = int(round(0.15 * nfft)), int(round(0.85 * nfft))
    p_core = p_mat[:, c0:c1]
    m_fr = float(len(p_core))
    s_mean = np.mean(p_core, axis=0)
    sk = (m_fr / (m_fr + 1.0)) * (np.mean(p_core * p_core, axis=0) / (s_mean * s_mean + 1e-30) - 2.0)
    g_mask = np.abs(sk) <= sk_max
    if int(np.sum(g_mask)) < 16:
        g_mask = np.abs(sk) <= max(0.35, 1.75 * sk_max)
    sel = s_mean[g_mask] if int(np.sum(g_mask)) >= 8 else s_mean
    return float(np.percentile(10.0 * np.log10(sel + 1e-18), 20)), int(np.sum(g_mask))


def extract_sferic_tweek_epoch(iq: np.ndarray, fs_hz: float, f_center_hz: float = 5500.0) -> dict | None:
    """Estimate VLF lightning sferic waveguide cutoff frequency fc1 = c / (2h) from post-stroke dispersion."""
    z = np.asarray(iq, dtype=np.complex128) - np.mean(iq)
    nfft = max(64, 1 << int(round(math.log2(max(64.0, 0.0106 * fs_hz)))))
    step = max(8, int(round(0.0020 * fs_hz)))
    if len(z) < nfft + 45 * step:
        return None
    win = np.hanning(nfft)
    frames = np.stack([z[s : s + nfft] for s in range(0, len(z) - nfft + 1, step)], axis=0) * win
    p_mat = np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)) ** 2
    f_rf = float(f_center_hz) + np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / float(fs_hz)))
    hi_m = (f_rf >= 5500.0) & (f_rf <= min(9800.0, float(f_center_hz) + 0.44 * fs_hz))
    lo_check = (f_rf >= 1650.0) & (f_rf <= 2600.0)
    if int(np.sum(hi_m)) < 4 or int(np.sum(lo_check)) < 3:
        return None
    med_spec = np.median(p_mat, axis=0) + 1e-30
    if float(np.median(med_spec[lo_check])) < 0.04 * float(np.median(med_spec[hi_m])):
        return None
    p_w = p_mat / med_spec[None, :]
    hum50 = np.minimum(f_rf % 50.0, 50.0 - (f_rf % 50.0)) <= 9.0
    hum60 = np.minimum(f_rf % 60.0, 60.0 - (f_rf % 60.0)) <= 9.0
    clean_tw = (~hum50) & (~hum60)
    imp = np.mean(p_w[:, hi_m & clean_tw] if int(np.sum(hi_m & clean_tw)) >= 3 else p_w[:, hi_m], axis=1)
    n_tail = max(12, int(round(0.036 / (step / float(fs_hz)))))
    n_skip = max(3, int(round(0.008 / (step / float(fs_hz)))))
    strokes = [i for i in range(8, len(imp) - n_tail - 2) if imp[i] >= 5.5 and imp[i] == float(np.max(imp[i - 6 : i + 7]))]
    if len(strokes) < 3:
        return None
    stack = np.median(np.stack([p_w[i : i + n_tail] for i in strokes], axis=0), axis=0)
    tw_m = (f_rf >= 1550.0) & (f_rf <= 3550.0) & clean_tw
    if int(np.sum(tw_m)) < 5:
        return None
    f_tw = f_rf[tw_m]
    tail_prof = np.mean(stack[n_skip:n_tail, tw_m], axis=0)
    i_pk = int(np.argmax(tail_prof))
    if float(tail_prof[i_pk]) < 1.28:
        return None
    fc1_hz = (float(f_tw[i_pk]) + refined_subbin_delta(tail_prof, i_pk) * float(np.median(np.diff(f_tw)))) / 1.03
    return {
        "fc1_hz": round(fc1_hz, 2),
        "h_eff_km": round(C_KMS / (2.0 * max(1000.0, fc1_hz)), 2),
        "strokes": len(strokes),
        "tail_snr": round(float(tail_prof[i_pk]), 2),
    }


def _detect_arithmetic_comb_indices(freqs_hz: list[float], tol_hz: float = 38.0) -> set[int]:
    """Identify narrowband carrier indices belonging to an arithmetic switching-supply harmonic comb."""
    n = len(freqs_hz)
    if n < 3:
        return set()
    fs = np.asarray(freqs_hz, dtype=np.float64)
    bad: set[int] = set()
    for i in range(n):
        for j in range(i + 1, n):
            df_ij = abs(float(fs[j] - fs[i]))
            if df_ij < 11_000.0:
                continue
            for div_m in range(1, 17):
                step = df_ij / float(div_m)
                if not (11_000.0 <= step <= 260_000.0):
                    continue
                if min(step % 5000.0, 5000.0 - (step % 5000.0)) <= 25.0:
                    continue
                rem = np.abs(fs - fs[i]) % step
                errs = np.minimum(rem, step - rem)
                members = np.where(errs <= tol_hz)[0]
                if len(members) >= 3:
                    bad.update(int(k) for k in members)
    return bad


def extract_coherent_narrowband_carriers(
    iq: np.ndarray,
    fs_hz: float,
    f_center_hz: float,
    min_snr_db: float = 17.5,
    max_carriers: int = 6,
    reject_combs: bool = False,
) -> list[dict]:
    """Extract sub-Hz narrowband carriers and local oscillator reference lines from a full-aperture Hanning FFT."""
    z = np.asarray(iq, dtype=np.complex128) - np.mean(iq)
    n = len(z)
    if n < 4096:
        return []
    sp = np.abs(np.fft.fftshift(np.fft.fft(z * np.hanning(n)))) ** 2
    mid = n // 2
    sp[max(0, mid - 4) : min(n, mid + 5)] = np.median(sp[max(0, mid - 32) : min(n, mid + 33)])
    df_b = float(fs_hz) / float(n)
    f_grid = float(f_center_hz) + np.fft.fftshift(np.fft.fftfreq(n, 1.0 / float(fs_hz)))
    c0, c1 = int(round(0.12 * n)), int(round(0.88 * n))
    core_med = float(np.median(sp[c0:c1])) + 1e-30
    lin_thr = 10.0 ** (float(min_snr_db) / 10.0)
    cand_idx = np.where(sp[c0:c1] >= lin_thr * core_med)[0] + c0
    if len(cand_idx) == 0:
        return []
    nb_hw = max(16, int(round(45.0 / max(0.02, df_b))))
    sep_bins = max(8, int(round(20.0 / max(0.02, df_b))))
    scan_cap = max(28, 4 * max_carriers) if reject_combs else max_carriers
    out: list[dict] = []
    taken: list[int] = []
    for bi in cand_idx[np.argsort(sp[cand_idx])[::-1]]:
        b_i = int(bi)
        if any(abs(b_i - u) < sep_bins for u in taken):
            continue
        loc_med = float(np.median(sp[max(c0, b_i - nb_hw) : min(c1, b_i + nb_hw + 1)])) + 1e-30
        snr_loc = 10.0 * math.log10(float(sp[b_i]) / loc_med + 1e-18)
        if snr_loc < min_snr_db:
            continue
        f_exact = float(f_grid[b_i]) + refined_subbin_delta(sp, b_i, log_domain=True) * df_b
        if fs_hz >= 500_000.0 and min(f_exact % 48_000.0, 48_000.0 - (f_exact % 48_000.0)) <= 130.0:
            continue
        out.append({"f_hz": round(f_exact, 3), "snr_db": round(snr_loc, 2)})
        taken.append(b_i)
        if len(out) >= scan_cap:
            break
    if reject_combs and len(out) >= 3:
        comb_bad = _detect_arithmetic_comb_indices([float(c["f_hz"]) for c in out])
        if comb_bad:
            out = [c for idx_c, c in enumerate(out) if idx_c not in comb_bad]
    return out[:max_carriers]


def extract_vacant_fm_meteor_bursts(iq: np.ndarray, fs_hz: float) -> tuple[int, list[float]]:
    """Detect over-the-horizon VHF FM meteor pings on vacant channels and fit underdense ambipolar decay constants."""
    z = np.asarray(iq, dtype=np.complex64) - np.mean(iq)
    dt_frame = 0.025
    chunk = max(256, int(round(dt_frame * fs_hz)))
    n_fr = len(z) // chunk
    nfft = 256
    if n_fr < 24 or chunk < nfft:
        return 0, []
    win = np.hanning(nfft).astype(np.float32)
    frames = []
    for fi in range(n_fr):
        seg = z[fi * chunk : (fi + 1) * chunk]
        ns = len(seg) // nfft
        p = (np.abs(np.fft.fftshift(np.fft.fft(seg[: ns * nfft].reshape(ns, nfft) * win, axis=1), axes=1)) ** 2).mean(axis=0)
        p[nfft // 2 - 2 : nfft // 2 + 3] = np.median(p)
        frames.append(10.0 * np.log10(p + 1e-12))
    mat = np.stack(frames, axis=0)[:, 24 : nfft - 24]
    pass_med = float(np.median(mat))
    # Mask out bins occupied > 20% of the time by continuous local groundwave FM transmitters
    occ_frac = np.mean(mat >= pass_med + 4.5, axis=0)
    vacant = occ_frac <= 0.20
    if int(np.sum(vacant)) < 12:
        return 0, []
    v_mat = mat[:, vacant]
    ex_mat = v_mat - np.median(v_mat, axis=0, keepdims=True)
    pk_t = np.max(ex_mat, axis=1)
    pk_col = np.argmax(ex_mat, axis=1)
    pings = 0
    taus_ms: list[float] = []
    i_t = 1
    while i_t < n_fr - 4:
        if float(pk_t[i_t]) >= 6.5:
            j_end = i_t + 1
            while j_end < n_fr and float(pk_t[j_end]) >= 2.5:
                j_end += 1
            dur_fr = j_end - i_t
            if 2 <= dur_fr <= 65:
                pings += 1
                i_top = i_t + int(np.argmax(pk_t[i_t:j_end]))
                c_best = int(pk_col[i_top])
                tail_db = ex_mat[i_top : min(n_fr, i_top + 24), c_best]
                pos_m = tail_db >= 2.0
                n_dec = int(np.argmax(~pos_m)) if not np.all(pos_m) else len(tail_db)
                if n_dec >= 3:
                    t_s = np.arange(n_dec, dtype=np.float64) * dt_frame
                    ln_p = tail_db[:n_dec] * (math.log(10.0) / 10.0)
                    slp = float(np.polyfit(t_s, ln_p, 1)[0])
                    if -83.0 <= slp <= -3.12:
                        taus_ms.append(round(1000.0 / (-slp), 2))
            i_t = j_end + 1
        else:
            i_t += 1
    return pings, taus_ms


def _tle_ecef(l1: str, l2: str, unix_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a two-line element set with secular J2 precession into WGS84 ECEF position and velocity."""
    j2 = WGS84_J2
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
# Subcommand Engines and Estimators
# ---------------------------------------------------------------------------

def capture_folded_hi_spectrum(
    f_center_hz: int,
    cycles: int,
    dwell: float,
    throw_khz: float,
    gain: float,
    nfft: int,
    guard_hz: float,
    tag_prefix: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Capture a symmetric dual-LO frequency-switched 21 cm spectrum with polynomial baseline removal and folding."""
    rate = 2_400_000
    hop_hz = int(round(throw_khz * 500.0))
    f_lo_a, f_lo_b = f_center_hz - hop_hz, f_center_hz + hop_hz
    acc_a = np.zeros(nfft, dtype=np.float64)
    acc_b = np.zeros(nfft, dtype=np.float64)
    for cyc in range(cycles):
        if cyc % 2 == 0:
            iq_a, _ = capture_iq(f_lo_a, rate, gain, dwell, f"{tag_prefix}a")
            iq_b, _ = capture_iq(f_lo_b, rate, gain, dwell, f"{tag_prefix}b")
        else:
            iq_b, _ = capture_iq(f_lo_b, rate, gain, dwell, f"{tag_prefix}b")
            iq_a, _ = capture_iq(f_lo_a, rate, gain, dwell, f"{tag_prefix}a")
        acc_a += psd_welch(iq_a, nfft)
        acc_b += psd_welch(iq_b, nfft)
    r_bb = acc_a / np.maximum(acc_b, 1e-12) - 1.0
    f_bb = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / rate))
    fit_mask = (np.abs(f_bb) <= 850_000.0) & (np.abs(f_bb - hop_hz) > guard_hz) & (np.abs(f_bb + hop_hz) > guard_hz)
    med_r = float(np.median(r_bb[fit_mask]))
    mad_r = float(np.median(np.abs(r_bb[fit_mask] - med_r))) * 1.4826 + 1e-9
    clean_fit = fit_mask & (np.abs(r_bb - med_r) <= 4.0 * mad_r)
    r_flat = r_bb - np.polyval(np.polyfit(f_bb[clean_fit] / 1e6, r_bb[clean_fit], deg=4), f_bb / 1e6)
    df_bin = rate / nfft
    shift_bins = int(round(hop_hz / df_bin))
    mid = nfft // 2
    half_span = int(round((hop_hz - guard_hz) / df_bin))
    idx_offsets = np.arange(-half_span, half_span + 1)
    folded = 0.5 * (r_flat[mid + shift_bins + idx_offsets] - r_flat[mid - shift_bins + idx_offsets])
    return idx_offsets, folded, r_flat, clean_fit, df_bin


def solve_hi(args: argparse.Namespace) -> dict:
    """Run 1,420.4058 MHz 21 cm neutral-hydrogen spectroscopy and oscillator ppm calibration."""
    if getattr(args, "flipper_pilot", False):
        if not getattr(args, "allow_tx", False):
            raise SystemExit("Flipper harmonic pilot transmits on an unlocked sub-GHz band and requires --allow-tx")
        return with_pilot_session(True, None, getattr(args, "port", None), lambda fz, sub: measure_flipper_pilot_once(fz, sub))

    if getattr(args, "diff", None):
        on_path, off_path = args.diff
        on_d = np.load(on_path, allow_pickle=False)
        off_d = np.load(off_path, allow_pickle=False)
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
        temp_k = np.convolve((ratio - base) * float(args.tsys), np.ones(8) / 8.0, mode="same")
        core = (v_lsr >= -85.0) & (v_lsr <= 25.0)
        return {
            "mode": "HI_21CM_FIXED_LO_DIFF",
            "on_ephemeris": ephem_on,
            "off_ephemeris": ephem_off,
            "wing_1sigma_4kms_K": round(float(np.std(temp_k[wing])), 3),
            "plane_mean_K": round(float(np.mean(temp_k[core])), 3),
            "plane_peak_K": round(float(np.max(temp_k[core])), 3),
            "profile": [{"v_lsr_kms": round(float(v_lsr[i]), 2), "T_K": round(float(temp_k[i]), 3)} for i in range(0, nfft, 8) if abs(v_lsr[i]) <= 180.0],
        }

    if getattr(args, "calibrate_ppm", False):
        idx_offsets, folded, _, _, df_bin = capture_folded_hi_spectrum(
            int(round(HI_REST_HZ)), int(args.cycles), float(args.dwell), float(args.throw_khz), float(args.gain), 4096, 160_000.0, "hip"
        )
        folded_sm = np.convolve(folded, np.ones(16) / 16.0, mode="same")
        f_off_hz = idx_offsets * df_bin
        v_corr_kms = 0.0
        if args.lat is not None and args.lon is not None:
            v_corr_kms = astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), float(args.lat), float(args.lon))["v_obs_lsr_proj_kms"]
        f_expect_shift = HI_REST_HZ * (-v_corr_kms / C_KMS)
        srch = np.abs(f_off_hz - f_expect_shift) <= 220_000.0
        w_pos = np.maximum(0.0, folded_sm[srch] - float(np.percentile(folded_sm[srch], 35)))
        f_meas_off = float(np.sum(w_pos * f_off_hz[srch]) / np.sum(w_pos)) if float(np.sum(w_pos)) > 1e-12 else float(f_off_hz[srch][int(np.argmax(folded_sm[srch]))])
        ppm_hi = 1e6 * (f_expect_shift - f_meas_off) / HI_REST_HZ
        wing_sig = float(np.std(folded_sm[np.abs(f_off_hz - f_meas_off) > 180_000.0])) + 1e-12
        return {
            "mode": "HI_21CM_CRYSTAL_CALIBRATION",
            "t": round(time.time(), 3),
            "hi_rest_hz": HI_REST_HZ,
            "lsr_correction_kms": round(v_corr_kms, 3),
            "centroid_offset_hz": round(f_meas_off, 2),
            "ppm": round(ppm_hi, 4),
            "line_snr_sigma": round(float(np.max(folded_sm[srch]) / wing_sig), 2),
        }

    if args.lat is None or args.lon is None:
        raise SystemExit("hi folded and --save-ref modes require --lat <deg> --lon <deg>")

    def _run_obs(fz, sub):
        ppm_in = 0.0 if args.ppm is None else float(args.ppm)
        pilot = measure_flipper_pilot_once(fz, sub) if fz is not None else {"ppm": ppm_in, "t": time.time()}
        ephem = astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), float(args.lat), float(args.lon))
        f_center_sdr = int(round(HI_REST_HZ * (1.0 + pilot["ppm"] * 1e-6)))
        if getattr(args, "save_ref", None):
            rate, nfft = 2_400_000, 1024
            n_chunks = max(1, int(round(float(args.seconds) / 10.0)))
            chunk_s = float(args.seconds) / n_chunks
            acc = np.zeros(nfft, dtype=np.float64)
            for i in range(n_chunks):
                iq, _ = capture_iq(f_center_sdr, rate, float(args.gain), chunk_s, f"ref{i}")
                acc += psd_welch(iq, nfft)
            out_p = pathlib.Path(args.save_ref)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_p, psd=acc / n_chunks, f_center_sdr=f_center_sdr, rate=rate, nfft=nfft, pilot_ppm=pilot["ppm"], ephemeris_json=json.dumps(ephem))
            return {"mode": "HI_21CM_REFERENCE_SAVED", "saved": str(out_p), "ephemeris": ephem, "pilot": pilot}

        idx_offsets, folded, r_flat, clean_fit, df_bin = capture_folded_hi_spectrum(
            f_center_sdr, int(args.cycles), float(args.dwell), float(args.throw_khz), float(args.gain), 1024, 145_000.0, "hi"
        )
        folded_sm = np.convolve(folded, np.ones(8) / 8.0, mode="same") * float(args.tsys)
        v_lsr = C_KMS * (-idx_offsets * df_bin) / HI_REST_HZ + ephem["v_obs_lsr_proj_kms"]
        wing_fl = np.convolve(r_flat, np.ones(8) / 8.0, mode="same") * float(args.tsys)
        return {
            "mode": "HI_21CM_FOLDED_SPECTRUM",
            "ephemeris": ephem,
            "pilot": pilot,
            "cycles": int(args.cycles),
            "wing_1sigma_4kms_K": round(float(np.std(wing_fl[clean_fit])), 3),
            "profile": [{"v_lsr_kms": round(float(v_lsr[i]), 2), "T_K": round(float(folded_sm[i]), 3)} for i in range(0, len(v_lsr), 4)],
        }

    return with_pilot_session(bool(getattr(args, "allow_tx", False)), args.ppm, getattr(args, "port", None), _run_obs)


def prewarm_receiver(freq_hz: int, rate_hz: int, gain_db: float, seconds: float) -> None:
    """Operate the receiver continuously before crystal-free Doppler captures to stabilize oscillator temperature."""
    rem = float(seconds)
    idx = 0
    while rem > 0.2:
        step = min(15.0, rem)
        iq_w, _ = capture_iq(freq_hz, rate_hz, gain_db, step, f"warm{idx}")
        del iq_w
        rem -= step
        idx += 1


def capture_leo_pass_segments(
    f_lo_hz: int,
    segments: int,
    seg_seconds: float,
    gain_db: float = 49.6,
    allow_tx: bool = False,
    fixed_ppm: float | None = None,
    port: str | None = None,
    prewarm_seconds: float | None = None,
    initial_bursts: list[dict] | None = None,
    tag_prefix: str = "leo",
) -> tuple[list[dict], list[dict]]:
    """Capture segmented LEO Doppler pass bursts alongside optional Flipper Zero harmonic pilot measurements."""
    ppm_in = 0.0 if fixed_ppm is None else float(fixed_ppm)

    def _run_seg(fz, sub):
        pw_s = float(prewarm_seconds) if prewarm_seconds is not None else (0.0 if fz is not None else 45.0)
        if pw_s > 0.0:
            prewarm_receiver(f_lo_hz, 2_048_000, gain_db, pw_s)
        pilots = [measure_flipper_pilot_once(fz, sub)] if fz is not None else [{"t": time.time(), "ppm": ppm_in}]
        bursts = list(initial_bursts or [])
        for si in range(int(segments)):
            if si > 0 or fz is not None:
                time.sleep(0.18 if fz is not None else 0.02)
            iq_s, ts_s = capture_iq(f_lo_hz, 2_048_000, gain_db, float(seg_seconds), f"{tag_prefix}_{si}")
            pilots.append(measure_flipper_pilot_once(fz, sub) if fz is not None else {"t": time.time(), "ppm": ppm_in})
            bursts.extend(extract_leo_bursts_anyband(iq_s, ts_s, f_lo_hz, 2_048_000))
            del iq_s
        if bursts:
            t_all = np.array([float(b["t"]) for b in bursts], dtype=np.float64)
            ppm_all = interpolate_pilot_ppm(t_all, pilots)
            for b, ppm_t in zip(bursts, ppm_all):
                b["sdr_ppm_at_t"] = round(float(ppm_t), 5)
                b["f_corr_hz"] = round(float(b["f_raw_hz"]) / (1.0 + float(ppm_t) * 1e-6), 2)
        bursts.sort(key=lambda x: float(x["t"]))
        return pilots, bursts

    return with_pilot_session(allow_tx, fixed_ppm, port, _run_seg)


def solve_tle_locate(pass1: str, pass2: str, tle_path: str) -> dict:
    """Solve two-pass whole-Earth Doppler geolocation against an offline TLE catalog."""
    tle_lines = [ln.strip() for ln in pathlib.Path(tle_path).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    sats = [(tle_lines[i], tle_lines[i + 1], tle_lines[i + 2]) for i in range(0, len(tle_lines) - 2, 3) if tle_lines[i + 1].startswith("1 ")]
    t1, f1, f_ref1, _ = _extract_dominant_track_from_file(pass1)
    t2, f2, f_ref2, _ = _extract_dominant_track_from_file(pass2)
    sat_p1 = [(name, *_tle_ecef(l1, l2, t1)) for name, l1, l2 in sats]
    sat_p2 = [(name, *_tle_ecef(l1, l2, t2)) for name, l1, l2 in sats]
    seeds = []
    for s_b, (name_b, r2, v2) in enumerate(sat_p2):
        u_m = r2[len(r2) // 2] / np.linalg.norm(r2[len(r2) // 2])
        lat_s = math.degrees(math.asin(float(u_m[2])))
        lon_s = math.degrees(math.atan2(float(u_m[1]), float(u_m[0])))
        for dlon in (-3.5, +3.5):
            sol = solve_nls(
                lambda p: (f_ref2 + p[2]) - (f_ref2 + p[2]) * (np.sum((r2 - wgs84_ecef(p[0], p[1])[None, :]) * v2, axis=1) / np.linalg.norm(r2 - wgs84_ecef(p[0], p[1])[None, :], axis=1) / C_MPS) - f2,
                np.array([np.clip(lat_s, -84, 84), ((lon_s + dlon + 180) % 360) - 180, float(np.median(f2) - f_ref2)]),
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
            df0_a = float(np.mean(f1 - (f_ref1 - f_ref1 * (np.sum(dr1 * v1_a, axis=1) / np.linalg.norm(dr1, axis=1) / C_MPS))))
            sol_j = solve_nls(
                lambda p: np.concatenate([
                    (f_ref1 + p[2]) - (f_ref1 + p[2]) * (np.sum((r1_a - wgs84_ecef(p[0], p[1])[None, :]) * v1_a, axis=1) / np.linalg.norm(r1_a - wgs84_ecef(p[0], p[1])[None, :], axis=1) / C_MPS) - f1,
                    (f_ref2 + p[3]) - (f_ref2 + p[3]) * (np.sum((r2_b - wgs84_ecef(p[0], p[1])[None, :]) * v2_b, axis=1) / np.linalg.norm(r2_b - wgs84_ecef(p[0], p[1])[None, :], axis=1) / C_MPS) - f2,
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
    return {"mode": "TLE_CATALOG_DOPPLER_LOCATE", "solutions": out}


def _measure_multiband_diurnal_addons(include_satellites: bool = True, natural_only: bool = False) -> dict:
    """Measure Galactic synchrotron, VHF meteor scatter, sun-synchronous sentry, and 1,090 MHz diurnal channels."""
    out: dict = {}

    # Symmetric A-B-B-A Dicke Galactic synchrotron continuum ladder sampled prior to L-band sweeps
    gd: dict = {}
    fl_446_pair: list[float] = []
    ng_446_pair: list[int] = []
    for fm, key_fl in (
        (446_500_000, "fl_446_a"),
        (49_000_000, "fl_49_db"),
        (73_800_000, "fl_74_db"),
        (151_500_000, "fl_151_db"),
        (408_000_000, "fl_408_db"),
        (446_500_000, "fl_446_b"),
    ):
        time.sleep(0.11)
        iq_g, _ = capture_iq(fm, 2_048_000, 40.2, 1.3, f"gal{fm // 1_000_000}")
        fl_g, ng_b = gaussian_kurtosis_floor_db(iq_g, nfft=1024, sk_max=0.20)
        if not natural_only and key_fl == "fl_446_a":
            c446 = extract_coherent_narrowband_carriers(iq_g, 2_048_000.0, float(fm), min_snr_db=24.0, max_carriers=2)
            if c446:
                out.setdefault("local_lo_refs", []).extend(c446)
        del iq_g
        if key_fl in ("fl_446_a", "fl_446_b"):
            fl_446_pair.append(fl_g)
            ng_446_pair.append(ng_b)
        else:
            gd[key_fl] = round(fl_g, 3)
            gd[f"{key_fl}_gauss_bins"] = ng_b
    gd["fl_446_db"] = round(float(np.mean(fl_446_pair)), 3)
    gd["fl_446_db_gauss_bins"] = int(round(float(np.mean(ng_446_pair))))
    gd["diff_db"] = round(gd["fl_49_db"] - gd["fl_446_db"], 3)
    gd["diff_74_db"] = round(gd["fl_74_db"] - gd["fl_446_db"], 3)
    gd["diff_151_db"] = round(gd["fl_151_db"] - gd["fl_446_db"], 3)
    gd["diff_408_db"] = round(gd["fl_408_db"] - gd["fl_446_db"], 3)
    out["galactic_dicke"] = gd

    # Opportunistic VHF meteor-scatter and passive LO reference channels (skipped under --natural-only)
    if not natural_only:
        time.sleep(0.15)
        iq50, _ = capture_iq(50_300_000, 2_048_000, 40.2, 2.4, "m50")
        n_f50, nfft50 = 48, 512
        chunk50 = len(iq50) // n_f50
        win50 = np.hanning(nfft50).astype(np.float32)
        frames50 = []
        for fi in range(n_f50):
            seg = iq50[fi * chunk50 : (fi + 1) * chunk50]
            ns = len(seg) // nfft50
            p = (np.abs(np.fft.fftshift(np.fft.fft(seg[: ns * nfft50].reshape(ns, nfft50) * win50, axis=1), axes=1)) ** 2).mean(axis=0)
            p[nfft50 // 2 - 2 : nfft50 // 2 + 3] = np.median(p)
            frames50.append(10.0 * np.log10(p + 1e-12))
        del iq50
        mat50 = np.stack(frames50, axis=0)
        trans50 = mat50 - np.median(mat50, axis=0, keepdims=True)
        trans50_sm = np.median(np.stack([np.roll(trans50, k, axis=1) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)[:, 64:448]
        frame_peaks50 = np.max(trans50_sm, axis=1)
        out["vhf_meteor_50m"] = {
            "ping_frames_6db": int(np.sum(frame_peaks50 >= 6.0)),
            "max_ping_db": round(float(np.max(frame_peaks50)), 2),
        }

        fm_pings_tot = 0
        fm_taus_all: list[float] = []
        lo_refs: list[dict] = []
        for f_fm in (90_500_000, 96_500_000, 102_500_000):
            time.sleep(0.12)
            iq_fm, _ = capture_iq(f_fm, 2_048_000, 32.8, 2.2, f"fm{f_fm // 1_000_000}")
            p_cnt, taus_k = extract_vacant_fm_meteor_bursts(iq_fm, 2_048_000.0)
            fm_pings_tot += p_cnt
            fm_taus_all.extend(taus_k)
            if f_fm == 96_500_000:
                lo_refs.extend(extract_coherent_narrowband_carriers(iq_fm, 2_048_000.0, float(f_fm), min_snr_db=24.0, max_carriers=3))
            del iq_fm
        out["vhf_meteor_fm"] = {
            "pings": int(fm_pings_tot),
            "median_decay_ms": (round(float(np.median(fm_taus_all)), 2) if fm_taus_all else None),
            "decay_samples": len(fm_taus_all),
        }
        if lo_refs:
            out["local_lo_refs"] = lo_refs

    # Dual-shell sun-synchronous moving-Doppler sentry and S-curve tracking (137.5 MHz and 436.75 MHz)
    def _scan_sso_band(
        f_center_hz: int,
        gain_db: float,
        half_bins: int,
        rate_lo: float,
        rate_hi: float,
        n_rates: int,
        ext_seg_s: int,
        min_drop_hz: float,
        tag: str,
    ) -> dict:
        time.sleep(0.15)
        iq_b, ts_b = capture_iq(f_center_hz, 2_048_000, gain_db, 5.0, tag)
        n_tb, nfft_b = 10, 32768
        df_bin_b = 2_048_000.0 / nfft_b  # 62.5 Hz
        chunk_b = len(iq_b) // n_tb
        win_b = np.hanning(nfft_b).astype(np.float32)
        snr_mat_b = np.zeros((n_tb, nfft_b), dtype=np.float32)
        for ti in range(n_tb):
            seg = iq_b[ti * chunk_b : (ti + 1) * chunk_b]
            ns = len(seg) // nfft_b
            p = (np.abs(np.fft.fftshift(np.fft.fft(seg[: ns * nfft_b].reshape(ns, nfft_b) * win_b, axis=1), axes=1)) ** 2).mean(axis=0)
            p[nfft_b // 2 - 3 : nfft_b // 2 + 4] = np.median(p)
            pdb = 10.0 * np.log10(p + 1e-12)
            blk_med = np.repeat(np.median(pdb.reshape(512, 64), axis=1), 64)
            snr_mat_b[ti] = pdb - blk_med
        del iq_b
        c0_b, c1_b = nfft_b // 2 - half_bins, nfft_b // 2 + half_bins
        seed_bins_b = np.where((snr_mat_b[0, c0_b:c1_b] >= 8.5) & (snr_mat_b[0, c0_b:c1_b] <= 52.0))[0] + c0_b
        mov_tracks = 0
        best_snr_b = 0.0
        best_rate_b = 0.0
        best_bin_b = -1
        used_b = -100
        for sb in seed_bins_b:
            if sb - used_b < 8:
                continue
            if not (snr_mat_b[0, sb] >= snr_mat_b[0, sb - 2] and snr_mat_b[0, sb] >= snr_mat_b[0, sb + 2]):
                continue
            # Veto symmetric fractional-N mirror spurs at conjugate bin nfft_b - sb
            sb_mir = nfft_b - int(sb)
            if 16 <= sb_mir < nfft_b - 16 and abs(sb_mir - int(sb)) >= 12 and float(np.max(snr_mat_b[0, sb_mir - 3 : sb_mir + 4])) >= 7.5:
                continue
            if float(np.median(snr_mat_b[:, sb])) >= float(snr_mat_b[0, sb]) - 1.5:
                continue
            if float(np.median(snr_mat_b[-3:, sb])) >= float(snr_mat_b[0, sb]) - 2.2:
                continue
            # Reject skirts walking toward a louder stationary terrestrial carrier
            near_stat = float(np.max(np.median(snr_mat_b[:, max(0, int(sb) - 24) : min(nfft_b, int(sb) + 5)], axis=0)))
            if near_stat >= float(snr_mat_b[0, sb]) + 3.0:
                continue
            for rate_hz_s in np.linspace(rate_lo, rate_hi, n_rates):
                bins_t = np.clip(np.round(sb + (rate_hz_s * 0.5 * np.arange(n_tb)) / df_bin_b).astype(int), 2, nfft_b - 3)
                if int(bins_t[-1]) > int(sb) - 2:
                    continue
                vals = np.maximum.reduce([snr_mat_b[np.arange(n_tb), bins_t - 1], snr_mat_b[np.arange(n_tb), bins_t], snr_mat_b[np.arange(n_tb), bins_t + 1]])
                if int(np.sum(vals >= 7.5)) >= 6 and int(np.sum(vals[-3:] >= 7.2)) >= 1:
                    m_snr = float(np.mean(vals))
                    if m_snr > best_snr_b:
                        best_snr_b = m_snr
                        best_rate_b = float(rate_hz_s)
                        best_bin_b = int(sb)
                    mov_tracks += 1
                    used_b = int(sb)
                    break
        info_b: dict = {
            "moving_tracks": int(mov_tracks),
            "best_snr_db": round(best_snr_b, 2),
            "df_dt_hz_s": round(best_rate_b, 2),
        }
        if mov_tracks >= 1 and best_snr_b >= 7.6 and best_bin_b >= 0:
            arc_ts, arc_fs = [], []
            f_grid_b = float(f_center_hz) + np.fft.fftshift(np.fft.fftfreq(nfft_b, 1.0 / 2_048_000.0))
            last_lock_t = ts_b + 5.0
            last_lock_f = float(f_grid_b[best_bin_b]) + best_rate_b * 5.0
            cur_rate = best_rate_b
            for seg_idx in range(2):
                time.sleep(0.12)
                iq_ext, ts_ext = capture_iq(f_center_hz, 2_048_000, gain_db, float(ext_seg_s), f"{tag}_ext{seg_idx}")
                ch_e = len(iq_ext) // ext_seg_s
                for si in range(ext_seg_s):
                    t_m = ts_ext + (si + 0.5) * 1.0
                    f_pred = last_lock_f + cur_rate * (t_m - last_lock_t)
                    b_center = int(np.argmin(np.abs(f_grid_b - f_pred)))
                    if 25 <= b_center < nfft_b - 25:
                        sl = iq_ext[si * ch_e : (si + 1) * ch_e]
                        ns_e = len(sl) // nfft_b
                        pe = (np.abs(np.fft.fftshift(np.fft.fft(sl[: ns_e * nfft_b].reshape(ns_e, nfft_b) * win_b, axis=1), axes=1)) ** 2).mean(axis=0)
                        loc_w = pe[b_center - 16 : b_center + 17]
                        med_w = float(np.median(pe[max(0, b_center - 96) : min(nfft_b, b_center + 97)])) + 1e-18
                        pk_l = int(np.argmax(loc_w))
                        snr_l = 10.0 * math.log10(float(loc_w[pk_l]) / med_w + 1e-18)
                        if snr_l >= 7.5:
                            b_pk = b_center - 16 + pk_l
                            dlt = refined_subbin_delta(pe, b_pk, log_domain=True)
                            f_meas = float(f_grid_b[b_pk]) + dlt * df_bin_b
                            arc_ts.append(round(t_m, 3))
                            arc_fs.append(round(f_meas, 2))
                            last_lock_t, last_lock_f = t_m, f_meas
                            if len(arc_ts) >= 4 and (arc_ts[-1] - arc_ts[-4]) >= 1.5:
                                est_r = (arc_fs[-1] - arc_fs[-4]) / (arc_ts[-1] - arc_ts[-4])
                                cur_rate = float(np.clip(est_r, rate_lo * 1.35, -2.0))
                del iq_ext
            if len(arc_ts) >= 12 and (arc_fs[-1] - arc_fs[0]) < min_drop_hz:
                info_b["sso_arc"] = {"t_utc": arc_ts, "f_hz": arc_fs}
        return info_b

    if include_satellites:
        out["vhf_sso_137m"] = _scan_sso_band(137_500_000, 25.4, 9600, -42.0, -5.5, 20, 25, -120.0, "s137")
        out["uhf_sso_436m"] = _scan_sso_band(436_750_000, 28.0, 13600, -150.0, -28.0, 26, 20, -320.0, "s436")

    # 1,090 MHz secondary-radar occupancy and fourth-order cumulant (skipped under --natural-only)
    if not natural_only:
        hits_per_win: list[int] = []
        active_1s_total = 0
        k4_all_blocks: list[np.ndarray] = []
        for wi in range(4):
            time.sleep(0.15)
            iq1090, _ = capture_iq(1_090_000_000, 2_000_000, 49.6, 8.0, f"p1090_{wi}")
            mag = np.abs(iq1090).astype(np.float32)
            del iq1090
            n_1ms = len(mag) // 2000
            if n_1ms >= 100:
                p2_blk = (mag[: n_1ms * 2000].astype(np.float64) ** 2).reshape(n_1ms, 2000)
                k4_b = np.mean(p2_blk * p2_blk, axis=1) / (np.mean(p2_blk, axis=1) ** 2 + 1e-18) - 2.0
                k4_all_blocks.append(k4_b)
            med = float(np.median(mag))
            mad = float(np.median(np.abs(mag - med))) * 1.4826 + 1e-6
            n = len(mag) - 130
            p_min = np.minimum.reduce([mag[0:n], mag[2 : n + 2], mag[7 : n + 7], mag[9 : n + 9]])
            g_max = np.maximum.reduce([mag[1 : n + 1], mag[3 : n + 3], mag[4 : n + 4], mag[5 : n + 5], mag[8 : n + 8], mag[10 : n + 10]])
            cand = np.where((p_min >= med + 4.8 * mad) & (g_max <= 0.55 * p_min))[0]
            del p_min, g_max
            hits_w = 0
            sec_seen: set[int] = set()
            last_i = -200
            for idx in cand:
                if int(idx) - last_i >= 120:
                    if float(np.mean(mag[int(idx) + 16 : int(idx) + 120])) >= med + 1.2 * mad:
                        hits_w += 1
                        last_i = int(idx)
                        sec_seen.add(min(7, int(idx) // 2_000_000))
            del mag
            active_1s_total += len(sec_seen)
            hits_per_win.append(hits_w)
        tot1090 = int(sum(hits_per_win))
        k4_cat = np.concatenate(k4_all_blocks) if k4_all_blocks else np.zeros(1)
        out["lband_1090m"] = {
            "frames_8s": int(round(tot1090 / 4.0)),
            "frames_total": tot1090,
            "windows_s": [8.0] * 4,
            "frames_per_window": hits_per_win,
            "active_secs_32s": int(active_1s_total),
            "wick_k4_p75": round(float(np.percentile(k4_cat, 75)), 5),
            "wick_k4_p90": round(float(np.percentile(k4_cat, 90)), 5),
            "rate_hz": round(tot1090 / 32.0, 3),
        }

    return out


def _measure_hf_skywave_epoch(
    include_multiband: bool = True,
    include_satellites: bool = True,
    natural_only: bool = False,
) -> dict:
    """Measure the 26.5-35.5 MHz upper-HF continuum, cosmic riometer floor, and coherent skywave carriers."""
    t_utc = time.time()
    hf_pts = []
    sky_carriers: list[dict] = []
    x_blk = np.linspace(-1.0, 1.0, 16)
    x_core = np.linspace(-1.0, 1.0, 3200)
    # Avoid integer multiples of 16/24/32/48 MHz local oscillator harmonics
    t3_hits: list[tuple[float, float]] = []
    for fm in [26.5, 27.185, 28.4, 29.6, 31.3, 35.5]:
        time.sleep(0.18)
        dwell_s = 1.8 if (not natural_only and fm in (26.5, 27.185, 28.4)) else 1.2
        iq, _ = capture_iq(int(round(fm * 1e6)), 2_048_000, 49.6, dwell_s, "hf")
        g_fl, g_nb = gaussian_kurtosis_floor_db(iq, nfft=1024, sk_max=0.20)
        # Broadband solar Type III transient monitor across 20 ms median-floor frames
        t3_ex_db = 0.0
        n_fr_t3 = len(iq) // 40960
        if n_fr_t3 >= 12:
            z_t3 = iq[: n_fr_t3 * 40960].reshape(n_fr_t3, 40, 1024)
            p_t3 = np.median(np.mean(np.abs(np.fft.fft(z_t3, axis=2)) ** 2, axis=1)[:, 128:896], axis=1)
            p_t3_db = 10.0 * np.log10(p_t3 + 1e-18)
            t3_ex_db = float(np.max(p_t3_db) - np.median(p_t3_db))
            if t3_ex_db >= 4.5:
                t3_hits.append((fm, round(t3_ex_db, 2)))
        if not natural_only and fm in (26.5, 27.185, 28.4):
            sky_carriers.extend(extract_coherent_narrowband_carriers(iq, 2_048_000.0, fm * 1.0e6, min_snr_db=17.5, max_carriers=6, reject_combs=True))
        pb = psd_welch(iq, 4096)
        del iq
        pdb = 10.0 * np.log10(pb + 1e-12)
        pdb_med5 = np.median(np.stack([np.roll(pdb, k) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)
        pdb_core = pdb_med5[448:3648]
        fl = float(np.median(pdb_core))
        y_blk = np.percentile(pdb_core.reshape(16, 200), 25, axis=1)
        base_curve = np.polyval(np.polyfit(x_blk, y_blk, 2), x_core)
        detrended = pdb_core - base_curve
        detrended -= float(np.median(detrended))
        hf_pts.append({
            "f_mhz": fm,
            "floor_db": round(fl, 2),
            "gauss_floor_db": round(g_fl, 3),
            "gauss_bins": g_nb,
            "type3_burst_db": round(t3_ex_db, 2),
            "p95_excess_db": (0.0 if natural_only else round(float(np.percentile(detrended, 95)), 2)),
            "p99_excess_db": (0.0 if natural_only else round(float(np.percentile(detrended, 99)), 2)),
            "bins_above_6db": int(np.sum(detrended >= 6.0)),
        })
    ref_floor = float(np.median([p["floor_db"] for p in hf_pts[-4:]]))
    for p in hf_pts:
        p["pll_locked"] = bool(p["floor_db"] >= ref_floor - 14.0)
    res: dict = {"utc": round(t_utc, 3), "bands": hf_pts}
    if len(t3_hits) >= 2:
        res["solar_type3_burst"] = {"bands_hit": [x[0] for x in t3_hits], "max_excess_db": max(x[1] for x in t3_hits)}
    pure_g = {p["f_mhz"]: p["gauss_floor_db"] for p in hf_pts if p["pll_locked"] and p.get("gauss_bins", 0) >= 360}
    ref_rio_f = 35.5 if 35.5 in pure_g else (31.3 if 31.3 in pure_g else None)
    if ref_rio_f is not None and (26.5 in pure_g or 28.4 in pure_g):
        low_vals = [pure_g[f] for f in (26.5, 28.4) if f in pure_g]
        res["riometer_cna_db"] = round(float(pure_g[ref_rio_f] - np.mean(low_vals)), 3)
    if not natural_only and sky_carriers:
        if len(sky_carriers) >= 3:
            cross_comb = _detect_arithmetic_comb_indices([float(c["f_hz"]) for c in sky_carriers])
            if cross_comb:
                sky_carriers = [c for idx_c, c in enumerate(sky_carriers) if idx_c not in cross_comb]
        if sky_carriers:
            res["hf_skywave_carriers"] = sky_carriers
    if include_multiband:
        res.update(_measure_multiband_diurnal_addons(include_satellites=include_satellites, natural_only=natural_only))
    return res


def _project_pass_nuisance(tk: np.ndarray, diff: np.ndarray, project_drift: bool, f_ref: float = 1_626_250_000.0) -> np.ndarray:
    """Project out mean carrier offset and crystal-free local-oscillator thermal drift from pass residuals."""
    f_sc = 1.0 if abs(float(f_ref) - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, float(f_ref) / 1_626_250_000.0)
    df0_opt = float(np.clip(-np.mean(diff), -120000.0, 120000.0))
    res = diff + df0_opt
    if project_drift and len(tk) >= 8:
        if float(f_ref) >= 900_000_000.0:
            ev = np.exp(-(tk - float(tk[0])) / 52.0)
            ec = ev - float(np.mean(ev))
            ce = float(np.clip(-float(np.sum(ec * res)) / (float(np.sum(ec * ec)) + 1.2), -750.0 * f_sc, 250.0 * f_sc))
            res = res + ce * ec
        tc = tk - float(np.mean(tk))
        c1 = float(np.clip(-float(np.sum(tc * res)) / (float(np.sum(tc * tc)) + 600.0), -4.5 * f_sc, 4.5 * f_sc))
        res = res + c1 * tc
    return res


_GAL_SYNCH_CACHE: dict[tuple[int, float, float, str], tuple[np.ndarray, np.ndarray]] = {}


def _galactic_synchrotron_sky_map(lats_deg: np.ndarray, beam_mode: str = "baseline") -> tuple[np.ndarray, np.ndarray]:
    """Compute upper-hemisphere Galactic synchrotron antenna temperature curves over a 320-point Fibonacci sphere."""
    ck = (len(lats_deg), round(float(lats_deg[0]), 4), round(float(lats_deg[-1]), 4), str(beam_mode))
    if ck in _GAL_SYNCH_CACHE:
        return _GAL_SYNCH_CACHE[ck]
    n_sky = 320
    idx_s = np.arange(n_sky, dtype=np.float64)
    phi_fib = math.pi * (3.0 - math.sqrt(5.0))
    z_eq = 1.0 - 2.0 * (idx_s + 0.5) / n_sky
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z_eq * z_eq))
    ra_fib = idx_s * phi_fib
    sx_eq = r_xy * np.cos(ra_fib)
    sy_eq = r_xy * np.sin(ra_fib)
    sz_eq = z_eq

    r_gal = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [+0.4941094279, -0.4448296300, +0.7469822445],
        [-0.8676661490, -0.1980763734, +0.4559837762],
    ])
    gx = r_gal[0, 0] * sx_eq + r_gal[0, 1] * sy_eq + r_gal[0, 2] * sz_eq
    gy = r_gal[1, 0] * sx_eq + r_gal[1, 1] * sy_eq + r_gal[1, 2] * sz_eq
    gz = np.clip(r_gal[2, 0] * sx_eq + r_gal[2, 1] * sy_eq + r_gal[2, 2] * sz_eq, -1.0, 1.0)
    l_gal = np.arctan2(gy, gx)
    b_gal = np.arcsin(gz)
    l_vela = ((l_gal + math.radians(70.0) + math.pi) % (2.0 * math.pi)) - math.pi

    t_sky = (
        1.0
        + 2.4 * np.exp(-0.5 * (b_gal / math.radians(9.5)) ** 2) * (1.0 + 0.55 * np.cos(l_gal))
        + 5.2 * np.exp(-0.5 * ((l_gal / math.radians(18.0)) ** 2 + (b_gal / math.radians(7.5)) ** 2))
        + 2.1 * np.exp(-0.5 * (((l_gal - math.radians(80.0)) / math.radians(11.0)) ** 2 + (b_gal / math.radians(6.5)) ** 2))
        + 1.1 * np.exp(-0.5 * (((l_gal - math.radians(112.0)) / math.radians(10.0)) ** 2 + ((b_gal + math.radians(2.0)) / math.radians(6.5)) ** 2))
        + 1.4 * np.exp(-0.5 * ((l_vela / math.radians(16.0)) ** 2 + (b_gal / math.radians(7.0)) ** 2))
        + 0.7 * np.exp(-0.5 * (((l_gal - math.radians(30.0)) / math.radians(18.0)) ** 2 + ((b_gal - math.radians(28.0)) / math.radians(20.0)) ** 2))
    )

    lst_grid = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    clat = np.cos(np.radians(lats_deg))[:, None, None]
    slat = np.sin(np.radians(lats_deg))[:, None, None]
    clst = np.cos(lst_grid)[None, :, None]
    slst = np.sin(lst_grid)[None, :, None]
    cos_z = clat * (clst * sx_eq[None, None, :] + slst * sy_eq[None, None, :]) + slat * sz_eq[None, None, :]
    if beam_mode == "cosine":
        gain_sky = np.where(cos_z > 0.05, cos_z, 0.0)
    elif beam_mode == "cos2":
        gain_sky = np.where(cos_z > 0.05, cos_z * cos_z, 0.0)
    elif beam_mode in ("monopole_null", "vert_monopole"):
        sin2_z = np.maximum(0.0, 1.0 - cos_z * cos_z)
        gain_sky = np.where(cos_z > 0.05, sin2_z * cos_z, 0.0)
    else:
        gain_sky = np.where(cos_z > 0.05, cos_z * (1.35 - 0.55 * cos_z * cos_z), 0.0)
    t_ant_map = np.sum(gain_sky * t_sky[None, None, :], axis=2) / (np.sum(gain_sky, axis=2) + 1e-12)
    _GAL_SYNCH_CACHE[ck] = (lst_grid, t_ant_map)
    return lst_grid, t_ant_map


def _galactic_hi_velocity_sky_map(lats_deg: np.ndarray, v_grid_kms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute upper-hemisphere 21 cm neutral-hydrogen differential-rotation velocity profiles over a Fibonacci sphere."""
    n_sky = 240
    idx_s = np.arange(n_sky, dtype=np.float64)
    phi_fib = math.pi * (3.0 - math.sqrt(5.0))
    z_eq = 1.0 - 2.0 * (idx_s + 0.5) / n_sky
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z_eq * z_eq))
    ra_fib = idx_s * phi_fib
    sx_eq, sy_eq, sz_eq = r_xy * np.cos(ra_fib), r_xy * np.sin(ra_fib), z_eq

    r_gal = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [+0.4941094279, -0.4448296300, +0.7469822445],
        [-0.8676661490, -0.1980763734, +0.4559837762],
    ])
    gx = r_gal[0, 0] * sx_eq + r_gal[0, 1] * sy_eq + r_gal[0, 2] * sz_eq
    gy = r_gal[1, 0] * sx_eq + r_gal[1, 1] * sy_eq + r_gal[1, 2] * sz_eq
    gz = np.clip(r_gal[2, 0] * sx_eq + r_gal[2, 1] * sy_eq + r_gal[2, 2] * sz_eq, -1.0, 1.0)
    l_gal = np.arctan2(gy, gx)
    b_gal = np.arcsin(gz)
    cb, sb = np.cos(b_gal), np.abs(np.sin(b_gal))
    sl, cl = np.sin(l_gal), np.cos(l_gal)

    r0_kpc, v0_kms = 8.15, 220.0
    s_kpc = np.linspace(0.15, 22.0, 52)[None, :]
    r_proj = s_kpc * cb[:, None]
    r_gal_kpc = np.sqrt(np.maximum(0.25, r0_kpc * r0_kpc + r_proj * r_proj - 2.0 * r0_kpc * r_proj * cl[:, None]))
    hz_kpc = 0.14 * np.exp(np.maximum(0.0, r_gal_kpc - r0_kpc) / 9.5)
    n_hi = np.exp(-0.5 * ((s_kpc * sb[:, None]) / hz_kpc) ** 2) * np.exp(-np.maximum(0.0, r_gal_kpc - 4.5) / 3.8) * (1.0 - 0.65 * np.exp(-((r_gal_kpc / 2.2) ** 2)))
    v_rot = v0_kms * (1.0 - np.exp(-r_gal_kpc / 1.8))
    v_lsr = r0_kpc * (v_rot / r_gal_kpc - v0_kms / r0_kpc) * (sl * cb)[:, None]
    ds = float(s_kpc[0, 1] - s_kpc[0, 0])
    prof_sky = np.sum((n_hi[:, :, None] * ds) * np.exp(-0.5 * ((v_grid_kms[None, None, :] - v_lsr[:, :, None]) / 9.5) ** 2), axis=1)

    lst_grid = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    clat = np.cos(np.radians(lats_deg))[:, None, None]
    slat = np.sin(np.radians(lats_deg))[:, None, None]
    cos_z = clat * (np.cos(lst_grid)[None, :, None] * sx_eq[None, None, :] + np.sin(lst_grid)[None, :, None] * sy_eq[None, None, :]) + slat * sz_eq[None, None, :]
    gain_sky = np.where(cos_z > 0.08, cos_z * (1.35 - 0.55 * cos_z * cos_z), 0.0)
    gain_norm = gain_sky / (np.sum(gain_sky, axis=2, keepdims=True) + 1e-12)
    return lst_grid, np.einsum("lgs,sv->lgv", gain_norm, prof_sky)


def _score_fast_natural_sky_layers(
    iono_epochs: list[dict],
    lats_full: np.ndarray,
    lons_full: np.ndarray,
    allow_short_gal_rio: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Evaluate short-window pure-natural decametric iris, VLF tweek waveguide, wideband Dicke/riometer, and 21 cm profile layers."""
    if not iono_epochs:
        return np.zeros((len(lats_full), len(lons_full)), dtype=np.float64), []

    lats = np.linspace(-80.0, 80.0, 161)
    lons = np.linspace(-180.0, 179.0, 360)
    slat = np.sin(np.radians(lats))[:, None]
    clat = np.cos(np.radians(lats))[:, None]
    lons_r = np.radians(lons)[None, :]
    _, t_ant_map = _galactic_synchrotron_sky_map(lats)

    def _gal_at(utc_s: float) -> np.ndarray:
        gm = float(j2000_solar_gmst(utc_s)[0])
        f_idx = ((gm + lons_r[0]) % (2.0 * math.pi)) * (72.0 / (2.0 * math.pi))
        i0 = np.floor(f_idx).astype(np.int32) % 72
        i1 = (i0 + 1) % 72
        fr = (f_idx - np.floor(f_idx))[None, :]
        return (1.0 - fr) * t_ant_map[:, i0] + fr * t_ant_map[:, i1]

    def _chi_dchap(utc_s: float) -> tuple[np.ndarray, np.ndarray]:
        gm, rs, sd, *_ = j2000_solar_gmst(utc_s)
        cd = math.sqrt(max(0.0, 1.0 - float(sd) ** 2))
        cos_z = slat * float(sd) + clat * (cd * np.cos(float(gm - rs) + lons_r))
        chi = np.degrees(np.arccos(np.clip(cos_z, -1.0, 1.0)))
        cos_eff = np.maximum(0.0, np.cos(np.radians(np.minimum(110.0, chi))) + 0.107)
        d_ch = (cos_eff ** 1.3) / (1.0 + np.exp((chi - 96.14) / 1.1))
        return chi, d_ch

    _dec_muf_slots: dict[int, tuple[float, np.ndarray]] = {}
    _col_b_fn = np.arange(len(lons), dtype=np.int32)
    _dlon_r_fn = 2.0 * math.pi / float(len(lons))

    def _muf_ring_fast(utc_s: float) -> np.ndarray:
        gm_r, ra_s, s_dec, *_ = j2000_solar_gmst(utc_s)
        ph_now = float(gm_r - ra_s)
        dec_k = int(round(math.asin(float(np.clip(s_dec, -1.0, 1.0))) / 0.0012))
        if dec_k not in _dec_muf_slots:
            _dec_muf_slots[dec_k] = (ph_now, chapman_muf_grid(utc_s, lats, lons)[0])
        ph_ref, mg_ref = _dec_muf_slots[dec_k]
        sh_f = (ph_now - ph_ref) / _dlon_r_fn
        k0_f = int(math.floor(sh_f))
        fr_f = sh_f - float(k0_f)
        idx0_f = (_col_b_fn + k0_f) % len(lons)
        return (1.0 - fr_f) * mg_ref[:, idx0_f] + fr_f * mg_ref[:, (idx0_f + 1) % len(lons)]

    def _rogers_edges_cube(f_mhz_arr: np.ndarray, utc_s: float, trx_k: float = 2200.0, tau10_0: float = 1.60) -> np.ndarray:
        _, d_ch = _chi_dchap(utc_s)
        fof2 = _muf_ring_fast(utc_s) / 3.15
        tg = _gal_at(utc_s)
        t29_k = 11500.0 * tg
        beta = 2.58 - 0.08 * ((tg - 1.2) / 1.2)
        f = f_mhz_arr[:, None, None]
        iris = np.power(1.0 / (1.0 + np.power((fof2[None, :, :] / f) ** 2, 2.2)), 0.75)
        trans = iris * np.exp(-np.minimum(14.0, (tau10_0 * d_ch[None, :, :]) * ((10.0 / f) ** 2)))
        t_sky = t29_k[None, :, :] * np.power(f / 28.95, -beta[None, :, :]) * trans + 450.0 * (1.0 - trans)
        return 10.0 * np.log10(t_sky + trx_k)

    def _prior_scale_ll(y_v: np.ndarray, w_v: np.ndarray, g_cb: np.ndarray, b0: float = 1.0, sb: float = 0.35, ms2: float = 1.8) -> np.ndarray:
        w = w_v / np.mean(w_v)
        ws = float(np.sum(w))
        wc = w[:, None, None]
        yc = (y_v - float(np.sum(w * y_v) / ws))[:, None, None]
        gc = g_cb - np.sum(wc * g_cb, axis=0, keepdims=True) / ws
        gg = np.sum(wc * gc * gc, axis=0)
        yg = np.sum(wc * yc * gc, axis=0)
        lam = 2.0 / (sb * sb)
        bh = np.clip((yg + lam * b0) / (gg + lam), 0.25, 1.85)
        res = yc - bh[None, :, :] * gc
        ss = np.sum(wc * res * res, axis=0) + lam * ((bh - b0) ** 2)
        s_min = float(np.min(ss))
        return -0.5 * (ss - s_min) / max(ms2, s_min / max(1.0, float(len(y_v) - 1.5)))

    def _is_hum(f_hz: float) -> bool:
        return (min(f_hz % 50.0, 50.0 - (f_hz % 50.0)) <= 9.5) or (min(f_hz % 60.0, 60.0 - (f_hz % 60.0)) <= 9.5)

    def _huber_slope_1d(ts_v: np.ndarray, ys_v: np.ndarray) -> tuple[float, float, float]:
        tc_v = ts_v - float(np.mean(ts_v))
        x_m = np.column_stack([np.ones_like(tc_v), tc_v])
        w_v = np.ones_like(tc_v)
        b_v = np.zeros(2, dtype=np.float64)
        for _ in range(5):
            sw_v = np.sqrt(w_v)
            b_v = np.linalg.lstsq(x_m * sw_v[:, None], ys_v * sw_v, rcond=None)[0]
            r_v = ys_v - x_m @ b_v
            sc_v = 1.4826 * float(np.median(np.abs(r_v - np.median(r_v)))) + 1e-4
            u_v = np.abs(r_v) / (1.345 * sc_v)
            w_v = np.where(u_v <= 1.0, 1.0, 1.0 / u_v)
        rf_v = ys_v - x_m @ b_v
        return float(b_v[1]), 1.4826 * float(np.median(np.abs(rf_v - np.median(rf_v)))), float(np.mean(np.abs(rf_v) <= 0.40))

    def _bayes_varpro_short_ll(yv_s: np.ndarray, g_3d_s: np.ndarray, b0_s: float, sb_s: float, sig_s: float) -> np.ndarray:
        yc_s = yv_s[None, :, None] - float(np.mean(yv_s))
        gc_s = g_3d_s - np.mean(g_3d_s, axis=1, keepdims=True)
        gg_s = np.sum(gc_s * gc_s, axis=1)
        yg_s = np.sum(yc_s * gc_s, axis=1)
        lam_s = (sig_s / sb_s) ** 2
        bh_s = np.clip((yg_s + lam_s * b0_s) / (gg_s + lam_s), 0.12 * b0_s, 2.4 * b0_s)
        res_s = yc_s - bh_s[:, None, :] * gc_s
        ss_s = np.sum(res_s * res_s, axis=1) + lam_s * ((bh_s - b0_s) ** 2)
        s_min_s = float(np.min(ss_s))
        return -0.5 * (ss_s - s_min_s) / max(sig_s * sig_s, s_min_s / max(1.0, float(len(yv_s) - 1.2)))

    def _bayes_varpro_tw(yv_w: np.ndarray, g_wll: np.ndarray, b0_w: float, sb_w: float, sig_w: float) -> np.ndarray:
        yc_w = (yv_w - float(np.mean(yv_w)))[:, None, None]
        gc_w = g_wll - np.mean(g_wll, axis=0, keepdims=True)
        gg_w = np.sum(gc_w * gc_w, axis=0)
        yg_w = np.sum(yc_w * gc_w, axis=0)
        lam_w = (sig_w / sb_w) ** 2
        bh_w = np.clip((yg_w + lam_w * b0_w) / (gg_w + lam_w), 0.15 * b0_w, 2.2 * b0_w)
        res_w = yc_w - bh_w[None, :, :] * gc_w
        ss_w = np.sum(res_w * res_w, axis=0) + lam_w * ((bh_w - b0_w) ** 2)
        smin_w = float(np.min(ss_w))
        return -0.5 * (ss_w - smin_w) / max(sig_w * sig_w, smin_w / max(1.0, float(len(yv_w) - 1.2)))

    s_eps_mw = sorted([e for e in iono_epochs if "utc" in e], key=lambda x: float(x["utc"]))
    if not s_eps_mw:
        return np.zeros((len(lats_full), len(lons_full)), dtype=np.float64), []
    ts_all = np.array([float(e["utc"]) for e in s_eps_mw], dtype=np.float64)
    t0, t2, tm = float(ts_all[0]), float(ts_all[-1]), float(np.mean(ts_all))
    span_s = t2 - t0

    mw_clusters: list[list[dict]] = [[s_eps_mw[0]]]
    for ep_mw in s_eps_mw[1:]:
        u_mw = float(ep_mw["utc"])
        if (u_mw - float(mw_clusters[-1][-1]["utc"]) > 1200.0) or (u_mw - float(mw_clusters[-1][0]["utc"]) > 1800.0):
            mw_clusters.append([ep_mw])
        else:
            mw_clusters[-1].append(ep_mw)
    mw_tms = [float(np.mean([float(x["utc"]) for x in cl])) for cl in mw_clusters]

    # Joint multi-epoch (>= 1 h) rotating diurnal trajectory solver across repeated burst waves or continuous HF/VLF series
    if len(mw_clusters) >= 2 and (mw_tms[-1] - mw_tms[0]) >= 3600.0 and any("iris_bands" in e or "vlf" in e or "gal_ladder" in e for e in s_eps_mw):
        n_mw = len(mw_clusters)
        ll_coarse = np.zeros((len(lats), len(lons)), dtype=np.float64)
        layers_used: list[str] = []
        w_chis_dchs = [_chi_dchap(tw_m) for tw_m in mw_tms]
        w_snap_sc = 0.08 / math.sqrt(float(n_mw))
        dicke_by_f_mw: dict[float, list[tuple[int, float]]] = {}
        hi_25_mw: list[tuple[int, float]] = []
        hi_28_mw: list[tuple[int, float]] = []
        fc_mw: list[tuple[int, float, int]] = []
        rho_mw: list[tuple[int, float, int]] = []
        vlf_2k_mw: list[tuple[int, float]] = []
        spy_gal_mw: dict[float, list[tuple[int, float]]] = {}
        spy_rio_mw: list[tuple[int, float]] = []
        used_iris_mw, used_vlf_mw, used_gr_mw = False, False, False

        for w_i, (cl_w, tm_w, (chi_w, dch_w)) in enumerate(zip(mw_clusters, mw_tms, w_chis_dchs)):
            dk_w = 1.0 / (1.0 + np.exp(-(chi_w - 93.5) / 3.5))
            tsol_w = local_solar_hour_angle(np.array([[tm_w]], dtype=np.float64), lons[None, :])[0][None, :]
            by_fw: dict[float, list[dict]] = {}
            for ep_w in cl_w:
                for b_w in (ep_w.get("iris_bands") or []):
                    if "f_khz" in b_w and "q05_db" in b_w:
                        by_fw.setdefault(round(float(b_w["f_khz"]) / 1000.0, 2), []).append(b_w)
            if by_fw:
                fa_w = np.array(sorted(by_fw.keys()), dtype=np.float64)
                q5_w = np.array([float(np.median([float(x["q05_db"]) for x in by_fw[f]])) for f in fa_w], dtype=np.float64)
                md_w = np.array([float(np.median([float(x.get("med_db", x["q05_db"])) for x in by_fw[f]])) for f in fa_w], dtype=np.float64)
                gb_w = np.array([float(np.median([float(x.get("gauss_bins", 50)) / max(1.0, float(x.get("total_bins", 98))) for x in by_fw[f]])) for f in fa_w], dtype=np.float64)
                sp_w = md_w - q5_w
                him_w = fa_w >= 21.0
                if np.any(him_w):
                    rel_w = q5_w - float(np.median(q5_w[him_w][-2:]))
                    lom_w = (fa_w >= 3.0) & (fa_w <= 8.0)
                    hpf_w = bool(np.any(lom_w) and float(np.median(rel_w[lom_w])) < -4.0)
                    usm_w = (fa_w >= 3.0) & (~((gb_w < 0.08) & (rel_w > 20.0))) & (sp_w <= 2.2) & (~((fa_w < 15.0) & (rel_w < -3.5)))
                    mid_w = (fa_w >= 6.5) & (fa_w <= 14.0)
                    lo3_w = (fa_w >= 3.0) & (fa_w <= 5.2)
                    if np.any(mid_w) and np.any(lo3_w) and float(np.median(rel_w[mid_w])) <= 0.5 and float(np.max(rel_w[lo3_w]) - np.median(rel_w[mid_w])) >= 4.5:
                        usm_w = usm_w & (fa_w >= 5.5)
                    if (not hpf_w) and int(np.sum(usm_w)) >= 5 and float(np.max(rel_w[usm_w])) >= 2.2:
                        ll_coarse += w_snap_sc * _prior_scale_ll(q5_w[usm_w], np.clip(0.20 + gb_w[usm_w], 0.20, 1.0), _rogers_edges_cube(fa_w[usm_w], tm_w, trx_k=2200.0), b0=1.0, sb=0.35, ms2=2.0)
                        used_iris_mw = True
                    if 28.95 in by_fw:
                        i28_w = int(np.where(fa_w == 28.95)[0][0])
                        if sp_w[i28_w] <= 2.0:
                            hi_28_mw.append((w_i, float(q5_w[i28_w])))
                    rf_w = 25.61 if 25.61 in by_fw else (28.95 if 28.95 in by_fw else None)
                    if rf_w is not None:
                        ri_w = int(np.where(fa_w == rf_w)[0][0])
                        if sp_w[ri_w] <= 2.2:
                            hi_25_mw.append((w_i, float(q5_w[ri_w])))
                            for idx_fw, fv_w in enumerate(fa_w):
                                if 4.5 <= fv_w <= 21.6 and sp_w[idx_fw] <= 2.4:
                                    dicke_by_f_mw.setdefault(float(fv_w), []).append((w_i, float(q5_w[idx_fw] - q5_w[ri_w])))

            vlfs_w = [ep_w.get("vlf") or ep_w.get("vlf_tweek") for ep_w in cl_w if isinstance(ep_w.get("vlf") or ep_w.get("vlf_tweek"), dict)]
            if vlfs_w:
                tws_w = [t for v in vlfs_w for t in (v.get("tweeks") or []) if isinstance(t, dict) and "fc1_hz" in t and not _is_hum(float(t["fc1_hz"]))]
                stk_w = sum(int(v.get("strokes", 0)) for v in vlfs_w)
                htw_w = any("tweeks" in v for v in vlfs_w)
                rv_w = min(1.0, float(len(tws_w)) / max(1.0, float(stk_w))) if htw_w else 1.0
                mtw_w = 3 if (len(vlfs_w) >= 10 and rv_w < 0.10) else 2
                if len(tws_w) >= mtw_w:
                    fcv_w = float(np.median([float(t["fc1_hz"]) for t in tws_w]))
                    fc_mw.append((w_i, fcv_w, len(tws_w)))
                    fcp_w = (1.0 - dk_w) * (1960.0 + 150.0 * np.minimum(1.0, dch_w)) + dk_w * 1855.0
                    llt_w = -0.5 * ((fcv_w - fcp_w) / max(56.0, 125.0 / math.sqrt(min(30.0, float(len(tws_w)))))) ** 2
                    ll_coarse += w_snap_sc * 0.70 * (llt_w - float(np.max(llt_w)))
                    used_vlf_mw = True
                if htw_w and stk_w >= 6:
                    rho_mw.append((w_i, rv_w, stk_w))
                    rhp_w = 0.13 + 0.53 / (1.0 + np.exp(-(chi_w - 94.5) / 11.0))
                    llr_w = -0.5 * ((rv_w - rhp_w) / max(0.18, 0.48 / math.sqrt(min(35.0, float(stk_w))))) ** 2
                    ll_coarse += w_snap_sc * 0.35 * (llr_w - float(np.max(llr_w)))
                    used_vlf_mw = True
                sfs_w = [np.asarray(v["sferic_250hz_db"], dtype=np.float64) - np.asarray(v["bg_250hz_db"], dtype=np.float64) for v in vlfs_w if len(v.get("bg_250hz_db", [])) == 32 and len(v.get("sferic_250hz_db", [])) == 32]
                bgs_w = [np.asarray(v["bg_250hz_db"], dtype=np.float64) for v in vlfs_w if len(v.get("bg_250hz_db", [])) == 32]
                if bgs_w:
                    bgm_w = np.median(bgs_w, axis=0)
                    vlf_2k_mw.append((w_i, float(np.mean(bgm_w[3:10]) - np.mean(bgm_w[24:30]))))
                if sfs_w and float(np.mean(np.median(sfs_w, axis=0)[8:28])) >= 1.5:
                    ex_w = np.median(sfs_w, axis=0)
                    tlo_w = float(np.mean(ex_w[4:10]) - np.mean(ex_w[22:30]))
                    lltl_w = -0.5 * ((tlo_w - (0.25 + 0.55 * np.cos(tsol_w - (16.2 / 12.0) * math.pi))) / 1.15) ** 2
                    ll_coarse += w_snap_sc * 0.45 * (lltl_w - float(np.max(lltl_w)))
                    used_vlf_mw = True

            lads_w = [ep_w for ep_w in cl_w if isinstance(ep_w.get("gal_ladder"), list) and len(ep_w["gal_ladder"]) >= 3]
            if lads_w:
                bmap_w: dict[float, list[float]] = {}
                rbr_w: list[float] = []
                for ep_w in lads_w:
                    for bw_l in ep_w["gal_ladder"]:
                        if "f_mhz" in bw_l and "gauss_floor_db" in bw_l:
                            bmap_w.setdefault(round(float(bw_l["f_mhz"]), 2), []).append(float(bw_l["gauss_floor_db"]))
                    if "ref_bracket_db" in ep_w:
                        rbr_w.append(float(ep_w["ref_bracket_db"]))
                ref_mw_v = float(np.median(rbr_w)) if rbr_w else (float(np.median(bmap_w[446.5])) if 446.5 in bmap_w else None)
                if ref_mw_v is not None:
                    for fk_s, alp_s in ((49.0, 0.75), (73.8, 0.80), (151.5, 0.90)):
                        if fk_s in bmap_w:
                            spy_gal_mw.setdefault(fk_s, []).append((w_i, float(np.median(bmap_w[fk_s])) - alp_s * ref_mw_v))
                rlo_s = bmap_w.get(28.4, bmap_w.get(28.95))
                rhi_s = bmap_w.get(31.3, bmap_w.get(35.5))
                if rlo_s and rhi_s:
                    spy_rio_mw.append((w_i, float(np.median(rhi_s)) - float(np.median(rlo_s))))

        min_w_occ = max(2, n_mw - max(1, n_mw // 4))
        ref_cubes_mw = {w_i: _rogers_edges_cube(np.array([25.61], dtype=np.float64), mw_tms[w_i])[0] for w_i in range(n_mw)}
        valid_fb_mw = [(fm_v, pts) for fm_v, pts in sorted(dicke_by_f_mw.items()) if len(pts) >= min_w_occ and 0.15 <= float(np.ptp([p[1] for p in pts])) <= 18.0]
        if valid_fb_mw:
            wt_bm = 1.40 / math.sqrt(float(len(valid_fb_mw)))
            for fm_v, pts in valid_fb_mw:
                ws_f = [p[0] for p in pts]
                ys_f = np.array([p[1] for p in pts], dtype=np.float64)
                gs_f = np.stack([_rogers_edges_cube(np.array([fm_v], dtype=np.float64), mw_tms[wi])[0] - ref_cubes_mw[wi] for wi in ws_f], axis=0)
                ll_coarse += wt_bm * _bayes_varpro_tw(ys_f, gs_f, b0_w=0.70, sb_w=0.45, sig_w=0.65)
            used_iris_mw = True

        if len(vlf_2k_mw) >= min_w_occ:
            ws_v2 = [p[0] for p in vlf_2k_mw]
            yv_v2 = np.array([p[1] for p in vlf_2k_mw], dtype=np.float64)
            if 0.30 <= float(np.ptp(yv_v2)) <= 12.0:
                g_v2 = np.stack([1.0 / (1.0 + np.exp(-(w_chis_dchs[wi][0] - 92.0) / 8.0)) for wi in ws_v2], axis=0)
                ll_coarse += 0.85 * _bayes_varpro_tw(yv_v2, g_v2, b0_w=2.2, sb_w=1.4, sig_w=0.45)
                used_vlf_mw = True
        if len(fc_mw) >= 3:
            ws_fc = [p[0] for p in fc_mw]
            yv_fc = np.array([p[1] for p in fc_mw], dtype=np.float64)
            g_fc = np.stack([
                (1.0 - 1.0 / (1.0 + np.exp(-(w_chis_dchs[wi][0] - 93.5) / 3.5))) * (1960.0 + 150.0 * np.minimum(1.0, w_chis_dchs[wi][1]))
                + (1.0 / (1.0 + np.exp(-(w_chis_dchs[wi][0] - 93.5) / 3.5))) * 1855.0
                for wi in ws_fc
            ], axis=0)
            ll_coarse += 0.55 * _bayes_varpro_tw(yv_fc / 100.0, g_fc / 100.0, b0_w=0.85, sb_w=0.45, sig_w=0.55)
            used_vlf_mw = True
        if len(rho_mw) >= min_w_occ:
            ws_rh = [p[0] for p in rho_mw]
            yv_rh = np.array([p[1] for p in rho_mw], dtype=np.float64)
            g_rh = np.stack([0.13 + 0.53 / (1.0 + np.exp(-(w_chis_dchs[wi][0] - 94.5) / 11.0)) for wi in ws_rh], axis=0)
            ll_coarse += 0.85 * _bayes_varpro_tw(yv_rh, g_rh, b0_w=0.65, sb_w=0.40, sig_w=0.09)
            if len(rho_mw) >= 3 and all(p[1] <= 0.08 and p[2] >= 30 for p in rho_mw):
                max_chi_all = np.max(np.stack([w_chis_dchs[wi][0] for wi in ws_rh], axis=0), axis=0)
                ll_sun9 = -0.5 * (np.maximum(0.0, max_chi_all - 95.0) / 10.0) ** 2
                ll_coarse += 1.50 * (ll_sun9 - float(np.max(ll_sun9)))
            used_vlf_mw = True

        for f_hi_m, ser_hi in ((25.61, hi_25_mw), (28.95, hi_28_mw)):
            if len(ser_hi) >= min_w_occ:
                ws_h = [p[0] for p in ser_hi]
                yv_h = np.array([p[1] for p in ser_hi], dtype=np.float64)
                if 0.18 <= float(np.ptp(yv_h)) <= 2.80:
                    g_h = np.stack([_rogers_edges_cube(np.array([f_hi_m], dtype=np.float64), mw_tms[wi])[0] for wi in ws_h], axis=0)
                    ll_coarse += 1.10 * _bayes_varpro_tw(yv_h, g_h, b0_w=0.75, sb_w=0.45, sig_w=0.22)
                    used_iris_mw = True

        for fk_sg, b0_sg, sb_sg in ((49.0, 0.85, 0.45), (73.8, 0.70, 0.40), (151.5, 0.25, 0.18)):
            pts_sg = spy_gal_mw.get(fk_sg, [])
            if len(pts_sg) >= min_w_occ:
                ws_sg = [p[0] for p in pts_sg]
                yv_sg = np.array([p[1] for p in pts_sg], dtype=np.float64)
                g_sg = np.stack([(np.log1p(0.85 * _gal_at(mw_tms[wi])) if fk_sg < 100.0 else _gal_at(mw_tms[wi])) for wi in ws_sg], axis=0)
                ll_coarse += _bayes_varpro_tw(yv_sg, g_sg, b0_w=b0_sg, sb_w=sb_sg, sig_w=0.20)
                used_gr_mw = True
        if len(spy_rio_mw) >= min_w_occ:
            ws_sr = [p[0] for p in spy_rio_mw]
            yv_sr = np.array([p[1] for p in spy_rio_mw], dtype=np.float64)
            g_sr = np.stack([w_chis_dchs[wi][1] for wi in ws_sr], axis=0)
            ll_coarse += 0.85 * _bayes_varpro_tw(yv_sr, g_sr, b0_w=1.40, sb_w=0.85, sig_w=0.20)
            used_gr_mw = True

        if used_iris_mw:
            layers_used.append("natural_decametric_iris_cna")
        if used_vlf_mw:
            layers_used.append("natural_vlf_tweek_waveguide")
        if used_gr_mw:
            layers_used.append("natural_short_galactic_riometer")
        if layers_used:
            layers_used.append("natural_diurnal_sky_trajectory")
        else:
            return np.zeros((len(lats_full), len(lons_full)), dtype=np.float64), []
        ll_lat_i = np.empty((len(lats_full), len(lons)), dtype=np.float64)
        for j_c in range(len(lons)):
            ll_lat_i[:, j_c] = np.interp(lats_full, lats, ll_coarse[:, j_c])
        lons_ex = np.append(lons, 180.0)
        ll_ex = np.column_stack([ll_lat_i, ll_lat_i[:, 0]])
        ll_f = np.empty((len(lats_full), len(lons_full)), dtype=np.float64)
        for i_r in range(len(lats_full)):
            ll_f[i_r] = np.interp(lons_full, lons_ex, ll_ex[i_r])
        return ll_f - float(np.max(ll_f)), layers_used
    chi0_g, _ = _chi_dchap(t0)
    chi2_g, _ = _chi_dchap(t2)
    chi_m, dch_m = _chi_dchap(tm)
    dchi_span = chi2_g - chi0_g
    dark_w = 1.0 / (1.0 + np.exp(-(chi_m - 93.5) / 3.5))
    m2_dw = 1.0 / (1.0 + np.exp(-(chi_m - 84.5) / 3.0))
    tau_sol = local_solar_hour_angle(np.array([[tm]], dtype=np.float64), lons[None, :])[0][None, :]

    ll_coarse = np.zeros((len(lats), len(lons)), dtype=np.float64)
    layers_used: list[str] = []

    # Layer FN1: Decametric Rogers-EDGES cosmic-iris + sunlit D-region absorption profile and 10-minute differential drift
    by_f: dict[float, list[dict]] = {}
    for ep in iono_epochs:
        for b in (ep.get("iris_bands") or []):
            if "f_khz" in b and "q05_db" in b:
                by_f.setdefault(round(float(b["f_khz"]) / 1000.0, 3), []).append(b)
    if by_f:
        f_all = np.array(sorted(by_f.keys()), dtype=np.float64)
        q5_b = np.array([float(np.median([float(x["q05_db"]) for x in by_f[f]])) for f in f_all], dtype=np.float64)
        md_b = np.array([float(np.median([float(x.get("med_db", x["q05_db"])) for x in by_f[f]])) for f in f_all], dtype=np.float64)
        gb_b = np.array([float(np.median([float(x.get("gauss_bins", 50)) / max(1.0, float(x.get("total_bins", 98))) for x in by_f[f]])) for f in f_all], dtype=np.float64)
        spr_b = md_b - q5_b
        hi_m = f_all >= 21.0
        used_iris = False
        has_sky_spec = False
        if np.any(hi_m):
            hi_ref = float(np.median(q5_b[hi_m][-2:]))
            rel_b = q5_b - hi_ref
            low_m = (f_all >= 3.0) & (f_all <= 8.0)
            hpf_act = bool(np.any(low_m) and float(np.median(rel_b[low_m])) < -4.0)
            blanketed = (gb_b < 0.08) & (rel_b > 20.0)
            use_m = (f_all >= 3.0) & (~blanketed) & (spr_b <= 2.2) & (~((f_all < 15.0) & (rel_b < -3.5)))
            mid_m = (f_all >= 6.5) & (f_all <= 14.0)
            lo3_m = (f_all >= 3.0) & (f_all <= 5.2)
            if np.any(mid_m) and np.any(lo3_m) and float(np.median(rel_b[mid_m])) <= 0.5 and float(np.max(rel_b[lo3_m]) - np.median(rel_b[mid_m])) >= 4.5:
                use_m = use_m & (f_all >= 5.5)
            if (not hpf_act) and int(np.sum(use_m)) >= 5 and float(np.max(rel_b[use_m])) >= 2.2:
                f_u = f_all[use_m]
                wt_u = np.clip(0.20 + gb_b[use_m], 0.20, 1.0)
                ll_coarse += _prior_scale_ll(q5_b[use_m], wt_u, _rogers_edges_cube(f_u, tm, trx_k=2200.0), b0=1.0, sb=0.35, ms2=2.0)
                used_iris = True
                has_sky_spec = True

            if (not hpf_act) and len(iono_epochs) >= 3 and span_s >= 90.0:
                ref_f_d = 25.61 if 25.61 in by_f else (28.95 if 28.95 in by_f else None)
                if ref_f_d is not None:
                    sr_onset_hit = False
                    if len(iono_epochs) >= 6 and span_s >= 180.0:
                        r25_q = {
                            round(float(ep["utc"]), 1): float(b["q05_db"])
                            for ep in iono_epochs for b in (ep.get("iris_bands") or [])
                            if round(float(b["f_khz"]) / 1000.0, 3) == ref_f_d
                            and (float(b.get("med_db", b["q05_db"])) - float(b["q05_db"])) <= 2.2
                        }
                        sls_sr: dict[float, float] = {}
                        for fm_s in f_all:
                            if not (4.5 <= fm_s <= 14.0):
                                continue
                            pts_s = [
                                (float(ep["utc"]), float(b["q05_db"]) - r25_q[round(float(ep["utc"]), 1)])
                                for ep in iono_epochs for b in (ep.get("iris_bands") or [])
                                if round(float(b["f_khz"]) / 1000.0, 3) == fm_s and round(float(ep["utc"]), 1) in r25_q
                                and (float(b.get("med_db", b["q05_db"])) - float(b["q05_db"])) <= 2.2
                            ]
                            if len(pts_s) >= 6 and (pts_s[-1][0] - pts_s[0][0]) >= 150.0:
                                sl_s = _huber_slope_1d(np.array([p[0] for p in pts_s], dtype=np.float64), np.array([p[1] for p in pts_s], dtype=np.float64))[0]
                                sls_sr[round(float(fm_s), 2)] = sl_s * span_s
                        if 10.02 in sls_sr and 13.38 in sls_sr and sls_sr[10.02] <= -1.6 and sls_sr[13.38] <= -1.6 and sls_sr.get(4.99, -3.0) <= -2.6:
                            ll_sr = -0.5 * ((chi_m - 90.0) / 6.5) ** 2 + np.where(dchi_span < -0.15, 0.0, -3.5)
                            ll_coarse += ll_sr - float(np.max(ll_sr))
                            sr_onset_hit = True
                            used_iris = True

                    if not sr_onset_hit:
                        ref_map_d = {
                            round(float(ep["utc"]), 1): float(b["gauss_floor_db"])
                            for ep in iono_epochs for b in (ep.get("iris_bands") or [])
                            if round(float(b["f_khz"]) / 1000.0, 3) == ref_f_d
                            and (float(b.get("gauss_bins", 50)) / max(1.0, float(b.get("total_bins", 98)))) >= 0.18
                            and (float(b.get("med_db", b["q05_db"])) - float(b["q05_db"])) <= 1.65
                        }
                        d_map_f: dict[float, float] = {}
                        for fm_c in f_all:
                            if not (3.0 <= fm_c <= 18.0):
                                continue
                            pts_c = [
                                (float(ep["utc"]), float(b["gauss_floor_db"]) - ref_map_d[round(float(ep["utc"]), 1)])
                                for ep in iono_epochs for b in (ep.get("iris_bands") or [])
                                if round(float(b["f_khz"]) / 1000.0, 3) == fm_c and round(float(ep["utc"]), 1) in ref_map_d
                                and (float(b.get("gauss_bins", 50)) / max(1.0, float(b.get("total_bins", 98)))) >= 0.18
                                and (float(b.get("med_db", b["q05_db"])) - float(b["q05_db"])) <= 1.65
                            ]
                            if len(pts_c) >= 3 and (pts_c[-1][0] - pts_c[0][0]) >= 80.0:
                                diffs_c = np.diff([p[1] for p in pts_c])
                                if np.all(np.abs(diffs_c) <= 1.0) and float(pts_c[-1][1] - pts_c[0][1]) * float(np.median(diffs_c)) >= -0.05:
                                    tu_c = np.array([p[0] for p in pts_c], dtype=np.float64)
                                    yv_c = np.array([p[1] for p in pts_c], dtype=np.float64)
                                    sl_c = (_huber_slope_1d(tu_c, yv_c)[0] if len(pts_c) >= 5 else float(np.polyfit(tu_c - tu_c[0], yv_c, 1)[0])) * span_s
                                    if abs(sl_c) <= 1.6:
                                        d_map_f[float(fm_c)] = sl_c
                        if len(iono_epochs) >= 12 and span_s >= 360.0 and has_sky_spec:
                            r25_10 = {
                                round(float(ep["utc"]), 1): float(b["q05_db"])
                                for ep in iono_epochs for b in (ep.get("iris_bands") or [])
                                if round(float(b["f_khz"]) / 1000.0, 3) == ref_f_d
                                and (float(b.get("med_db", b["q05_db"])) - float(b["q05_db"])) <= 2.2
                            }
                            for idx_fc, fm_c in enumerate(f_all):
                                if float(fm_c) in d_map_f or not (3.0 <= fm_c <= 18.0) or spr_b[idx_fc] > 2.0:
                                    continue
                                pts_q = [
                                    (float(ep["utc"]), float(b["q05_db"]) - r25_10[round(float(ep["utc"]), 1)])
                                    for ep in iono_epochs for b in (ep.get("iris_bands") or [])
                                    if round(float(b["f_khz"]) / 1000.0, 3) == fm_c and round(float(ep["utc"]), 1) in r25_10
                                    and (float(b.get("med_db", b["q05_db"])) - float(b["q05_db"])) <= 2.2
                                ]
                                if len(pts_q) >= 6 and (pts_q[-1][0] - pts_q[0][0]) >= 300.0:
                                    sl_q, mad_q, inl_q = _huber_slope_1d(np.array([p[0] for p in pts_q], dtype=np.float64), np.array([p[1] for p in pts_q], dtype=np.float64))
                                    dy_q = sl_q * span_s
                                    if mad_q <= 0.15 and inl_q >= 0.76 and abs(dy_q) <= 1.4:
                                        d_map_f[float(fm_c)] = dy_q
                        if len(d_map_f) >= 2:
                            fd_a = np.array(sorted(d_map_f.keys()), dtype=np.float64)
                            dy_a = np.array([d_map_f[k] for k in fd_a], dtype=np.float64)
                            p0 = _rogers_edges_cube(np.append(fd_a, ref_f_d), t0)
                            p2 = _rogers_edges_cube(np.append(fd_a, ref_f_d), t2)
                            dp = (p2[:-1] - p2[-1:]) - (p0[:-1] - p0[-1:])
                            ss_d = np.sum(((dy_a[:, None, None] - dp) / (0.28 if span_s >= 360.0 else 0.30)) ** 2, axis=0)
                            ll_coarse += (0.80 if span_s >= 360.0 else 1.0) * (-0.5 * (ss_d - float(np.min(ss_d))))
                            used_iris = True

        cl_hi = [
            float(b["sferic_clicks_hz"])
            for ep in iono_epochs for b in (ep.get("iris_bands") or [])
            if float(b.get("f_khz", 0.0)) >= 16000.0 and "sferic_clicks_hz" in b and float(b["sferic_clicks_hz"]) <= 8.0
        ]
        if cl_hi:
            rate_hi = min(2.5, float(np.mean(cl_hi)))
            ll_ch = -0.5 * ((rate_hi - (0.18 + 0.55 * (1.0 - np.minimum(1.0, dch_m)))) / 0.75) ** 2
            ll_coarse += 0.25 * (ll_ch - float(np.max(ll_ch)))
            used_iris = True
        if used_iris:
            layers_used.append("natural_decametric_iris_cna")

    # Layer FN2: Hum-excised VLF dispersive tweek cutoff fc1_hz, m=2 survival, 10-minute split-half conversion drift, and convective tilt
    vlfs = [ep.get("vlf") or ep.get("vlf_tweek") for ep in iono_epochs if isinstance(ep.get("vlf") or ep.get("vlf_tweek"), dict)]
    if vlfs and span_s < 14400.0:
        used_vlf = False
        tws = [t for v in vlfs for t in (v.get("tweeks") or []) if isinstance(t, dict) and "fc1_hz" in t and not _is_hum(float(t["fc1_hz"]))]
        if not tws:
            for v in vlfs:
                if "fc1_hz" in v and int(v.get("strokes", 3)) >= 3 and 1715.0 <= float(v["fc1_hz"]) <= 2160.0 and not _is_hum(float(v["fc1_hz"])):
                    tws.append({"fc1_hz": float(v["fc1_hz"]), "z": 4.0})
        tot_strk = sum(int(v.get("strokes", 0)) for v in vlfs)
        has_tw_k = any("tweeks" in v for v in vlfs)
        rho_obs_v = min(1.0, float(len(tws)) / max(1.0, float(tot_strk))) if has_tw_k else 1.0
        min_tw_fc = 3 if (len(vlfs) >= 10 and rho_obs_v < 0.10) else 2
        if len(tws) >= min_tw_fc or (len(tws) == 1 and len(vlfs) == 1):
            fc_obs = float(np.median([float(t["fc1_hz"]) for t in tws]))
            fc_pred = (1.0 - dark_w) * (1960.0 + 150.0 * np.minimum(1.0, dch_m)) + dark_w * 1855.0
            sig_fc = max(56.0, 125.0 / math.sqrt(min(30.0, float(len(tws)))))
            ll_tw = -0.5 * ((fc_obs - fc_pred) / sig_fc) ** 2
            ll_coarse += 0.70 * (ll_tw - float(np.max(ll_tw)))
            used_vlf = True

        if has_tw_k and tot_strk >= 4:
            rho_obs = rho_obs_v
            rho_pred = 0.13 + 0.53 / (1.0 + np.exp(-(chi_m - 94.5) / 11.0))
            sig_rho = max(0.18, 0.48 / math.sqrt(min(35.0, float(tot_strk))))
            ll_rh = -0.5 * ((rho_obs - rho_pred) / sig_rho) ** 2
            ll_coarse += 0.30 * (ll_rh - float(np.max(ll_rh)))
            used_vlf = True

        if len(tws) >= 10 and ("m2" in tws[0] or any("m2_tweeks" in v for v in vlfs)):
            if "m2" in tws[0]:
                m2_frac = float(sum(1 for t in tws if t.get("m2"))) / float(len(tws))
            else:
                raw_tw = max(1, sum(len(v.get("tweeks") or []) for v in vlfs))
                m2_frac = min(1.0, float(sum(int(v.get("m2_tweeks", 0)) for v in vlfs)) / float(raw_tw))
            m2_pred = 0.34 + 0.42 * m2_dw
            sig_m2 = max(0.13, 0.34 / math.sqrt(min(30.0, float(len(tws)))))
            ll_m2 = -0.5 * ((m2_frac - m2_pred) / sig_m2) ** 2
            ll_coarse += 0.10 * (ll_m2 - float(np.max(ll_m2)))
            used_vlf = True

        if len(vlfs) >= 14 and span_s >= 420.0:
            hf_idx = len(vlfs) // 2
            tw_a = [t for v in vlfs[:hf_idx] for t in (v.get("tweeks") or []) if isinstance(t, dict) and "fc1_hz" in t and not _is_hum(float(t["fc1_hz"]))]
            tw_b = [t for v in vlfs[hf_idx:] for t in (v.get("tweeks") or []) if isinstance(t, dict) and "fc1_hz" in t and not _is_hum(float(t["fc1_hz"]))]
            st_a = sum(int(v.get("strokes", 0)) for v in vlfs[:hf_idx])
            st_b = sum(int(v.get("strokes", 0)) for v in vlfs[hf_idx:])
            if st_a >= 20 and st_b >= 20:
                drho_obs = min(1.0, float(len(tw_b)) / float(st_b)) - min(1.0, float(len(tw_a)) / float(st_a))
                rho0_g = 0.13 + 0.53 / (1.0 + np.exp(-(chi0_g - 94.5) / 11.0))
                rho2_g = 0.13 + 0.53 / (1.0 + np.exp(-(chi2_g - 94.5) / 11.0))
                ll_dr = -0.5 * ((drho_obs - 0.5 * (rho2_g - rho0_g)) / 0.12) ** 2
                ll_coarse += 0.35 * (ll_dr - float(np.max(ll_dr)))
                used_vlf = True

        sfs32 = [np.asarray(v["sferic_250hz_db"], dtype=np.float64) - np.asarray(v["bg_250hz_db"], dtype=np.float64) for v in vlfs if len(v.get("bg_250hz_db", [])) == 32 and len(v.get("sferic_250hz_db", [])) == 32]
        sfs16 = [np.asarray(v["sferic_500hz_db"], dtype=np.float64) - np.asarray(v["bg_500hz_db"], dtype=np.float64) for v in vlfs if len(v.get("bg_500hz_db", [])) == 16 and len(v.get("sferic_500hz_db", [])) == 16]
        if sfs32:
            ex32 = np.median(sfs32, axis=0)
            if float(np.mean(ex32[8:28])) >= 1.5:
                tilt_o = float(np.mean(ex32[4:10]) - np.mean(ex32[22:30]))
                ll_tl = -0.5 * ((tilt_o - (0.25 + 0.55 * np.cos(tau_sol - (16.2 / 12.0) * math.pi))) / 1.15) ** 2
                ll_coarse += 0.45 * (ll_tl - float(np.max(ll_tl)))
                used_vlf = True
        elif sfs16:
            ex16 = np.median(sfs16, axis=0)
            if float(np.mean(ex16[4:14])) >= 1.5:
                tilt_o = float(np.mean(ex16[2:5]) - np.mean(ex16[11:15]))
                ll_tl = -0.5 * ((tilt_o - (0.25 + 0.55 * np.cos(tau_sol - (16.2 / 12.0) * math.pi))) / 1.15) ** 2
                ll_coarse += 0.45 * (ll_tl - float(np.max(ll_tl)))
                used_vlf = True
        if used_vlf:
            layers_used.append("natural_vlf_tweek_waveguide")

    # Layer FN3: Short-window (< 45 min) wideband VHF/UHF Galactic continuum & fixed-pair D-region riometer Bayesian VarPro drift
    lads = [ep["gal_ladder"] for ep in iono_epochs if isinstance(ep.get("gal_ladder"), list) and len(ep["gal_ladder"]) >= 3]
    used_short_gr = False
    if lads:
        f_map_l: dict[float, list[float]] = {}
        gb_map_l: dict[float, list[int]] = {}
        for ld in lads:
            for b in ld:
                if "f_mhz" in b and "gauss_floor_db" in b:
                    fm_lv = float(b["f_mhz"])
                    f_map_l.setdefault(fm_lv, []).append(float(b["gauss_floor_db"]))
                    gb_map_l.setdefault(fm_lv, []).append(int(b.get("gauss_bins", 50)))
        if len(f_map_l) >= 3:
            f_l = np.array(sorted(f_map_l.keys()), dtype=np.float64)
            y_l = np.array([float(np.median(f_map_l[f])) for f in f_l], dtype=np.float64)
            gb_l = np.array([float(np.median(gb_map_l[f])) for f in f_l], dtype=np.float64)
            # Fit static spectral shape only on single-octave HF ladders (<= 40 MHz) or calibrated multi-octave front-ends lacking VHF HPF roll-off
            hf_only_l = float(f_l[-1]) <= 40.0 and float(np.max(y_l) - y_l[-1]) >= 2.2
            vhf_powerlaw_l = (
                float(f_l[-1]) > 100.0
                and float(np.median(gb_l)) >= 25.0
                and float(y_l[0] - y_l[-1]) >= 4.5
                and bool(np.all(np.diff(y_l[f_l >= 28.0]) <= 1.2))
            )
            if hf_only_l or vhf_powerlaw_l:
                ll_coarse += _prior_scale_ll(y_l, np.ones_like(f_l), _rogers_edges_cube(f_l, tm, trx_k=350.0), b0=0.8, sb=0.45, ms2=0.8)
                used_short_gr = True

    if allow_short_gal_rio and span_s >= 60.0 and span_s < 2700.0:
        use_bayes_vp = span_s <= 1350.0
        # Filter cold-startup or preemption reference jumps (> 0.60 dB from window median)
        clean_gr_eps = list(iono_epochs)
        ref446_vals = [
            float(ep["galactic_dicke"]["fl_446_db"]) if (isinstance(ep.get("galactic_dicke"), dict) and "fl_446_db" in ep["galactic_dicke"])
            else float(ep["ref_bracket_db"])
            for ep in clean_gr_eps
            if (isinstance(ep.get("galactic_dicke"), dict) and "fl_446_db" in ep["galactic_dicke"]) or ("ref_bracket_db" in ep)
        ]
        if len(ref446_vals) >= 3:
            med_r446 = float(np.median(ref446_vals))
            filt_gr = [
                ep for ep in clean_gr_eps
                if abs(
                    (float(ep["galactic_dicke"]["fl_446_db"]) if (isinstance(ep.get("galactic_dicke"), dict) and "fl_446_db" in ep["galactic_dicke"]) else float(ep.get("ref_bracket_db", med_r446)))
                    - med_r446
                ) <= 0.60
            ]
            if len(filt_gr) >= 2:
                clean_gr_eps = filt_gr

        for fl_k, diff_k, fm_l, alpha_r, b0_p, sb_p, sig_y in (
            ("fl_49_db", "diff_db", 49.0, 0.75, 0.75, 0.40, 0.18),
            ("fl_74_db", "diff_74_db", 73.8, 0.80, 0.65, 0.35, 0.18),
            ("fl_151_db", "diff_151_db", 151.5, 0.90, 0.25, 0.18, 0.16),
            ("fl_408_db", "diff_408_db", 408.0, 0.95, 0.08, 0.08, 0.16),
        ):
            pts_g: list[tuple[float, float]] = []
            for ep in clean_gr_eps:
                gd = ep.get("galactic_dicke")
                if isinstance(gd, dict):
                    if int(gd.get(f"{fl_k}_gauss_bins", 700)) < 200:
                        continue
                    if use_bayes_vp and fl_k in gd and "fl_446_db" in gd:
                        pts_g.append((float(ep["utc"]), float(gd[fl_k]) - alpha_r * float(gd["fl_446_db"])))
                    elif diff_k in gd:
                        pts_g.append((float(ep["utc"]), float(gd[diff_k])))
                elif isinstance(ep.get("gal_ladder"), list):
                    bm_l = {
                        round(float(b["f_mhz"]), 1): (float(b["gauss_floor_db"]), int(b.get("gauss_bins", 50)))
                        for b in ep["gal_ladder"] if "f_mhz" in b and "gauss_floor_db" in b
                    }
                    ref_tup = bm_l.get(446.5)
                    ref_v = float(ep["ref_bracket_db"]) if "ref_bracket_db" in ep else (ref_tup[0] if ref_tup is not None else None)
                    rv_ok = ref_v is not None
                    if fm_l in bm_l and rv_ok and (float(ep.get("ref_mhz", 446.5)) >= 400.0 or 446.5 in bm_l):
                        pts_g.append((float(ep["utc"]), bm_l[fm_l][0] - (alpha_r if use_bayes_vp else 1.0) * ref_v))
            if len(pts_g) >= 2:
                tu_g = np.array([p[0] for p in pts_g], dtype=np.float64)
                yv_g = np.array([p[1] for p in pts_g], dtype=np.float64)
                gmst_sl = np.array([float(j2000_solar_gmst(t)[0]) % (2.0 * math.pi) for t in tu_g], dtype=np.float64)
                f_idx = ((gmst_sl[:, None] + lons_r) % (2.0 * math.pi)) * (72.0 / (2.0 * math.pi))
                i0_g = np.floor(f_idx).astype(np.int32) % 72
                i1_g = (i0_g + 1) % 72
                fr_g = f_idx - np.floor(f_idx)
                low_v = fm_l < 100.0
                if use_bayes_vp:
                    if fm_l > 200.0:
                        continue
                    if len(yv_g) >= 6:
                        sl_h, mad_h, _ = _huber_slope_1d(tu_g, yv_g)
                        if mad_h > 0.45:
                            continue
                        y_fit = float(np.median(yv_g)) + sl_h * (tu_g - float(np.mean(tu_g)))
                        yv_g = np.clip(yv_g, y_fit - 2.5 * max(0.05, mad_h), y_fit + 2.5 * max(0.05, mad_h))
                    g_raw = (1.0 - fr_g)[None, :, :] * t_ant_map[:, i0_g] + fr_g[None, :, :] * t_ant_map[:, i1_g]
                    ll_coarse += _bayes_varpro_short_ll(yv_g, (np.log1p(0.85 * g_raw) if low_v else g_raw), b0_s=b0_p, sb_s=sb_p, sig_s=sig_y)
                else:
                    ll_coarse += _varpro_2d_surface_ll(
                        yv_g,
                        lambda r0, r1, _lv=low_v, _i0=i0_g, _i1=i1_g, _fr=fr_g: (
                            np.log1p(0.85 * ((1.0 - _fr)[None, :, :] * t_ant_map[r0:r1][:, _i0] + _fr[None, :, :] * t_ant_map[r0:r1][:, _i1]))
                            if _lv else ((1.0 - _fr)[None, :, :] * t_ant_map[r0:r1][:, _i0] + _fr[None, :, :] * t_ant_map[r0:r1][:, _i1])
                        ),
                        len(lats), len(lons), min_sig2=0.04, weight=(0.8 if low_v else 0.4), ridge_lam=0.02, max_b=3.5,
                    )
                used_short_gr = True

        # Fixed-pair riometer series avoids 5 dB step jumps when 35.5 MHz switches fallback reference to 31.3 MHz
        rios_31: list[tuple[float, float]] = []
        rios_35: list[tuple[float, float]] = []
        for ep in clean_gr_eps:
            src_b = ep.get("bands") or ep.get("gal_ladder") or []
            min_gb = 350 if "bands" in ep else 8
            bm_r = {
                round(float(b["f_mhz"]), 2): float(b["gauss_floor_db"])
                for b in src_b
                if "f_mhz" in b and "gauss_floor_db" in b and b.get("pll_locked", True) and int(b.get("gauss_bins", 500)) >= min_gb
            }
            r_lo = bm_r.get(28.4, bm_r.get(28.95))
            if 31.3 in bm_r and r_lo is not None:
                rios_31.append((float(ep["utc"]), bm_r[31.3] - r_lo))
            if 35.5 in bm_r and r_lo is not None:
                rios_35.append((float(ep["utc"]), bm_r[35.5] - r_lo))
        rios_raw = [(float(ep["utc"]), float(ep["riometer_cna_db"])) for ep in clean_gr_eps if "riometer_cna_db" in ep]
        rios = rios_31 if len(rios_31) >= 2 else (rios_35 if len(rios_35) >= 2 else (rios_raw if len(rios_raw) >= 2 and float(np.ptp([p[1] for p in rios_raw])) <= 2.5 else []))
        if len(rios) >= 2:
            tr_a = np.array([p[0] for p in rios], dtype=np.float64)
            yr_a = np.array([p[1] for p in rios], dtype=np.float64)
            gm_v, rs_v, sd_v, *_ = j2000_solar_gmst(tr_a)
            cd_v = np.sqrt(np.maximum(0.0, 1.0 - sd_v * sd_v))
            cos_ha = np.cos((gm_v - rs_v)[:, None] + lons_r)
            if use_bayes_vp:
                if len(yr_a) >= 6:
                    sl_r, mad_r, _ = _huber_slope_1d(tr_a, yr_a)
                    if mad_r <= 0.55:
                        rf_r = float(np.median(yr_a)) + sl_r * (tr_a - float(np.mean(tr_a)))
                        yr_a = np.clip(yr_a, rf_r - 2.5 * max(0.05, mad_r), rf_r + 2.5 * max(0.05, mad_r))
                cos_z = slat[:, None] * sd_v[None, :, None] + clat[:, None] * (cd_v[:, None] * cos_ha)[None, :, :]
                chi_b = np.degrees(np.arccos(np.clip(cos_z, -1.0, 1.0)))
                cos_eff = np.maximum(0.0, np.cos(np.radians(np.minimum(110.0, chi_b))) + 0.107)
                cna_g = (cos_eff ** 1.3) / (1.0 + np.exp((chi_b - 96.14) / 1.1))
                ll_coarse += 0.75 * _bayes_varpro_short_ll(yr_a, cna_g, b0_s=1.35, sb_s=0.85, sig_s=0.18)
            else:
                def _cna_short_blk(r0: int, r1: int) -> np.ndarray:
                    cos_z = slat[r0:r1, None] * sd_v[None, :, None] + clat[r0:r1, None] * (cd_v[:, None] * cos_ha)[None, :, :]
                    chi_b = np.degrees(np.arccos(np.clip(cos_z, -1.0, 1.0)))
                    cos_eff = np.maximum(0.0, np.cos(np.radians(np.minimum(110.0, chi_b))) + 0.107)
                    return (cos_eff ** 1.3) / (1.0 + np.exp((chi_b - 96.14) / 1.1))

                ll_coarse += _varpro_2d_surface_ll(yr_a, _cna_short_blk, len(lats), len(lons), min_sig2=0.08, weight=0.5, ridge_lam=0.05, max_b=6.0)
            used_short_gr = True
    if used_short_gr:
        layers_used.append("natural_short_galactic_riometer")

    # Layer FN4: Crystal-free 21 cm neutral-hydrogen differential-rotation velocity-profile and multi-epoch shared-LO drift-scan matching
    hi_fast_recs = [(float(ep.get("utc", tm)), ep["hi_21cm_fast"]) for ep in iono_epochs if isinstance(ep.get("hi_21cm_fast"), dict) and len(ep["hi_21cm_fast"].get("v_kms", [])) >= 16]
    if len(hi_fast_recs) >= 2:
        v_grid = np.linspace(-130.0, 130.0, 66)
        dv_step_hi = float(v_grid[1] - v_grid[0])
        wing_m_hi = np.abs(v_grid) >= 86.0
        clean_hi_eps: list[tuple[float, np.ndarray]] = []
        for tu_hf, hi_obj_m in hi_fast_recs:
            vo_m = np.asarray(hi_obj_m["v_kms"], dtype=np.float64)
            ro_m = np.asarray(hi_obj_m["ratio"], dtype=np.float64)
            if vo_m[0] > vo_m[-1]:
                vo_m, ro_m = vo_m[::-1], ro_m[::-1]
            if (float(vo_m[-1]) - float(vo_m[0])) < 150.0:
                continue
            og_m = np.interp(v_grid, vo_m, ro_m)
            og_m = og_m - np.polyval(np.polyfit(v_grid[wing_m_hi], og_m[wing_m_hi], 1), v_grid)
            sm_m = np.convolve(og_m, np.ones(3, dtype=np.float64) / 3.0, mode="same")
            nse_m = max(1.0e-6, 1.4826 * float(np.median(np.abs(sm_m[wing_m_hi] - np.median(sm_m[wing_m_hi])))))
            if (float(np.max(sm_m) - np.median(sm_m)) / nse_m) >= 4.2:
                oc_m = og_m - float(np.mean(og_m))
                nrm_m = float(np.linalg.norm(oc_m))
                if nrm_m > 1.0e-6:
                    clean_hi_eps.append((tu_hf, oc_m / nrm_m))
        if clean_hi_eps:
            if len(clean_hi_eps) > 36:
                idxs_hi = np.linspace(0, len(clean_hi_eps) - 1, 36).round().astype(int)
                clean_hi_eps = [clean_hi_eps[int(i_k)] for i_k in idxs_hi]
            _, p_lsr_map = _galactic_hi_velocity_sky_map(lats, v_grid)
            v_sun_kms = 20.0 * np.array([
                math.cos(math.radians(30.0)) * math.cos(math.radians(270.95)),
                math.cos(math.radians(30.0)) * math.sin(math.radians(270.95)),
                math.sin(math.radians(30.0)),
            ])
            shifts_lo = list(range(-10, 11))
            ll_per_shift = np.zeros((len(shifts_lo), len(lats), len(lons)), dtype=np.float64)
            lat_idx_h = np.arange(len(lats))[:, None]
            for tu_hf, oc_u in clean_hi_eps:
                gm_hf = float(j2000_solar_gmst(tu_hf)[0])
                lst_2d_h = (gm_hf + lons_r) % (2.0 * math.pi)
                j_lst_h = np.floor(lst_2d_h * (72.0 / (2.0 * math.pi))).astype(np.int32) % 72
                ve_kms = earth_heliocentric_velocity_mps(np.array([tu_hf]))[0] / 1000.0
                v_tot_h = v_sun_kms + ve_kms
                vp_kms = clat * (v_tot_h[0] * np.cos(lst_2d_h) + v_tot_h[1] * np.sin(lst_2d_h)) + slat * v_tot_h[2]
                v_proj_bins = -np.round(vp_kms / dv_step_hi).astype(np.int32)
                r_table_h = np.zeros((len(lats), 72, 45), dtype=np.float64)
                for sh_tot in range(-22, 23):
                    if sh_tot >= 0:
                        pm_s = np.pad(p_lsr_map[:, :, : len(v_grid) - sh_tot], ((0, 0), (0, 0), (sh_tot, 0)))
                    else:
                        pm_s = np.pad(p_lsr_map[:, :, -sh_tot:], ((0, 0), (0, 0), (0, -sh_tot)))
                    pmc = pm_s - np.mean(pm_s, axis=2, keepdims=True)
                    r_table_h[:, :, sh_tot + 22] = np.maximum(0.0, np.einsum("lgv,v->lg", pmc, oc_u) / (np.sqrt(np.sum(pmc * pmc, axis=2)) + 1.0e-9))
                lst_idx_h = np.broadcast_to(j_lst_h, (len(lats), len(lons)))
                for s_i, sh_lo in enumerate(shifts_lo):
                    r_2d_h = r_table_h[lat_idx_h, lst_idx_h, np.clip(v_proj_bins + sh_lo + 22, 0, 44)]
                    ll_per_shift[s_i] += -0.5 * 32.0 * np.log(np.maximum(0.15, 1.0 - r_2d_h * r_2d_h))
            ll_per_shift /= math.sqrt(float(len(clean_hi_eps)))
            ll_hi_drift = np.max(ll_per_shift, axis=0)
            ll_coarse += ll_hi_drift - float(np.max(ll_hi_drift))
            layers_used.append("natural_hi21cm_velocity_profile")
    elif hi_fast_recs:
        t_hi_f, hi_obj = hi_fast_recs[-1]
        v_obs = np.asarray(hi_obj["v_kms"], dtype=np.float64)
        r_obs = np.asarray(hi_obj["ratio"], dtype=np.float64)
        if v_obs[0] > v_obs[-1]:
            v_obs, r_obs = v_obs[::-1], r_obs[::-1]
        if (float(v_obs[-1]) - float(v_obs[0])) >= 150.0:
            v_grid = np.linspace(-130.0, 130.0, 66)
            obs_g = np.interp(v_grid, v_obs, r_obs, left=0.0, right=0.0)
            in_span = (v_grid >= float(v_obs[0])) & (v_grid <= float(v_obs[-1]))
            wing_m = in_span & (np.abs(v_grid) >= 82.0)
            if int(np.sum(wing_m)) >= 6:
                obs_g = np.where(in_span, obs_g - np.polyval(np.polyfit(v_grid[wing_m], obs_g[wing_m], 1), v_grid), 0.0)
            obs_sm = np.convolve(obs_g, np.ones(3, dtype=np.float64) / 3.0, mode="same")
            wing_vals = obs_sm[wing_m] if int(np.sum(wing_m)) >= 6 else np.diff(obs_g)
            noise_hi = max(1.0e-6, 1.4826 * float(np.median(np.abs(wing_vals - np.median(wing_vals)))))
            pk_sm_hi = float(np.max(obs_sm) - np.median(obs_sm))
            raw_pk_hi = float(np.max(obs_g) - np.median(obs_g))
            obs_c = obs_g - float(np.mean(obs_g))
            obs_norm = float(np.linalg.norm(obs_c))
            if obs_norm > 1e-6 and (pk_sm_hi / noise_hi) >= 4.5 and (raw_pk_hi / max(pk_sm_hi, 1e-12)) <= 2.6:
                _, p_map = _galactic_hi_velocity_sky_map(lats, v_grid)
                best_ss_hi = np.full((len(lats), 72), 1e18, dtype=np.float64)
                lam_hi = 0.00015
                for sh_b in range(-9, 10):
                    if sh_b >= 0:
                        pm_s = np.pad(p_map[:, :, : len(v_grid) - sh_b], ((0, 0), (0, 0), (sh_b, 0)))
                    else:
                        pm_s = np.pad(p_map[:, :, -sh_b:], ((0, 0), (0, 0), (0, -sh_b)))
                    pmc = pm_s - np.mean(pm_s, axis=2, keepdims=True)
                    gg_h = np.sum(pmc * pmc, axis=2) + lam_hi
                    yg_h = np.einsum("lgv,v->lg", pmc, obs_c)
                    bh_h = np.clip((yg_h + lam_hi * 0.042) / gg_h, 0.008, 0.160)
                    ss_h = float(np.sum(obs_c * obs_c)) - 2.0 * bh_h * yg_h + (bh_h * bh_h) * np.sum(pmc * pmc, axis=2) + lam_hi * ((bh_h - 0.042) ** 2)
                    best_ss_hi = np.minimum(best_ss_hi, ss_h)
                gm_h = float(j2000_solar_gmst(t_hi_f)[0])
                f_lst = ((gm_h + lons_r[0]) % (2.0 * math.pi)) * (72.0 / (2.0 * math.pi))
                j0_h = np.floor(f_lst).astype(np.int32) % 72
                j1_h = (j0_h + 1) % 72
                fr_h = (f_lst - np.floor(f_lst))[None, :]
                ss_2d_h = (1.0 - fr_h) * best_ss_hi[:, j0_h] + fr_h * best_ss_hi[:, j1_h]
                smin_h = float(np.min(ss_2d_h))
                sig2_h = max(1.0e-5, smin_h / max(1.0, float(len(v_grid) - 3)))
                ll_coarse += -0.5 * (ss_2d_h - smin_h) / sig2_h
                layers_used.append("natural_hi21cm_velocity_profile")

    if not layers_used:
        return np.zeros((len(lats_full), len(lons_full)), dtype=np.float64), []

    # Neutralize solstice N/S arc-length asymmetry along shared 3-deg solar-zenith rings when solar HF/VLF layers dominate
    if ("natural_decametric_iris_cna" in layers_used or "natural_vlf_tweek_waveguide" in layers_used) and "natural_hi21cm_velocity_profile" not in layers_used:
        clat_c = np.maximum(clat, 1e-4)
        n_mc = lats[:, None] > 0.0
        s_mc = lats[:, None] < 0.0
        for b0_c in range(0, 180, 3):
            in_bc = (chi_m >= float(b0_c)) & (chi_m < float(b0_c + 3))
            an_c = float(np.sum(np.where(in_bc & n_mc, clat_c, 0.0)))
            as_c = float(np.sum(np.where(in_bc & s_mc, clat_c, 0.0)))
            if an_c >= 8.0 and as_c >= 8.0 and (min(an_c, as_c) / (an_c + as_c)) >= 0.10:
                am_c = 0.5 * (an_c + as_c)
                ll_coarse = np.where(in_bc & n_mc, ll_coarse + float(np.clip(math.log(am_c / an_c), -0.80, 0.80)), ll_coarse)
                ll_coarse = np.where(in_bc & s_mc, ll_coarse + float(np.clip(math.log(am_c / as_c), -0.80, 0.80)), ll_coarse)

    # Bilinearly interpolate (161 x 360) fast-natural log-likelihood surface onto (len(lats_full) x len(lons_full))
    ll_lat_interp = np.empty((len(lats_full), len(lons)), dtype=np.float64)
    for j_c in range(len(lons)):
        ll_lat_interp[:, j_c] = np.interp(lats_full, lats, ll_coarse[:, j_c])
    lons_ext = np.append(lons, 180.0)
    ll_ext = np.column_stack([ll_lat_interp, ll_lat_interp[:, 0]])
    ll_full = np.empty((len(lats_full), len(lons_full)), dtype=np.float64)
    for i_r in range(len(lats_full)):
        ll_full[i_r] = np.interp(lons_full, lons_ext, ll_ext[i_r])
    return ll_full - float(np.max(ll_full)), layers_used


def closed_form_coldstart_seed(
    rp: list[tuple[np.ndarray, np.ndarray, float]],
    h_seed: float,
    iono_epochs: list[dict],
    project_drift: bool = False,
    pearl_candidates: list[int] | None = None,
) -> dict:
    """Compute closed-form 3D Euclidean chord, spin-axis cross-product, and diurnal MUF crossing seeds from coplanar passes."""
    r_e = MEAN_EARTH_R_KM * 1000.0
    fr_med_cf = float(np.median([x[2] for x in rp])) if rp else 1_626_250_000.0
    f_sc_cf = 1.0 if abs(fr_med_cf - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, fr_med_cf / 1_626_250_000.0)

    def _joint_sph(p: np.ndarray) -> np.ndarray:
        out = []
        for k, (tk, fk, fr_k) in enumerate(rp):
            f_sc_k = 1.0 if abs(fr_k - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, fr_k / 1_626_250_000.0)
            diff_k = spherical_shell_doppler(tk, float(p[1 + 3 * k]), float(p[2 + 3 * k]), float(p[0]), fr_k, float(p[3 + 3 * k]), r_e) - fk
            if project_drift and len(tk) >= 8:
                tc_s = tk - float(np.mean(tk))
                df1_s = float(np.clip(-float(np.sum(tc_s * diff_k)) / (float(np.sum(tc_s * tc_s)) + 100.0), -15.0 * f_sc_k, 15.0 * f_sc_k))
                diff_k = diff_k + df1_s * tc_s
            out.append(diff_k)
        return np.concatenate(out)

    x0 = [h_seed]
    lo, hi = [max(380.0, h_seed - 140.0)], [min(1650.0, h_seed + 100.0)]
    for tk, fk, fr_k in rp:
        x0.extend([float(np.median(tk)), 0.05, float(np.median(fk) - fr_k)])
        lo.extend([float(tk[0]) - 220.0, 1e-4, -80000.0])
        hi.extend([float(tk[-1]) + 220.0, 0.55, +80000.0])

    sol_s = solve_nls(_joint_sph, np.array(x0), lo, hi, soft_scale=max(2.5, 25.0 * f_sc_cf), max_nfev=90)
    h_cf = float(sol_s.x[0])
    _, n_bar_cf, gam_cf, _, _ = j2_secular_rates(h_cf, 86.0)
    t_tcas = np.array([float(sol_s.x[1 + 3 * k]) for k in range(len(rp))], dtype=np.float64)
    psis = np.array([abs(float(sol_s.x[2 + 3 * k])) for k in range(len(rp))], dtype=np.float64)

    n_p = len(rp)
    best_cf = None
    for n_cand in (pearl_candidates if pearl_candidates is not None else list(range(8, 17))):
        m_slots = [0] + [max(k, int(round(n_bar_cf * float(t_tcas[k] - t_tcas[0]) * n_cand / (2.0 * math.pi)))) for k in range(1, n_p)]
        dus0 = [0.0] + [n_bar_cf * float(t_tcas[k] - t_tcas[0]) - 2.0 * math.pi * m_slots[k] / n_cand for k in range(1, n_p)]
        if any(abs(dus0[k]) > OMEGA_EARTH * float(t_tcas[k] - t_tcas[0]) * 1.45 + 0.035 for k in range(1, n_p)):
            continue
        for mask in range(1 << n_p):
            s_vec = [1.0 if (mask & (1 << k)) else -1.0 for k in range(n_p)]
            qs = [
                np.array([
                    math.cos(s_vec[k] * psis[k]) * math.cos(dus0[k]),
                    math.cos(s_vec[k] * psis[k]) * math.sin(dus0[k]),
                    math.sin(s_vec[k] * psis[k]),
                ])
                for k in range(n_p)
            ]
            if n_p >= 3:
                # Two-step fixed point on J2 secular rate om_u(cos i) across all inclinations 0..180 deg
                z_sp = np.cross(qs[1] - qs[0], qs[2] - qs[0])
                nz = float(np.linalg.norm(z_sp))
                if nz < 1e-9:
                    continue
                z_sp /= nz
                if float(np.dot(np.cross(z_sp, qs[0]), qs[1] - qs[0])) < 0.0:
                    z_sp = -z_sp
                ci_0 = float(np.clip(z_sp[2], -1.0, 1.0))
                om_u1 = n_bar_cf * (1.0 + 3.0 * gam_cf * (4.0 * ci_0 * ci_0 - 1.0))
                dus = [0.0] + [om_u1 * float(t_tcas[k] - t_tcas[0]) - 2.0 * math.pi * m_slots[k] / n_cand for k in range(1, n_p)]
                qs = [
                    np.array([
                        math.cos(s_vec[k] * psis[k]) * math.cos(dus[k]),
                        math.cos(s_vec[k] * psis[k]) * math.sin(dus[k]),
                        math.sin(s_vec[k] * psis[k]),
                    ])
                    for k in range(n_p)
                ]
                z_sp = np.cross(qs[1] - qs[0], qs[2] - qs[0])
                nz = float(np.linalg.norm(z_sp))
                if nz < 1e-9:
                    continue
                z_sp /= nz
                if float(np.dot(np.cross(z_sp, qs[0]), qs[1] - qs[0])) < 0.0:
                    z_sp = -z_sp
                ci_est = float(np.clip(z_sp[2], -1.0, 1.0))
                om_eff_e = OMEGA_EARTH + 3.0 * gam_cf * n_bar_cf * ci_est
                chords = []
                for i_p in range(n_p):
                    for j_p in range(i_p + 1, n_p):
                        denom_s = 2.0 * math.sin(0.5 * om_eff_e * max(1.0, float(t_tcas[j_p] - t_tcas[i_p])))
                        chords.append(float(np.linalg.norm(qs[j_p] - qs[i_p])) / denom_s)
                if max(chords) > 1.03:
                    continue
                cos_lat_ch = float(np.mean(chords))
                chord_spread = float(np.max(chords) - np.min(chords))
                sin_lat_cap = abs(float(np.dot(z_sp, qs[0])))
                cap_err = abs(sin_lat_cap ** 2 + cos_lat_ch ** 2 - 1.0)
                score = chord_spread + 0.5 * cap_err
                inc_d = math.degrees(math.acos(ci_est))
            else:
                denom_s = 2.0 * math.sin(0.5 * OMEGA_EARTH * max(1.0, float(t_tcas[1] - t_tcas[0])))
                cos_lat_ch = float(np.linalg.norm(qs[1] - qs[0])) / denom_s
                if cos_lat_ch > 1.03:
                    continue
                sin_lat = math.sqrt(max(0.0, 1.0 - min(1.0, cos_lat_ch) ** 2))
                m_bi = qs[0] + qs[1]
                nm = float(np.linalg.norm(m_bi))
                w_no = np.cross(qs[0], qs[1])
                nw = float(np.linalg.norm(w_no))
                if nm < 1e-9 or nw < 1e-9:
                    continue
                m_bi /= nm
                w_no /= nw
                alpha = min(1.0, 2.0 * sin_lat / nm)
                z_sp = alpha * m_bi + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * w_no
                if float(np.dot(np.cross(z_sp, qs[0]), qs[1] - qs[0])) < 0.0:
                    z_sp = alpha * m_bi - math.sqrt(max(0.0, 1.0 - alpha * alpha)) * w_no
                score = abs(dus0[1]) * 0.01
                inc_d = math.degrees(math.acos(float(np.clip(z_sp[2], -1.0, 1.0))))

            lat_d = math.degrees(math.acos(min(1.0, max(0.0, cos_lat_ch))))
            if best_cf is None or score < best_cf[0]:
                best_cf = (score, n_cand, lat_d, inc_d)

    if best_cf is not None:
        cf_err, n_cf, lat_cf, inc_cf = best_cf
    else:
        cf_err, n_cf, lat_cf, inc_cf = 1.0, 11, 40.0, 86.0

    # Closed-form diurnal MUF crossing longitudes along +/-|lat_cf| including F2 recombination memory
    cf_lons = {}
    if iono_epochs:
        ep_ref = iono_epochs[-1]
        for ep in reversed(iono_epochs):
            bs = [b for b in (ep.get("bands") or ep.get("hf_profile") or []) if b.get("pll_locked", True) and float(b.get("floor_db", 55.0)) >= 36.0]
            if any(float(b["p95_excess_db"]) >= 2.2 for b in bs) and any(float(b["p95_excess_db"]) < 2.2 for b in bs):
                ep_ref = ep
                break
        bs_ref = sorted(
            [(float(b.get("f_mhz", b.get("center_mhz", 0.0))), float(b["p95_excess_db"])) for b in (ep_ref.get("bands") or ep_ref.get("hf_profile") or []) if b.get("pll_locked", True) and float(b.get("floor_db", 55.0)) >= 36.0],
            key=lambda x: x[0],
        )
        opens = [f for f, ex in bs_ref if ex >= 2.2]
        closeds = [f for f, ex in bs_ref if ex < 2.2 and (not opens or f > opens[0])]
        if opens and closeds:
            muf_est = 0.5 * (max(opens) + min(closeds))
            ts_r = float(ep_ref.get("utc", time.time()))
            lon_ring = np.linspace(-180.0, 179.5, 720)
            m_ring, dm_ring, _ = chapman_muf_grid(ts_r, np.array([+lat_cf, -lat_cf]), lon_ring)
            for idx_h, h_lbl in enumerate(["N", "S"]):
                dusk_m = dm_ring[idx_h] < 0.0
                dawn_m = dm_ring[idx_h] > 0.0
                if np.any(dusk_m) and np.any(dawn_m):
                    j_set = int(np.where(dusk_m)[0][int(np.argmin(np.abs(m_ring[idx_h, dusk_m] - muf_est)))])
                    j_ris = int(np.where(dawn_m)[0][int(np.argmin(np.abs(m_ring[idx_h, dawn_m] - muf_est)))])
                    if abs(float(m_ring[idx_h, j_set]) - muf_est) <= 4.5 or abs(float(m_ring[idx_h, j_ris]) - muf_est) <= 4.5:
                        cf_lons[h_lbl] = {
                            "setting_lon_deg": round(float(lon_ring[j_set]), 2),
                            "rising_lon_deg": round(float(lon_ring[j_ris]), 2),
                        }

    return {
        "h_km": round(h_cf, 1),
        "n_pearls": int(n_cf),
        "inc_deg": round(inc_cf, 2),
        "abs_lat_deg": round(lat_cf, 2),
        "chord_cap_consistency_err": round(float(cf_err), 5),
        "spherical_triangle_lons": cf_lons,
    }


def clean_monotone_hf_bands(ep: dict) -> list[tuple[float, float]]:
    """Extract PLL-locked, passband-calibrated, monotone-enforced HF band excess profiles (f_mhz, excess_db)."""
    raw_b = ep.get("bands") or ep.get("hf_profile") or []
    triples = []
    for b in raw_b:
        if not b.get("pll_locked", True):
            continue
        fl = float(b.get("floor_db", 54.0))
        if fl < 36.0:
            continue
        fm = float(b.get("f_mhz", b.get("center_mhz", 0.0)))
        if fm > 0.0:
            ex95 = float(b["p95_excess_db"])
            if "bins_above_6db" in b and int(b["bins_above_6db"]) == 0:
                ex95 = min(ex95, 1.5)
            ex99 = float(b.get("p99_excess_db", ex95))
            b6 = int(b.get("bins_above_6db", 0))
            ex_comb = max(ex95, 0.75 * ex99 if b6 >= 6 else ex95)
            triples.append((fm, fl, ex_comb))
    if not triples:
        return []
    hi_fl = [fl for fm, fl, _ in triples if 28.0 <= fm <= 33.0]
    pb_ref = float(np.median(hi_fl)) if hi_fl else float(np.median([fl for _, fl, _ in triples]))
    valid = sorted([(fm, (fl + ex) - max(fl, pb_ref - 2.0)) for fm, fl, ex in triples], key=lambda x: x[0])
    if len(valid) >= 3:
        cleaned = list(valid)
        for i in range(1, len(cleaned)):
            if cleaned[i][1] >= 2.2 and cleaned[i - 1][1] < 1.9:
                nxt_closed = (i + 1 >= len(cleaned)) or (cleaned[i + 1][1] < 1.9)
                if nxt_closed:
                    cleaned[i] = (cleaned[i][0], cleaned[i - 1][1])
        cutoff_seen = False
        for i in range(2, len(cleaned)):
            if cleaned[i - 2][1] < 1.85 and cleaned[i - 1][1] < 1.85:
                cutoff_seen = True
            if cutoff_seen and cleaned[i][1] >= 1.85:
                cleaned[i] = (cleaned[i][0], 1.5)
        valid = cleaned
    return valid


def circular_utc_voronoi_slots(rows: list[tuple[float, float, float]], slot_hours: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Bin timestamped observations into weighted circular UTC Voronoi phase slots across the 24-hour cycle."""
    if not rows:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    t_day0 = math.floor(float(np.median([r[0] for r in rows])) / 86400.0) * 86400.0
    buckets: dict[int, list[tuple[float, float, float]]] = {}
    for tu, val, wt in rows:
        sl = int(((tu % 86400.0) / 3600.0) // slot_hours)
        buckets.setdefault(sl, []).append((tu, val, max(1e-6, wt)))
    ts_out, val_out = [], []
    for sl in sorted(buckets):
        items = buckets[sl]
        w_sum = sum(x[2] for x in items)
        ang = [2.0 * math.pi * ((x[0] % 86400.0) / 86400.0) for x in items]
        s_m = sum(x[2] * math.sin(a) for x, a in zip(items, ang)) / w_sum
        c_m = sum(x[2] * math.cos(a) for x, a in zip(items, ang)) / w_sum
        sec_m = ((math.atan2(s_m, c_m) % (2.0 * math.pi)) / (2.0 * math.pi)) * 86400.0
        ts_out.append(t_day0 + sec_m)
        val_out.append(sum(x[1] * x[2] for x in items) / w_sum)
    return np.array(ts_out, dtype=np.float64), np.array(val_out, dtype=np.float64)


def varpro_template_ll(
    y_vec: np.ndarray,
    g_mat: np.ndarray,
    weights: np.ndarray | None = None,
    min_sig2: float = 0.06,
) -> np.ndarray:
    """Evaluate non-negative Variable Projection log-likelihood of a 1D series against template columns."""
    w = np.ones_like(y_vec) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.mean(w)
    y_mean = float(np.sum(w * y_vec) / np.sum(w))
    yc = y_vec[:, None] - y_mean
    g_mean = np.sum(w[:, None] * g_mat, axis=0, keepdims=True) / np.sum(w)
    gc = g_mat - g_mean
    var_g = np.sum(w[:, None] * gc * gc, axis=0) + 1e-9
    b_hat = np.maximum(0.0, np.sum(w[:, None] * yc * gc, axis=0) / var_g)
    res_m = yc - b_hat[None, :] * gc
    ss_col = np.sum(w[:, None] * res_m * res_m, axis=0)
    ss_min = float(np.min(ss_col))
    sig2 = max(min_sig2, ss_min / max(1.0, float(len(y_vec) - 2)))
    return -0.5 * (ss_col - ss_min) / sig2


def invert_sso_scurve_arc(
    ta_s: np.ndarray,
    fa_s: np.ndarray,
    lat_deg: float,
    band_tag: str,
    check_prograde: bool = True,
    project_drift: bool = False,
) -> tuple[bool, float, float, float, float]:
    """Invert a 137.5 MHz or 436.75 MHz Doppler S-curve and test secular J2 sun-synchronous resonance."""
    t_r0 = ta_s - ta_s[0]
    fr_s = round(float(np.median(fa_s)), -2)
    h_init, h_lo, h_hi = (825.0, 700.0, 920.0) if band_tag == "137m" else (535.0, 450.0, 680.0)
    i_init, i_lo, i_hi = (98.7, 97.5, 100.2) if band_tag == "137m" else (97.5, 96.8, 99.0)
    rms_cap = 25.0 if band_tag == "137m" else 55.0
    dt_mid_s = 0.5 * float(t_r0[-1])
    _, nb_s0, _, _, _ = j2_secular_rates(h_init, i_init)
    best_sso = (1e18, 0.0, h_init, i_init)
    for br_s in (0, 1):
        rc_s, us_s = orbital_tangent_seed(lat_deg, i_init, br_s, clamp=0.95)
        u_seed_s = us_s - nb_s0 * dt_mid_s if dt_mid_s > 55.0 else us_s

        def _sso_res(ps: np.ndarray) -> np.ndarray:
            df_s = eci_rotating_doppler(t_r0, float(ps[1]), float(ps[0]), float(ps[2]), 0.0, fr_s, lat_deg, inc_deg=float(ps[3]))[0] - fa_s
            return _project_pass_nuisance(t_r0, df_s, project_drift, f_ref=fr_s) if project_drift else (df_s - np.mean(df_s))

        sol_sso = solve_nls(_sso_res, np.array([rc_s, u_seed_s, h_init, i_init]), [rc_s - 0.55, -2.0 * np.pi, h_lo, i_lo], [rc_s + 0.55, 2.0 * np.pi, h_hi, i_hi], max_nfev=55)
        rms_sso = float(np.sqrt(np.mean(sol_sso.fun ** 2)))
        if rms_sso < best_sso[0]:
            best_sso = (rms_sso, float(sol_sso.x[0]), float(sol_sso.x[2]), float(sol_sso.x[3]))

    sun_mean_rate = 2.0 * math.pi / (365.24219 * 86400.0)
    _, _, _, _, raan_dot_sso = j2_secular_rates(best_sso[2], best_sso[3])
    j2_res_err = abs(raan_dot_sso - sun_mean_rate) / sun_mean_rate

    prograde_veto = False
    if check_prograde and band_tag == "436m" and abs(lat_deg) <= 50.5:
        best_pro_rms = 1e18
        for br_p in (0, 1):
            rc_p, us_p = orbital_tangent_seed(lat_deg, 51.6, br_p, clamp=0.95)

            def _pro_res(pp: np.ndarray) -> np.ndarray:
                df_p = eci_rotating_doppler(t_r0, float(pp[1]), float(pp[0]), float(pp[2]), 0.0, fr_s, lat_deg, inc_deg=51.6)[0] - fa_s
                return df_p - np.mean(df_p)

            sol_p = solve_nls(_pro_res, np.array([rc_p, us_p, 420.0]), [rc_p - 0.55, -2.0 * np.pi, 370.0], [rc_p + 0.55, 2.0 * np.pi, 480.0], max_nfev=40)
            best_pro_rms = min(best_pro_rms, float(np.sqrt(np.mean(sol_p.fun ** 2))))
        if best_sso[0] > 1.05 * best_pro_rms:
            prograde_veto = True

    accepted = bool(best_sso[0] <= rms_cap and j2_res_err <= 0.20 and (not prograde_veto))
    return accepted, best_sso[0], best_sso[1], best_sso[2], best_sso[3]


def _make_chapman_grid_provider(lats: np.ndarray, lons: np.ndarray):
    """Build a streaming float32 Chapman MUF grid provider with sub-cell longitudinal ring shifting."""
    n_lon = len(lons)
    is_ring = False
    if n_lon >= 180:
        d_mod = ((np.diff(lons) + 180.0) % 360.0) - 180.0
        is_ring = bool(np.allclose(d_mod, 360.0 / float(n_lon), atol=1e-4))
    dlon_r = (2.0 * math.pi / float(n_lon)) if n_lon > 0 else 1.0
    col_base = np.arange(n_lon, dtype=np.int32)
    cache: list = [None]  # [dec_ref, ph_ref, mg32, dmg32, jg32]

    def _get(unix_ts: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if is_ring:
            gm_r, ra_s, s_dec, *_ = j2000_solar_gmst(unix_ts)
            ph_now = float(gm_r - ra_s)
            dec_now = math.asin(float(np.clip(s_dec, -1.0, 1.0)))
            c = cache[0]
            if c is not None and abs(dec_now - c[0]) <= 0.0010:
                sh = (ph_now - c[1]) / dlon_r
                k0 = int(math.floor(sh))
                fr = np.float32(sh - float(k0))
                omf = np.float32(1.0) - fr
                idx0 = (col_base + k0) % n_lon
                idx1 = (idx0 + 1) % n_lon
                mg = omf * c[2][:, idx0] + fr * c[2][:, idx1]
                dmg = omf * c[3][:, idx0] + fr * c[3][:, idx1]
                jg = omf * c[4][:, idx0] + fr * c[4][:, idx1]
                return mg, dmg, jg
            mg64, dmg64, jg64 = chapman_muf_grid(unix_ts, lats, lons)
            mg32, dmg32, jg32 = mg64.astype(np.float32), dmg64.astype(np.float32), jg64.astype(np.float32)
            cache[0] = (dec_now, ph_now, mg32, dmg32, jg32)
            return mg32, dmg32, jg32
        mg64, dmg64, jg64 = chapman_muf_grid(unix_ts, lats, lons)
        return mg64.astype(np.float32), dmg64.astype(np.float32), jg64.astype(np.float32)

    return _get


def _prepare_chapman_clusters(iono_epochs: list[dict], lats: np.ndarray | None = None, lons: np.ndarray | None = None) -> tuple[list[tuple[float, float | None, list]], float | None, bool, float]:
    """Group skywave epochs into 90-minute clusters with diurnal slope and band-opening metadata."""
    def _active_hf_mean(ep: dict) -> float:
        vb = clean_monotone_hf_bands(ep)
        return float(np.mean([ex for _, ex in vb])) if vb else 0.0

    clusters: list[list[dict]] = []
    for ep in iono_epochs:
        if clusters and (float(ep.get("utc", 0.0)) - float(clusters[-1][0].get("utc", 0.0))) <= 5400.0:
            clusters[-1].append(ep)
        else:
            clusters.append([ep])
    if not clusters:
        clusters = [[{"utc": time.time(), "bands": []}]]

    last_slope: float | None = None
    cl_prepared = []
    for cl in clusters:
        cl_slope = None
        if len(cl) >= 2:
            dt_hr = (float(cl[-1]["utc"]) - float(cl[0]["utc"])) / 3600.0
            if dt_hr >= (5.0 / 60.0):
                b0, b1 = dict(clean_monotone_hf_bands(cl[0])), dict(clean_monotone_hf_bands(cl[-1]))
                shared = sorted(set(b0) & set(b1))
                cl_slope = (float(np.mean([b1[f] - b0[f] for f in shared])) / dt_hr) if shared else ((_active_hf_mean(cl[-1]) - _active_hf_mean(cl[0])) / dt_hr)
                last_slope = cl_slope
        ep_items = []
        for ep in cl:
            vb = clean_monotone_hf_bands(ep)
            if vb:
                ep_items.append((float(ep.get("utc", time.time())), vb))
        cl_prepared.append((1.0 / len(cl), cl_slope, ep_items))

    span_hr = (float(iono_epochs[-1].get("utc", 0.0)) - float(iono_epochs[0].get("utc", 0.0))) / 3600.0 if len(iono_epochs) >= 2 else 0.0
    all_vbs = [vb for _, _, ep_items in cl_prepared for _, vb in ep_items]
    n_open = sum(1 for vb in all_vbs if any(ex >= 2.2 for _, ex in vb))
    has_open = (n_open >= 2) and (n_open >= 0.15 * max(1, len(all_vbs)))
    if has_open and span_hr >= 14.0 and len(all_vbs) >= 10:
        hi_open = sum(1 for vb in all_vbs if any(fm >= 31.0 and ex >= 2.2 for fm, ex in vb))
        if hi_open >= 0.85 * len(all_vbs):
            return [], None, False, span_hr
    return cl_prepared, last_slope, has_open, span_hr


def _score_chapman_scales(
    cl_prepared: list[tuple[float, float | None, list]],
    lats: np.ndarray,
    lons: np.ndarray,
    s_cands: list[float],
    use_jac_prior: bool,
) -> list[np.ndarray]:
    """Accumulate spherical Chapman MUF cutoff and diurnal slope log-likelihood grids across solar scale factors."""
    shape_2d = (len(lats), len(lons))
    ll_list = [np.zeros(shape_2d, dtype=np.float64) for _ in s_cands]
    get_grid = _make_chapman_grid_provider(lats, lons)
    f95 = np.float32(9.5)
    f15 = np.float32(1.5)
    f06 = np.float32(0.06)
    f_neg6 = np.float32(-6.0)
    f_zero = np.float32(0.0)
    for w_cl, cl_slope, ep_items in cl_prepared:
        for utc_ep, vb in ep_items:
            muf_raw, d_muf_dt_hr, jac_raw = get_grid(utc_ep)
            dm_base = muf_raw - f95
            opens = [fm for fm, ex in vb if ex >= 2.2]
            closeds = [fm for fm, ex in vb if ex < 2.2 and (not opens or fm > max(opens))]
            has_both = bool(opens and closeds)
            if has_both:
                mu_f = np.float32(0.5 * (max(opens) + min(closeds)))
                inv_sig = np.float32(1.0 / max(1.0, 0.55 * (min(closeds) - max(opens))))
                slope_pen = None
                if cl_slope is not None:
                    if cl_slope < -0.08:
                        slope_pen = np.where(d_muf_dt_hr < f_zero, f_zero, f_neg6)
                    elif cl_slope > +0.12:
                        slope_pen = np.where(d_muf_dt_hr > f_zero, f_zero, f_neg6)
            elif opens:
                f_top = np.float32(max(opens))
            else:
                f_bot = np.float32(min(fm for fm, _ in vb))
            for idx_s, s_muf in enumerate(s_cands):
                sm32 = np.float32(s_muf)
                muf_grid = f95 + sm32 * dm_base
                if has_both:
                    ll_e = np.float32(-0.5) * ((muf_grid - mu_f) * inv_sig) ** 2
                    if use_jac_prior:
                        ll_e = ll_e + np.log(np.maximum(sm32 * jac_raw, f06))
                    if slope_pen is not None:
                        ll_e = ll_e + slope_pen
                elif opens:
                    diff_o = np.minimum(f_zero, muf_grid - f_top)
                    ll_e = np.float32(-0.5) * (diff_o / f15) ** 2
                else:
                    diff_c = np.maximum(f_zero, muf_grid - f_bot)
                    ll_e = np.float32(-0.5) * (diff_c / f15) ** 2
                ll_list[idx_s] += w_cl * ll_e
    return ll_list


def _sso_ltan_log_prior(ltan_rad: np.ndarray, band_tag: str, sharp: bool = False) -> np.ndarray:
    """Evaluate bimodal sun-synchronous local-time-of-ascending-node log-prior for 137.5 MHz or 436.75 MHz shells."""
    if band_tag == "137m":
        k1, k2, w1 = (8.0, 5.0, 0.80) if sharp else (5.0, 3.5, 0.75)
        ll = np.log(w1 * np.exp(k1 * np.cos(ltan_rad - (20.75 / 12.0) * math.pi)) + (1.0 - w1) * np.exp(k2 * np.cos(ltan_rad - (15.5 / 12.0) * math.pi)))
    else:
        k1 = 8.0 if sharp else 4.5
        ll = np.log(0.55 * np.exp(k1 * np.cos(ltan_rad - (22.0 / 12.0) * math.pi)) + 0.45 * np.exp(k1 * np.cos(ltan_rad - (10.5 / 12.0) * math.pi)))
    return ll - float(np.max(ll))


def _coherent_galactic_channels(epochs: list[dict]) -> list[tuple[str, bool]]:
    """Select mutually coherent Galactic Dicke channels while rejecting uncorrelated local switching noise."""
    cand_defs = (("diff_db", True), ("diff_74_db", True), ("diff_151_db", False), ("diff_408_db", False))
    present: list[tuple[str, bool, dict[float, float]]] = []
    for key_g, low_vhf in cand_defs:
        mp = {float(e["utc"]): float(e["galactic_dicke"][key_g]) for e in epochs if isinstance(e.get("galactic_dicke"), dict) and key_g in e["galactic_dicke"]}
        if len(mp) >= 5:
            vals = list(mp.values())
            if (max(vals) - min(vals)) >= 0.10 and float(np.std(vals)) > 1e-6:
                present.append((key_g, low_vhf, mp))
    if len(present) <= 1:
        return [(k, lv) for k, lv, _ in present]
    coherent: list[tuple[str, bool]] = []
    for i_c, (ki, lvi, mpi) in enumerate(present):
        ok_i = False
        for j_c, (_, _, mpj) in enumerate(present):
            if i_c == j_c:
                continue
            shared_t = sorted(set(mpi) & set(mpj))
            if len(shared_t) >= 5:
                vi = np.array([mpi[t] for t in shared_t], dtype=np.float64)
                vj = np.array([mpj[t] for t in shared_t], dtype=np.float64)
                if float(np.std(vi)) > 1e-6 and float(np.std(vj)) > 1e-6 and float(np.corrcoef(vi, vj)[0, 1]) >= 0.25:
                    ok_i = True
                    break
        if ok_i:
            coherent.append((ki, lvi))
    return coherent


def _varpro_2d_surface_ll(
    y_vec: np.ndarray,
    block_fn,
    n_lats: int,
    n_lons: int,
    min_sig2: float = 0.02,
    weight: float = 1.0,
    sharp_edge: bool = False,
    ridge_lam: float = 0.0,
    max_b: float = 0.0,
) -> np.ndarray:
    """Evaluate chunked 2D non-negative ridge-regularized Variable Projection log-likelihood over (lat, lon)."""
    yc = y_vec - float(np.mean(y_vec))
    pen = max(0.0, float(ridge_lam)) * float(len(y_vec))
    ss_2d = np.empty((n_lats, n_lons), dtype=np.float64)
    for r0 in range(0, n_lats, 64):
        r1 = min(n_lats, r0 + 64)
        g_b = block_fn(r0, r1)  # shape (r1 - r0, len(y_vec), n_lons)
        gc_b = g_b - np.mean(g_b, axis=1, keepdims=True)
        gg_b = np.sum(gc_b * gc_b, axis=1)
        bh_b = np.maximum(0.0, np.sum(yc[None, :, None] * gc_b, axis=1) / (gg_b + pen + 1e-9))
        if max_b > 0.0:
            bh_b = np.minimum(float(max_b), bh_b)
        res_b = yc[None, :, None] - bh_b[:, None, :] * gc_b
        ss_2d[r0:r1] = np.sum(res_b * res_b, axis=1) + (pen * (bh_b * bh_b) if pen > 0.0 else 0.0)
    s_min = float(np.min(ss_2d))
    dof = max(1.0, float(len(y_vec) - 2))
    sig2_floor = max(1.0e-6, min(float(min_sig2), 0.0025 * float(np.var(yc)) + 1.0e-6)) if sharp_edge else float(min_sig2)
    return -0.5 * weight * (ss_2d - s_min) / max(sig2_floor, s_min / dof)


def _diurnal_1090_template(tau: np.ndarray) -> np.ndarray:
    """Evaluate the two-harmonic local solar hour-angle 1,090 MHz aviation traffic template."""
    return 0.80 * np.cos(tau - (14.0 / 12.0) * math.pi) - 0.20 * np.cos(2.0 * (tau - (3.25 / 12.0) * math.pi))


def solve_coldstart_nav(
    survey_json: str,
    passes: list[str] | None = None,
    no_satellites: bool = False,
    no_pilot: bool = False,
    natural_only: bool = False,
    hi_stack: str | None = None,
    beam_model: str = "baseline",
) -> dict:
    """Solve whole-Earth single-receiver coordinates and hemisphere from orbital and natural sky observables."""
    all_files = list(dict.fromkeys([survey_json, *(passes or [])]))
    if no_satellites:
        valid_passes: list[tuple[np.ndarray, np.ndarray, float]] = []
        project_drift = False
    else:
        extracted = [_extract_dominant_track_from_file(p, ignore_pilots=no_pilot) for p in all_files]
        valid_passes = [(t, f, fr) for t, f, fr, _ in extracted if len(t) >= 8]
        valid_passes.sort(key=lambda x: float(x[0][0]))
        any_live_pilots = any(hp for t, _, _, hp in extracted if len(t) >= 8)
        project_drift = no_pilot or (not any_live_pilots)

    iono_epochs: list[dict] = []
    hi_epochs: list[dict] = []
    hi_stack_meta: dict = {}
    cand_hi_stack = pathlib.Path(hi_stack) if hi_stack else pathlib.Path(survey_json).with_name("hi_21cm_stack.npz")
    if cand_hi_stack.is_file():
        hi_stack_eps, hi_stack_meta = _extract_sidereal_hi_epochs_from_stack(cand_hi_stack)
    else:
        hi_stack_eps = []
    for fp in all_files:
        iono_epochs.extend(_extract_iono_epochs_from_file(fp))
        if not hi_stack_meta:
            hi_epochs.extend(_extract_hi_epochs_from_file(fp))
    if hi_stack_eps:
        hi_epochs.extend(hi_stack_eps)
    iono_epochs.sort(key=lambda e: float(e.get("utc", 0.0)))
    hi_epochs.sort(key=lambda e: float(e.get("t", e.get("utc", 0.0))))

    lats = np.linspace(-80.0, 80.0, 641)
    lons = np.linspace(-180.0, 179.75, 1440)

    ll_lat_1d = np.zeros_like(lats)
    ll_j3_hemi = np.zeros_like(lats)
    ll_self_sso_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    used_self_2d = False
    leo_meta: dict = {"used_passes": 0, "clusters_used": 0, "crystal_free_drift_projected": bool(project_drift)}
    if len(valid_passes) >= 2:
        t_best_arc, f_best_arc, fr_best = max(valid_passes, key=lambda x: float(x[0][-1] - x[0][0]))
        f_sc_best = 1.0 if abs(fr_best - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, fr_best / 1_626_250_000.0)
        t_b0 = t_best_arc - t_best_arc[0]
        tb_mid = 0.5 * float(t_b0[-1])
        d_lim0 = (15.0 if project_drift else 0.01) * f_sc_best
        s_init = solve_nls(
            lambda p: spherical_shell_doppler(t_b0, float(p[0]), float(p[1]), float(p[2]), fr_best, float(p[3]), df1_hz_s=(float(p[4]) if project_drift else 0.0), t_mid=tb_mid) - f_best_arc,
            np.array([tb_mid, 0.05, 800.0, float(np.median(f_best_arc) - fr_best), 0.0]),
            [-200.0, 0.0001, 400.0, -120000.0, -d_lim0],
            [350.0, 0.45, 1600.0, 120000.0, +d_lim0],
            soft_scale=max(3.5, 35.0 * f_sc_best),
        )
        h_seed = float(np.clip(s_init.x[2], 450.0, 1450.0))
        _, n_bar_seed, gam_seed, _, _ = j2_secular_rates(h_seed, 86.0)

        # Intra-window coplanar Walker pearl clusters (<= 70 min, L-band >= 900 MHz shared-band constellations)
        raw_clusters: list[list[tuple[np.ndarray, np.ndarray, float]]] = []
        for vp in valid_passes:
            if vp[2] < 900_000_000.0:
                continue
            if raw_clusters and float(vp[0][0] - raw_clusters[-1][0][0][0]) <= 4200.0 and abs(vp[2] - raw_clusters[-1][0][2]) <= 0.03 * raw_clusters[-1][0][2]:
                raw_clusters[-1].append(vp)
            else:
                raw_clusters.append([vp])

        def _single_pass_branch(vp: tuple[np.ndarray, np.ndarray, float]) -> tuple[int, float, float]:
            tk0 = vp[0] - vp[0][0]
            fk0, fr0 = vp[1], vp[2]
            rms_br = []
            for br_i in (0, 1):
                rc_p, us_p = orbital_tangent_seed(38.0, 86.0, br_i)
                sol_p = solve_nls(
                    lambda x: _project_pass_nuisance(tk0, eci_rotating_doppler(tk0, float(x[1]), float(x[0]), h_seed, 0.0, fr0, 38.0, inc_deg=86.0)[0] - fk0, project_drift, f_ref=fr0),
                    np.array([rc_p, us_p]),
                    [rc_p - 0.65, -2.0 * np.pi],
                    [rc_p + 0.65, 2.0 * np.pi],
                    max_nfev=35,
                )
                rms_br.append(float(np.sqrt(np.mean(sol_p.fun ** 2))))
            win_b = 0 if rms_br[0] <= rms_br[1] else 1
            return win_b, rms_br[win_b], rms_br[1 - win_b]

        coplanar_clusters: list[tuple[float, list[tuple[np.ndarray, np.ndarray, float]]]] = []
        self_orbit_flags: list[bool] = []
        for cl_p in raw_clusters:
            if len(cl_p) == 2:
                tc0 = float(cl_p[0][0][0])
                coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in cl_p]))
                self_orbit_flags.append(False)
            elif len(cl_p) >= 3:
                tags = [_single_pass_branch(vp) for vp in cl_p]
                g0 = [vp for vp, tg in zip(cl_p, tags) if tg[0] == 0]
                g1 = [vp for vp, tg in zip(cl_p, tags) if tg[0] == 1]
                confident_split = all(tg[1] < 0.85 * tg[2] for tg in tags)
                if confident_split and len(g0) >= 2 and len(g1) >= 2:
                    for grp in (g0, g1):
                        tc0 = float(grp[0][0][0])
                        coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in grp]))
                        self_orbit_flags.append(False)
                elif confident_split and len(g0) >= 2 and len(g1) == 1:
                    tc0 = float(g0[0][0][0])
                    coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in g0]))
                    self_orbit_flags.append(False)
                elif confident_split and len(g1) >= 2 and len(g0) == 1:
                    tc0 = float(g1[0][0][0])
                    coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in g1]))
                    self_orbit_flags.append(False)
                else:
                    tc0 = float(cl_p[0][0][0])
                    coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in cl_p]))
                    self_orbit_flags.append(False)

        # Consecutive-orbit same-spacecraft self-coplanar pairing (n_pearls == 1, single LEO revolution on matching carrier)
        def _has_keplerian_scurve(vp_item: tuple[np.ndarray, np.ndarray, float]) -> bool:
            tk_v, fk_v, fr_v = vp_item
            fsc_v = max(0.05, float(fr_v) / 1_626_250_000.0)
            if abs(float(fk_v[-1] - fk_v[0])) < max(350.0, 2800.0 * fsc_v):
                return False
            curv_v = _project_pass_nuisance(tk_v - float(tk_v[0]), fk_v - float(np.median(fk_v)), True, f_ref=float(fr_v))
            return float(np.sqrt(np.mean(curv_v * curv_v))) >= max(10.0, 80.0 * fsc_v)

        used_self_idx: set[int] = set()
        for dt_lo_s, dt_hi_s in ((5100.0, 6650.0),):
            for i_vp in range(len(valid_passes)):
                if valid_passes[i_vp][2] >= 900_000_000.0 and coplanar_clusters:
                    break
                if i_vp in used_self_idx or not _has_keplerian_scurve(valid_passes[i_vp]):
                    continue
                ti_0 = float(valid_passes[i_vp][0][0])
                fi_med = float(np.median(valid_passes[i_vp][1]))
                fri = float(valid_passes[i_vp][2])
                f_sc_i = max(0.05, fri / 1_626_250_000.0)
                cand_js: list[tuple[float, int]] = []
                for j_vp in range(i_vp + 1, len(valid_passes)):
                    if j_vp in used_self_idx:
                        continue
                    dt_ij = float(valid_passes[j_vp][0][0]) - ti_0
                    if dt_ij > dt_hi_s:
                        break
                    if dt_ij < dt_lo_s or not _has_keplerian_scurve(valid_passes[j_vp]):
                        continue
                    fj_med = float(np.median(valid_passes[j_vp][1]))
                    df_ij = abs(fj_med - fi_med)
                    if df_ij <= max(2400.0, 15000.0 * f_sc_i):
                        cand_js.append((df_ij, j_vp))
                if cand_js:
                    _, best_j_vp = min(cand_js, key=lambda x: x[0])
                    coplanar_clusters.append((ti_0, [(t - ti_0, f, fr) for t, f, fr in (valid_passes[i_vp], valid_passes[best_j_vp])]))
                    self_orbit_flags.append(True)
                    used_self_idx.update((i_vp, best_j_vp))

        if coplanar_clusters:
            order_cl = sorted(range(len(coplanar_clusters)), key=lambda idx: coplanar_clusters[idx][0])
            coplanar_clusters = [coplanar_clusters[idx] for idx in order_cl]
            self_orbit_flags = [self_orbit_flags[idx] for idx in order_cl]
        elif all(vp[2] >= 900_000_000.0 for vp in valid_passes[:2]):
            t0 = float(valid_passes[0][0][0])
            coplanar_clusters = [(t0, [(t - t0, f, fr) for t, f, fr in valid_passes[:2]])]
            self_orbit_flags = [False]

        if coplanar_clusters:
            cf_all = [
                closed_form_coldstart_seed(
                    cl_rp,
                    (820.0 if cl_rp[0][2] < 250_000_000.0 else (545.0 if cl_rp[0][2] < 900_000_000.0 else h_seed)),
                    iono_epochs,
                    project_drift=project_drift,
                    pearl_candidates=([1] if is_sf else ([6, 7, 8, 9, 10, 11, 12, 13, 14] if cl_rp[0][2] < 900_000_000.0 else None)),
                )
                for (_, cl_rp), is_sf in zip(coplanar_clusters, self_orbit_flags)
            ]
            if len(coplanar_clusters) > 18:
                ranked_cl = sorted(
                    range(len(coplanar_clusters)),
                    key=lambda idx: (0 if len(coplanar_clusters[idx][1]) >= 3 else 1, float(cf_all[idx]["chord_cap_consistency_err"])),
                )[:18]
                keep_idx = sorted(ranked_cl)
                coplanar_clusters = [coplanar_clusters[idx] for idx in keep_idx]
                self_orbit_flags = [self_orbit_flags[idx] for idx in keep_idx]
                cf_per_cluster = [cf_all[idx] for idx in keep_idx]
            else:
                cf_per_cluster = cf_all

            if len(cf_per_cluster) == 1:
                cf_seed = cf_per_cluster[0]
            else:
                c_pool = [c for (_, cl_rp), c in zip(coplanar_clusters, cf_per_cluster) if len(cl_rp) >= 3] or cf_per_cluster
                ws = np.array([1.0 / max(0.01, float(c["chord_cap_consistency_err"]) + 0.025) for c in c_pool], dtype=np.float64)
                ws /= np.sum(ws)
                n_vals = [int(c["n_pearls"]) for c in c_pool]
                n_cons = max(set(n_vals), key=lambda nv: float(np.sum(ws[[i for i, v in enumerate(n_vals) if v == nv]])))
                cf_seed = {
                    "h_km": round(float(np.median([c["h_km"] for c in c_pool])), 1),
                    "n_pearls": int(n_cons),
                    "inc_deg": round(float(np.median([c["inc_deg"] for c in c_pool])), 2),
                    "abs_lat_deg": round(float(np.median([c["abs_lat_deg"] for c in c_pool])), 2),
                    "chord_cap_consistency_err": round(float(np.median([c["chord_cap_consistency_err"] for c in c_pool])), 5),
                    "spherical_triangle_lons": c_pool[-1]["spherical_triangle_lons"],
                }

            any_vhf_uhf_cl = any(cl_rp[0][2] < 900_000_000.0 for _, cl_rp in coplanar_clusters)
            inc_cf_clamped = float(np.clip(cf_seed["inc_deg"], (43.0 if any_vhf_uhf_cl else 48.0), 112.0))
            if any_vhf_uhf_cl:
                inc_candidates = [inc_cf_clamped, 98.5] if abs(inc_cf_clamped - 98.5) > 8.0 else [inc_cf_clamped]
            else:
                inc_candidates = [inc_cf_clamped, 86.0] if abs(inc_cf_clamped - 86.0) > 14.0 else [inc_cf_clamped]

            def _cluster_du_list(cl_rp: list[tuple[np.ndarray, np.ndarray, float]], n_pearls: int, inc_r: float) -> list[float]:
                if n_pearls == 1:
                    return [0.0] * len(cl_rp)
                ci = math.cos(inc_r)
                om_u_s = n_bar_seed * (1.0 + 3.0 * gam_seed * (4.0 * ci * ci - 1.0))
                raan_d_s = -3.0 * gam_seed * n_bar_seed * ci
                om_eff_inc = om_u_s - (OMEGA_EARTH - raan_d_s) * ci
                du_l = [0.0]
                for pk_idx in range(1, len(cl_rp)):
                    dt_mid = float(cl_rp[pk_idx][0][len(cl_rp[pk_idx][0]) // 2] - cl_rp[0][0][len(cl_rp[0][0]) // 2])
                    mp = max(pk_idx, int(round((om_eff_inc * dt_mid / (2.0 * math.pi)) * n_pearls)))
                    if len(du_l) > 1:
                        prev_m = int(round(-du_l[-1] * n_pearls / (2.0 * math.pi)))
                        mp = max(prev_m + 1, mp)
                    du_l.append(-mp * (2.0 * math.pi / n_pearls))
                return du_l

            def _varpro_cluster(p: np.ndarray, cl_rp: list[tuple[np.ndarray, np.ndarray, float]], lv: float, du_list: list[float]) -> np.ndarray:
                h_v, raan_v, u0_v, inc_v = float(p[0]), float(p[1]), float(p[2]), float(p[3])
                chunks = []
                for (tk, fk, fr_k), duk in zip(cl_rp, du_list):
                    fp0 = eci_rotating_doppler(tk, u0_v + duk, raan_v, h_v, 0.0, fr_k, lv, 0.0, inc_deg=inc_v)[0]
                    chunks.append(_project_pass_nuisance(tk, fp0 - fk, project_drift, f_ref=fr_k))
                return np.concatenate(chunks)

            def _eval_single_cluster(
                cl_rp: list[tuple[np.ndarray, np.ndarray, float]],
                lv: float,
                branches: list[int],
                pearl_list: list[int],
                inc_seeds: list[float],
                two_seeds: bool,
            ) -> tuple[float, int, float, float, int, float, float]:
                lr = math.radians(lv)
                fr0_c = float(cl_rp[0][2])
                h_init_c = 820.0 if fr0_c < 250_000_000.0 else (545.0 if fr0_c < 900_000_000.0 else h_seed)
                _, n_bar_c, _, _, _ = j2_secular_rates(h_init_c, 98.0)
                best_ss, best_n, best_h, best_inc, best_br = 1e18, pearl_list[0], h_init_c, inc_seeds[0], 0
                best_raan, best_u0 = 0.0, 0.0
                is_self_c = pearl_list == [1]
                eff_inc_seeds = (sorted({round(x, 2) for x in (*inc_seeds, (98.7 if fr0_c < 250_000_000.0 else 97.6))}) if is_self_c else inc_seeds)
                for inc_init in eff_inc_seeds:
                    inc_r = math.radians(inc_init)
                    t_inc = math.tan(inc_r)
                    if abs(t_inc) > 0.1 and abs(math.tan(lr) / t_inc) > 1.02:
                        continue
                    inc_lo_b = max(42.0, inc_init - 2.2) if (is_self_c and inc_init >= 94.0) else 42.0
                    inc_hi_b = min(125.0, inc_init + 2.2) if (is_self_c and inc_init >= 94.0) else 125.0
                    for br in branches:
                        r_center, u_seed = orbital_tangent_seed(lv, inc_init, br, clamp=0.97)
                        if is_self_c:
                            rs_seeds = [r_center - 0.22, r_center + 0.03]
                        else:
                            rs_seeds = [r_center - 0.05, r_center + 0.05] if two_seeds else [r_center + 0.03]
                        r_half = 0.85 if is_self_c else 0.75
                        u_seed_0 = u_seed - (n_bar_c * float(np.median(cl_rp[0][0])) if is_self_c else 0.0)
                        u_lo = (u_seed_0 - 0.65) if is_self_c else (-2.0 * np.pi)
                        u_hi = (u_seed_0 + 0.65) if is_self_c else (2.0 * np.pi)
                        for n_pearls in pearl_list:
                            du_list = _cluster_du_list(cl_rp, n_pearls, inc_r)
                            for rs in rs_seeds:
                                sol = solve_nls(
                                    lambda p: _varpro_cluster(p, cl_rp, lv, du_list),
                                    np.array([h_init_c, rs, u_seed_0, inc_init]),
                                    [380.0, r_center - r_half, u_lo, inc_lo_b],
                                    [1650.0, r_center + r_half, u_hi, inc_hi_b],
                                    max_nfev=70,
                                )
                                ss = float(np.sum(sol.fun ** 2))
                                if ss < best_ss:
                                    best_ss, best_n, best_h, best_inc, best_br = ss, n_pearls, float(sol.x[0]), float(sol.x[3]), br
                                    best_raan, best_u0 = float(sol.x[1]), float(sol.x[2])
                return best_ss, best_n, best_h, best_inc, best_br, best_raan, best_u0

            coarse_lats = sorted({round(float(x), 1) for x in [*np.arange(2.0, 77.0, 6.0), max(2.0, min(76.0, cf_seed["abs_lat_deg"]))]})

            if any(self_orbit_flags):
                # 2D (lat, lon) branch-marginalized likelihood over ascending and descending consecutive-orbit VHF/UHF pairs
                lats_g_abs = np.arange(3.0, 76.6, 3.5)
                lats_g_signed = np.concatenate([-lats_g_abs[::-1], lats_g_abs])
                ll_grid_2d = np.zeros((len(lats_g_signed), len(lons)), dtype=np.float64)
                win_brs_2d: list[int] = []
                win_hs_2d: list[float] = []
                win_incs_2d: list[float] = []
                ss_sum_2d = 0.0
                nt_sum_2d = 0
                kept_cl_2d = 0
                for (tc_cl, cl_rp), is_sf in zip(coplanar_clusters, self_orbit_flags):
                    fr_c0 = float(cl_rp[0][2])
                    btag_c = "137m" if fr_c0 < 250_000_000.0 else "436m"
                    f_sc_c = max(0.05, fr_c0 / 1_626_250_000.0)
                    h_s_c = 820.0 if btag_c == "137m" else 545.0
                    i_s_c = 98.7 if btag_c == "137m" else 97.6
                    _, nb_c, _, _, rdot_c = j2_secular_rates(h_s_c, i_s_c)
                    t_mid_0 = float(np.median(cl_rp[0][0]))
                    dt_span_c = max(0.0, float(np.median(cl_rp[-1][0])) - t_mid_0)
                    is_m2_c = is_sf and dt_span_c >= 8500.0
                    drc_mid_c = (-0.5 * (OMEGA_EARTH - rdot_c) * dt_span_c) if is_m2_c else -0.22
                    tau_c_row = local_solar_hour_angle(np.array([[tc_cl]], dtype=np.float64), lons[None, :])[0]
                    p_lst_c = [1] if is_sf else [6, 7, 8, 9, 10, 11, 12]
                    rows_br: list[list[tuple[float, float, float, float]]] = []
                    min_ss_c = 1e18
                    best_meta_c = (1e18, 0, h_s_c, i_s_c)
                    for lv_s in lats_g_signed:
                        inc_lo_c = max(43.0, abs(float(lv_s)) - 15.0)
                        inc_hi_c = min((102.5 if fr_c0 < 900_000_000.0 else 115.0), 180.0 - max(0.0, abs(float(lv_s)) - 15.0))
                        if inc_lo_c >= inc_hi_c - 1.0:
                            rows_br.append([])
                            continue
                        inc_seeds_c = [i_s_c] if abs(math.tan(math.radians(float(lv_s))) / math.tan(math.radians(i_s_c))) <= 0.98 else []
                        if not inc_seeds_c:
                            rows_br.append([])
                            continue
                        br_opts = []
                        for br_c in (0, 1):
                            best_br_c = (1e18, 0.0, h_s_c, i_s_c)
                            for ic_seed in inc_seeds_c:
                                _, nb_ic, _, _, rdot_ic = j2_secular_rates(h_s_c, ic_seed)
                                drc_ic = (-0.5 * (OMEGA_EARTH - rdot_ic) * dt_span_c) if is_m2_c else -0.22
                                rc0_c, us0_c = orbital_tangent_seed(float(lv_s), ic_seed, br_c, clamp=0.97)
                                u0_c = us0_c - nb_ic * t_mid_0
                                rc_lo_c = (rc0_c + drc_ic - 0.45) if is_m2_c else (rc0_c - 0.65)
                                rc_hi_c = (rc0_c + 0.35) if is_m2_c else (rc0_c + 0.65)
                                ic_lo_s = inc_lo_c
                                ic_hi_s = inc_hi_c
                                if ic_lo_s >= ic_hi_s - 0.2:
                                    continue
                                for np_c in p_lst_c:
                                    du_c = _cluster_du_list(cl_rp, np_c, math.radians(ic_seed))
                                    for drc_c in ((drc_ic, +0.02) if is_sf else (+0.02,)):
                                        sol_c = solve_nls(
                                            lambda p: _varpro_cluster(p, cl_rp, float(lv_s), du_c),
                                            np.array([h_s_c, rc0_c + drc_c, u0_c, float(np.clip(ic_seed, ic_lo_s + 0.05, ic_hi_s - 0.05))]),
                                            [400.0, rc_lo_c, u0_c - 0.65, ic_lo_s],
                                            [1200.0, rc_hi_c, u0_c + 0.65, ic_hi_s],
                                            max_nfev=55,
                                        )
                                        ss_c = float(np.sum(sol_c.fun ** 2))
                                        if ss_c < best_br_c[0]:
                                            best_br_c = (ss_c, float(sol_c.x[1]), float(sol_c.x[0]), float(sol_c.x[3]))
                            if best_br_c[0] < 1e17:
                                br_opts.append((br_c, *best_br_c))
                                if best_br_c[0] < min_ss_c:
                                    min_ss_c = best_br_c[0]
                                    best_meta_c = (best_br_c[0], br_c, best_br_c[2], best_br_c[3])
                        rows_br.append(br_opts)
                    nt_c = sum(len(x[1]) for x in cl_rp)
                    rms_c = math.sqrt(min_ss_c / max(1, nt_c))
                    if rms_c > max(8.5, 65.0 * f_sc_c):
                        continue
                    kept_cl_2d += 1
                    ss_sum_2d += min_ss_c
                    nt_sum_2d += nt_c
                    win_brs_2d.append(int(best_meta_c[1]))
                    win_hs_2d.append(float(best_meta_c[2]))
                    win_incs_2d.append(float(best_meta_c[3]))
                    sig2_c = max((1.5 if btag_c == "137m" else 3.0) ** 2, min_ss_c / max(1, nt_c - 6))
                    surf_c = np.full((len(lats_g_signed), len(lons)), -200.0, dtype=np.float64)
                    has_diurnal_nat_sky_co = (
                        len(iono_epochs) >= 10
                        and (float(iono_epochs[-1].get("utc", 0.0)) - float(iono_epochs[0].get("utc", 0.0))) >= 3600.0
                        and any(isinstance(e.get("iris_bands"), list) or isinstance(e.get("vlf"), dict) for e in iono_epochs)
                    )
                    for li_s, br_opts in enumerate(rows_br):
                        if not br_opts:
                            continue
                        row_acc = np.full(len(lons), -200.0, dtype=np.float64)
                        for _, ss_b, raan_b, _, inc_b in br_opts:
                            ll_d = -0.5 * (ss_b - min_ss_c) / sig2_c
                            if ll_d < -60.0:
                                continue
                            ll_lt = (
                                _sso_ltan_log_prior(tau_c_row + raan_b, btag_c, sharp=False)
                                if (not has_diurnal_nat_sky_co and 94.0 <= inc_b <= 104.5)
                                else np.zeros_like(tau_c_row)
                            )
                            row_acc = np.logaddexp(row_acc, ll_d + ll_lt)
                        surf_c[li_s] = row_acc
                    ll_grid_2d += surf_c - float(np.max(surf_c))
                if kept_cl_2d >= 1:
                    used_self_2d = True
                    for col_j in range(len(lons)):
                        ll_self_sso_2d[:, col_j] = np.interp(lats, lats_g_signed, ll_grid_2d[:, col_j], left=-200.0, right=-200.0)
                    ib_2d, _ = np.unravel_index(int(np.argmax(ll_self_sso_2d)), ll_self_sso_2d.shape)
                    leo_meta = {
                        "used_passes": nt_sum_2d and sum(len(cl_rp) for _, cl_rp in coplanar_clusters[:kept_cl_2d]),
                        "clusters_used": kept_cl_2d,
                        "orbital_branches": ["ascending" if b == 0 else "descending" for b in win_brs_2d],
                        "orbital_branch": "ascending" if win_brs_2d[0] == 0 else "descending",
                        "best_abs_lat_deg": round(abs(float(lats[ib_2d])), 3),
                        "fitted_n_pearls": 1,
                        "fitted_h_km": round(float(np.median(win_hs_2d)), 1),
                        "fitted_inc_deg": round(float(np.median(win_incs_2d)), 2),
                        "rms_hz": round(math.sqrt(ss_sum_2d / max(1, nt_sum_2d)), 2),
                        "closed_form_seed": cf_seed,
                    }
            elif len(coplanar_clusters) == 1:
                cl_rp0 = coplanar_clusters[0][1]
                is_sf0 = self_orbit_flags[0]
                p_list0 = [1] if is_sf0 else ([6, 7, 8, 9, 10, 11, 12, 13, 14] if cl_rp0[0][2] < 900_000_000.0 else [9, 10, 11, 12, 13, 14])
                coarse = [(lv, *_eval_single_cluster(cl_rp0, lv, [0, 1], p_list0, inc_candidates, is_sf0)) for lv in coarse_lats]
                best_c = min(coarse, key=lambda x: x[1])
                pk_c, win_n, win_inc, win_br = best_c[0], best_c[2], float(np.clip(best_c[4], 43.0, 120.0)), best_c[5]
                near_pearls = [1] if is_sf0 else sorted({max((6 if cl_rp0[0][2] < 900_000_000.0 else 8), win_n - 1), win_n, min(16, win_n + 1)})
                med = [(float(lv), *_eval_single_cluster(cl_rp0, float(lv), [win_br], near_pearls, [win_inc], True)) for lv in np.arange(max(1.0, pk_c - 6.0), min(80.0, pk_c + 6.5), 1.0)]
                pk_m = min(med, key=lambda x: x[1])[0]
                fine = [(float(lv), *_eval_single_cluster(cl_rp0, float(lv), [win_br], near_pearls, [win_inc], True)) for lv in np.arange(max(0.5, pk_m - 2.0), min(80.0, pk_m + 2.25), 0.5)]
                merged = sorted({round(r[0], 2): r for r in (coarse + med + fine)}.values(), key=lambda x: x[0])
                lat_p = np.array([r[0] for r in merged])
                ss_p = np.array([r[1] for r in merged])
                best_r = min(merged, key=lambda x: x[1])
                nt = sum(len(x[1]) for x in cl_rp0)
                rms_0 = math.sqrt(best_r[1] / max(1, nt))
                f_sc0 = 1.0 if abs(cl_rp0[0][2] - 1_626_250_000.0) <= 60_000_000.0 else max(0.05, cl_rp0[0][2] / 1_626_250_000.0)
                if cl_rp0[0][2] >= 900_000_000.0 or rms_0 <= max(10.0, 85.0 * f_sc0):
                    dof = max(1, nt - (4 + len(cl_rp0)))
                    ll_lat_1d = np.interp(np.abs(lats), lat_p, -0.5 * (ss_p - best_r[1]) / max(1.0 * f_sc0 * f_sc0, best_r[1] / dof))
                    leo_meta = {
                        "used_passes": len(cl_rp0),
                        "clusters_used": 1,
                        "orbital_branch": "ascending" if win_br == 0 else "descending",
                        "best_abs_lat_deg": round(best_r[0], 2),
                        "fitted_n_pearls": int(best_r[2]),
                        "fitted_h_km": round(best_r[3], 1),
                        "fitted_inc_deg": round(best_r[4], 2),
                        "rms_hz": round(rms_0, 2),
                        "closed_form_seed": cf_seed,
                    }
            else:
                all_frs = [cl_rp[0][2] for _, cl_rp in coplanar_clusters]
                heterogeneous_shells = any(self_orbit_flags) or (max(all_frs) / max(1.0, min(all_frs)) > 1.25)
                if heterogeneous_shells:
                    # Per-shell (h_i, inc_i) profile likelihood across heterogeneous orbital shells
                    per_cl_p_lists = [[1] if is_sf else [6, 7, 8, 9, 10, 11, 12, 13, 14] for is_sf in self_orbit_flags]
                    per_cl_coarse = [
                        [(lv, *_eval_single_cluster(cl_rp, lv, [0, 1], p_lst, inc_candidates, (p_lst == [1]))) for lv in coarse_lats]
                        for (_, cl_rp), p_lst in zip(coplanar_clusters, per_cl_p_lists)
                    ]
                    cl_mins = [min(c_grid, key=lambda x: x[1]) for c_grid in per_cl_coarse]
                    keep_h = []
                    for idx_h, ((_, cl_rp), cm) in enumerate(zip(coplanar_clusters, cl_mins)):
                        nt_h = sum(len(x[1]) for x in cl_rp)
                        rms_h = math.sqrt(cm[1] / max(1, nt_h))
                        f_sch = max(0.05, cl_rp[0][2] / 1_626_250_000.0)
                        if rms_h <= max(10.0, 85.0 * f_sch):
                            keep_h.append(idx_h)
                    if not keep_h:
                        keep_h = list(range(len(coplanar_clusters)))
                    coplanar_clusters = [coplanar_clusters[i] for i in keep_h]
                    self_orbit_flags = [self_orbit_flags[i] for i in keep_h]
                    per_cl_coarse = [per_cl_coarse[i] for i in keep_h]
                    cl_mins = [cl_mins[i] for i in keep_h]
                    sig2_h = []
                    for (_, cl_rp), cm in zip(coplanar_clusters, cl_mins):
                        nt_c = sum(len(x[1]) for x in cl_rp)
                        f_sch = max(0.05, cl_rp[0][2] / 1_626_250_000.0)
                        sig2_h.append(max(max(1.2, 9.0 * f_sch * f_sch), cm[1] / max(1, nt_c - 6)))
                    coarse_chi2 = [
                        (coarse_lats[idx_l], sum(per_cl_coarse[c_i][idx_l][1] / sig2_h[c_i] for c_i in range(len(coplanar_clusters))))
                        for idx_l in range(len(coarse_lats))
                    ]
                    pk_c = min(coarse_chi2, key=lambda x: x[1])[0]
                    fine_lats_h = np.arange(max(1.0, pk_c - 6.0), min(79.0, pk_c + 6.5), 0.5)
                    chi2_fh = np.zeros_like(fine_lats_h)
                    for c_i, ((_, cl_rp), cm, is_sf) in enumerate(zip(coplanar_clusters, cl_mins, self_orbit_flags)):
                        br_i = [int(cm[5])]
                        inc_i = [float(np.clip(cm[4], 43.0, 120.0))]
                        pl_i = [1] if is_sf else sorted({max(6, int(cm[2]) - 1), int(cm[2]), min(16, int(cm[2]) + 1)})
                        for l_i, lv_f in enumerate(fine_lats_h):
                            ss_v = _eval_single_cluster(cl_rp, float(lv_f), br_i, pl_i, inc_i, True)[0]
                            chi2_fh[l_i] += ss_v / sig2_h[c_i]
                    idx_bh = int(np.argmin(chi2_fh))
                    best_lat_h = float(fine_lats_h[idx_bh])
                    if 0 < idx_bh < len(chi2_fh) - 1 and (chi2_fh[idx_bh - 1] - 2.0 * chi2_fh[idx_bh] + chi2_fh[idx_bh + 1]) > 1e-9:
                        best_lat_h += 0.5 * parabolic_peak_offset(chi2_fh[idx_bh - 1], chi2_fh[idx_bh], chi2_fh[idx_bh + 1])
                    ll_lat_1d = np.interp(np.abs(lats), fine_lats_h, -0.5 * (chi2_fh - float(chi2_fh[idx_bh])), left=-250.0, right=-250.0)
                    nt_all_h = sum(len(x[1]) for _, cl_rp in coplanar_clusters for x in cl_rp)
                    ss_all_h = sum(cm[1] for cm in cl_mins)
                    leo_meta = {
                        "used_passes": sum(len(cl_rp) for _, cl_rp in coplanar_clusters),
                        "clusters_used": len(coplanar_clusters),
                        "orbital_branches": ["ascending" if int(cm[5]) == 0 else "descending" for cm in cl_mins],
                        "orbital_branch": "ascending" if int(cl_mins[0][5]) == 0 else "descending",
                        "best_abs_lat_deg": round(best_lat_h, 3),
                        "fitted_n_pearls": int(cl_mins[0][2]),
                        "fitted_h_km": round(float(np.median([cm[3] for cm in cl_mins])), 1),
                        "fitted_inc_deg": round(float(np.median([cm[4] for cm in cl_mins])), 2),
                        "rms_hz": round(math.sqrt(ss_all_h / max(1, nt_all_h)), 2),
                        "closed_form_seed": cf_seed,
                    }
                else:
                    # Multi-plane joint Walker constellation inversion across K >= 2 orbital planes
                    pearl_coarse = sorted({max(8, cf_seed["n_pearls"] - 1), cf_seed["n_pearls"], min(16, cf_seed["n_pearls"] + 1), 11, 12})
                    per_cl_coarse = [
                        [(lv, *_eval_single_cluster(cl_rp, lv, [0, 1], pearl_coarse, inc_candidates, False)) for lv in coarse_lats]
                        for _, cl_rp in coplanar_clusters
                    ]
                    cl_mins = [min(c_grid, key=lambda x: x[1]) for c_grid in per_cl_coarse]

                    # Filter out residual mixed/corrupted clusters (rms > 85 Hz) and balance ascending vs descending planes
                    cl_qual = []
                    for idx_q, ((tc_q, cl_rp), cm) in enumerate(zip(coplanar_clusters, cl_mins)):
                        nt_q = sum(len(x[1]) for x in cl_rp)
                        rms_q = math.sqrt(cm[1] / max(1, nt_q))
                        cl_qual.append((rms_q, idx_q, int(cm[5])))
                    good_idx = [idx_q for rms_q, idx_q, _ in cl_qual if rms_q <= 85.0]
                    if len(good_idx) < 2:
                        good_idx = [idx_q for _, idx_q, _ in sorted(cl_qual)[:2]]
                    if len(good_idx) > 6:
                        asc_g = [idx_q for _, idx_q, br_q in sorted(cl_qual) if idx_q in good_idx and br_q == 0]
                        dsc_g = [idx_q for _, idx_q, br_q in sorted(cl_qual) if idx_q in good_idx and br_q == 1]
                        picked = asc_g[:3] + dsc_g[:3]
                        if len(picked) < 6:
                            for _, idx_q, _ in sorted(cl_qual):
                                if idx_q in good_idx and idx_q not in picked:
                                    picked.append(idx_q)
                                if len(picked) >= 6:
                                    break
                        good_idx = sorted(picked)
                    else:
                        good_idx = sorted(good_idx)
                    all_j3_clusters = [(coplanar_clusters[i], int(cl_mins[i][5]), max(9.0, cl_mins[i][1] / max(1, sum(len(x[1]) for x in coplanar_clusters[i][1]) - (4 + len(coplanar_clusters[i][1]))))) for i in good_idx]

                    coplanar_clusters = [coplanar_clusters[i] for i in good_idx]
                    per_cl_coarse = [per_cl_coarse[i] for i in good_idx]
                    cl_mins = [cl_mins[i] for i in good_idx]

                    sig2_cl = []
                    for (_, cl_rp), cm in zip(coplanar_clusters, cl_mins):
                        nt_c = sum(len(x[1]) for x in cl_rp)
                        dof_c = max(1, nt_c - (4 + len(cl_rp)))
                        sig2_cl.append(max(9.0, cm[1] / dof_c))
                    win_brs = [int(cm[5]) for cm in cl_mins]
                    n_votes = [int(cm[2]) for cm in cl_mins]
                    win_n = max(set(n_votes), key=n_votes.count)
                    win_inc = float(np.clip(np.median([cm[4] for cm in cl_mins]), 45.0, 120.0))
                    win_h = float(np.median([cm[3] for cm in cl_mins]))

                    coarse_chi2 = [
                        (coarse_lats[idx_l], sum(per_cl_coarse[c_i][idx_l][1] / sig2_cl[c_i] for c_i in range(len(coplanar_clusters))))
                        for idx_l in range(len(coarse_lats))
                    ]
                    pk_c = min(coarse_chi2, key=lambda x: x[1])[0]
                    near_pearls = sorted({max(8, win_n - 1), win_n, min(16, win_n + 1)})

                    def _eval_joint_multiplane(
                        lv: float,
                        marginalize_sk: bool = False,
                        pearl_cands: list[int] | None = None,
                    ) -> tuple[float, int, float, float, list[float], float]:
                        lr = math.radians(lv)
                        best_j = (1e18, win_n, win_h, win_inc, [0.0] * len(coplanar_clusters), 1e18)
                        inc_r0 = math.radians(win_inc)
                        t_inc0 = math.tan(inc_r0)
                        if abs(t_inc0) > 0.1 and abs(math.tan(lr) / t_inc0) > 1.02:
                            return best_j
                        sin_lam0 = float(np.clip(math.tan(lr) / t_inc0 if abs(t_inc0) > 0.1 else 0.0, -0.97, 0.97))
                        lam0_asc = math.asin(sin_lam0)
                        u0_asc = math.atan2(
                            math.cos(lr) * math.cos(inc_r0) * math.sin(lam0_asc) + math.sin(lr) * math.sin(inc_r0),
                            math.cos(lr) * math.cos(lam0_asc),
                        )
                        for n_cand in (pearl_cands or near_pearls):
                            x0_j = [win_h, win_inc]
                            lo_j = [380.0, 42.0]
                            hi_j = [1650.0, 125.0]
                            du_per_cl = []
                            for c_i, (_, cl_rp) in enumerate(coplanar_clusters):
                                du_per_cl.append(_cluster_du_list(cl_rp, n_cand, inc_r0))
                                if win_brs[c_i] == 0:
                                    rc_i, us_i = -lam0_asc, u0_asc
                                else:
                                    rc_i, us_i = math.pi + lam0_asc, math.pi - u0_asc
                                x0_j.extend([rc_i, us_i])
                                lo_j.extend([rc_i - 0.75, -2.0 * np.pi])
                                hi_j.extend([rc_i + 0.75, 2.0 * np.pi])

                            def _joint_mp_res(p: np.ndarray) -> np.ndarray:
                                hv, iv = float(p[0]), float(p[1])
                                out_c = []
                                for c_i, (_, cl_rp) in enumerate(coplanar_clusters):
                                    rv_c, uv_c = float(p[2 + 2 * c_i]), float(p[3 + 2 * c_i])
                                    inv_sig = 1.0 / math.sqrt(sig2_cl[c_i])
                                    for (tk, fk, fr_k), duk in zip(cl_rp, du_per_cl[c_i]):
                                        fp0 = eci_rotating_doppler(tk, uv_c + duk, rv_c, hv, 0.0, fr_k, lv, 0.0, inc_deg=iv)[0]
                                        out_c.append(_project_pass_nuisance(tk, fp0 - fk, project_drift) * inv_sig)
                                return np.concatenate(out_c)

                            sol_j = solve_nls(_joint_mp_res, np.array(x0_j), lo_j, hi_j, max_nfev=85)
                            hv_opt, iv_opt = float(sol_j.x[0]), float(sol_j.x[1])
                            raans_opt = [float(sol_j.x[2 + 2 * c_i]) for c_i in range(len(coplanar_clusters))]

                            if marginalize_sk:
                                # Block-diagonal Bayesian marginalization over +/-0.07 deg satellite station-keeping boxes
                                chi2_v = 0.0
                                raw_ss_sum = 0.0
                                raans_sk = []
                                for c_i, (_, cl_rp) in enumerate(coplanar_clusters):
                                    rv0, uv0 = float(sol_j.x[2 + 2 * c_i]), float(sol_j.x[3 + 2 * c_i])
                                    m_ex = len(cl_rp) - 1
                                    inv_sig = 1.0 / math.sqrt(sig2_cl[c_i])

                                    def _cl_sk_res(psk: np.ndarray) -> np.ndarray:
                                        r_c, u_c = float(psk[0]), float(psk[1])
                                        pts_c = []
                                        for k_i, ((tk, fk, fr_k), duk) in enumerate(zip(cl_rp, du_per_cl[c_i])):
                                            d_sk = 0.0 if k_i == 0 else float(psk[1 + k_i])
                                            fp0 = eci_rotating_doppler(tk, u_c + duk + d_sk, r_c, hv_opt, 0.0, fr_k, lv, 0.0, inc_deg=iv_opt)[0]
                                            pts_c.append(_project_pass_nuisance(tk, fp0 - fk, project_drift) * inv_sig)
                                        pen_sk = (psk[2:] / 0.0012) * (25.0 * inv_sig)
                                        return np.concatenate([*pts_c, pen_sk])

                                    sol_sk = solve_nls(
                                        _cl_sk_res,
                                        np.array([rv0, uv0, *([0.0] * m_ex)]),
                                        [rv0 - 0.4, -2.0 * np.pi, *([-0.0045] * m_ex)],
                                        [rv0 + 0.4, 2.0 * np.pi, *([+0.0045] * m_ex)],
                                        max_nfev=50,
                                    )
                                    n_pts_c = sum(len(x[1]) for x in cl_rp)
                                    chi2_v += float(np.sum(sol_sk.fun ** 2))
                                    raw_ss_sum += float(np.sum((sol_sk.fun[:n_pts_c] ** 2) * sig2_cl[c_i]))
                                    raans_sk.append(float(sol_sk.x[0]))
                                raans_opt = raans_sk
                            else:
                                chi2_v = float(np.sum(sol_j.fun ** 2))
                                raw_ss_sum = 0.0
                                idx_off = 0
                                for c_i, (_, cl_rp) in enumerate(coplanar_clusters):
                                    n_pts_c = sum(len(x[1]) for x in cl_rp)
                                    seg_f = sol_j.fun[idx_off : idx_off + n_pts_c]
                                    raw_ss_sum += float(np.sum((seg_f ** 2) * sig2_cl[c_i]))
                                    idx_off += n_pts_c

                            if chi2_v < best_j[0]:
                                best_j = (chi2_v, n_cand, hv_opt, iv_opt, raans_opt, raw_ss_sum)
                        return best_j

                    med_j = [(float(lv), *_eval_joint_multiplane(float(lv), False)) for lv in np.arange(max(1.0, pk_c - 6.0), min(80.0, pk_c + 6.5), 1.0)]
                    best_med_j = min(med_j, key=lambda x: x[1])
                    pk_m, win_med_n = best_med_j[0], [int(best_med_j[2])]
                    fine_j = [(float(lv), *_eval_joint_multiplane(float(lv), True, win_med_n)) for lv in np.arange(max(0.5, pk_m - 2.0), min(80.0, pk_m + 2.25), 0.25)]
                    best_rj = min(fine_j, key=lambda x: x[1])
                    lat_p = np.array([r[0] for r in fine_j])
                    chi2_p = np.array([r[1] for r in fine_j])
                    ll_lat_1d = np.interp(np.abs(lats), lat_p, -0.5 * (chi2_p - best_rj[1]), left=-250.0, right=-250.0)

                    # Parabolic vertex refinement of best_abs_lat_deg
                    idx_b = int(np.argmin(chi2_p))
                    best_lat_cont = float(best_rj[0])
                    if 0 < idx_b < len(chi2_p) - 1 and (chi2_p[idx_b - 1] - 2.0 * chi2_p[idx_b] + chi2_p[idx_b + 1]) > 1e-9:
                        best_lat_cont = float(lat_p[idx_b]) + 0.25 * parabolic_peak_offset(chi2_p[idx_b - 1], chi2_p[idx_b], chi2_p[idx_b + 1])

                    a_opt, _, _, _, raan_dot_opt = j2_secular_rates(best_rj[3], best_rj[4])
                    e_j3_true = -(WGS84_J3 / (2.0 * WGS84_J2)) * (WGS84_A / a_opt) * math.sin(math.radians(best_rj[4]))
                    inc_r_opt = math.radians(best_rj[4])
                    chi_0_tot, chi_n_tot, chi_s_tot = 0.0, 0.0, 0.0
                    h_base_j3 = float(best_rj[3])
                    for (_, cl_rp), br_j3, sig2_j3 in all_j3_clusters:
                        du_j3 = _cluster_du_list(cl_rp, int(best_rj[2]), inc_r_opt)
                        m_ex_j = len(cl_rp) - 1
                        inv_s = 1.0 / math.sqrt(sig2_j3)
                        rc_0, us_0 = orbital_tangent_seed(+best_lat_cont, best_rj[4], br_j3, clamp=0.97)

                        def _j3_sk_res(pj: np.ndarray, sgn_lat: float, ef_val: float) -> np.ndarray:
                            pts_h = []
                            for k_i, ((tk, fk, fr_k), duk) in enumerate(zip(cl_rp, du_j3)):
                                d_sk = 0.0 if k_i == 0 else float(pj[2 + k_i - 1])
                                fp0 = eci_rotating_doppler(tk, float(pj[1]) + duk + d_sk, float(pj[0]), float(pj[2 + m_ex_j]), 0.0, fr_k, sgn_lat * best_lat_cont, 0.0, inc_deg=best_rj[4], ecc_frozen=ef_val)[0]
                                pts_h.append(_project_pass_nuisance(tk, fp0 - fk, project_drift) * inv_s)
                            pen_sk = (pj[2 : 2 + m_ex_j] / 0.0045) * (12.0 * inv_s)
                            return np.concatenate([*pts_h, pen_sk])

                        s_c0 = solve_nls(
                            lambda p: _j3_sk_res(p, +1.0, 0.0),
                            np.array([rc_0, us_0, *([0.0] * m_ex_j), h_base_j3]),
                            [rc_0 - 0.6, -2.0 * np.pi, *([-0.015] * m_ex_j), max(360.0, h_base_j3 - 45.0)],
                            [rc_0 + 0.6, +2.0 * np.pi, *([+0.015] * m_ex_j), min(1650.0, h_base_j3 + 45.0)],
                            max_nfev=65,
                        )
                        x_c0 = s_c0.x
                        x_n_init = np.array([float(x_c0[0]), float(x_c0[1]) + 2.0 * e_j3_true * math.cos(float(x_c0[1])), *x_c0[2:]])
                        s_cn = solve_nls(
                            lambda p: _j3_sk_res(p, +1.0, e_j3_true),
                            x_n_init,
                            [float(x_n_init[0]) - 0.3, float(x_n_init[1]) - 0.5, *([-0.018] * m_ex_j), max(360.0, h_base_j3 - 45.0)],
                            [float(x_n_init[0]) + 0.3, float(x_n_init[1]) + 0.5, *([+0.018] * m_ex_j), min(1650.0, h_base_j3 + 45.0)],
                            max_nfev=200,
                        )
                        u_s0 = float(x_c0[1]) + math.pi
                        x_s_init = np.array([float(x_c0[0]) + math.pi, u_s0 + 2.0 * e_j3_true * math.cos(u_s0), *x_c0[2:]])
                        s_cs = solve_nls(
                            lambda p: _j3_sk_res(p, -1.0, e_j3_true),
                            x_s_init,
                            [float(x_s_init[0]) - 0.3, float(x_s_init[1]) - 0.5, *([-0.018] * m_ex_j), max(360.0, h_base_j3 - 45.0)],
                            [float(x_s_init[0]) + 0.3, float(x_s_init[1]) + 0.5, *([+0.018] * m_ex_j), min(1650.0, h_base_j3 + 45.0)],
                            max_nfev=200,
                        )
                        chi_0_tot += float(np.sum(s_c0.fun ** 2))
                        chi_n_tot += float(np.sum(s_cn.fun ** 2))
                        chi_s_tot += float(np.sum(s_cs.fun ** 2))
                    hemi_chi2 = {"N": min(chi_0_tot, chi_n_tot), "S": min(chi_0_tot, chi_s_tot)}
                    j3_log_odds_n = float(np.clip(-0.5 * (hemi_chi2["N"] - hemi_chi2["S"]), -4.5, +4.5))
                    ll_j3_hemi = np.where(lats >= 0.0, 0.5 * j3_log_odds_n, -0.5 * j3_log_odds_n)

                    nt_all = sum(len(x[1]) for _, cl_rp in coplanar_clusters for x in cl_rp)
                    t0_first = coplanar_clusters[0][0]
                    draans_deg = []
                    for c_i in range(1, len(coplanar_clusters)):
                        dt_cl = coplanar_clusters[c_i][0] - t0_first
                        d_om = best_rj[5][c_i] - best_rj[5][0] + (OMEGA_EARTH - raan_dot_opt) * dt_cl
                        draans_deg.append(round((math.degrees(d_om) + 180.0) % 360.0 - 180.0, 2))

                    leo_meta = {
                        "used_passes": sum(len(cl_rp) for _, cl_rp in coplanar_clusters),
                        "clusters_used": len(coplanar_clusters),
                        "orbital_branches": ["ascending" if b == 0 else "descending" for b in win_brs],
                        "orbital_branch": "ascending" if win_brs[0] == 0 else "descending",
                        "inter_plane_draan_deg": draans_deg,
                        "best_abs_lat_deg": round(best_lat_cont, 3),
                        "fitted_n_pearls": int(best_rj[2]),
                        "fitted_h_km": round(best_rj[3], 1),
                        "fitted_inc_deg": round(best_rj[4], 2),
                        "j3_hemisphere_log_odds_north": round(j3_log_odds_n, 3),
                        "rms_hz": round(math.sqrt(best_rj[6] / max(1, nt_all)), 2),
                        "closed_form_seed": cf_seed,
                    }

    stacked_layers: list[str] = []
    if used_self_2d or float(np.max(ll_lat_1d) - np.min(ll_lat_1d)) > 0.5:
        stacked_layers.append("leo_coplanar_doppler")
    if float(np.max(ll_j3_hemi) - np.min(ll_j3_hemi)) > 0.1:
        stacked_layers.append("earth_j3_gravimetry")

    # Spherical Chapman MUF cutoff likelihood (skipped under --natural-only when pure-natural sky channels exist)
    has_pure_natural_sky = bool(
        hi_epochs
        or any(
            ("riometer_cna_db" in e)
            or isinstance(e.get("galactic_dicke"), dict)
            or isinstance(e.get("vlf_tweek"), dict)
            or isinstance(e.get("vlf"), dict)
            or isinstance(e.get("iris_bands"), list)
            or isinstance(e.get("gal_ladder"), list)
            or isinstance(e.get("hi_21cm_fast"), dict)
            for e in iono_epochs
        )
    )
    ll_iono = np.zeros((len(lats), len(lons)), dtype=np.float64)
    best_s_muf = 1.0
    muf_slope_db_hr: float | None = None
    if (not natural_only) or (not has_pure_natural_sky):
        cl_prepared, muf_slope_db_hr, has_any_hf_open, span_iono_hr = _prepare_chapman_clusters(iono_epochs)
        if has_any_hf_open or len(valid_passes) >= 2:
            if span_iono_hr >= 8.0 and not has_any_hf_open:
                s_cands = [0.58]
            elif span_iono_hr >= 6.0:
                s_cands = [0.85, 0.925, 1.0, 1.075, 1.15]
            else:
                s_cands = [1.0]
            use_jac_prior = not (len(cl_prepared) >= 3 and span_iono_hr >= 4.0)
            prior_sig = 0.15 if has_any_hf_open else 0.45
            ll_cands = _score_chapman_scales(cl_prepared, lats, lons, s_cands, use_jac_prior)
            best_s_score = -1e18
            for s_muf, ll_cand in zip(s_cands, ll_cands):
                sc_tot = float(np.max(ll_lat_1d[:, None] + ll_cand)) - 0.5 * ((s_muf - 1.0) / prior_sig) ** 2
                if sc_tot > best_s_score:
                    best_s_score = sc_tot
                    ll_iono = ll_cand
                    best_s_muf = s_muf
            if has_any_hf_open and float(np.max(ll_iono) - np.min(ll_iono)) > 0.5:
                stacked_layers.append("chapman_muf_cutoff")

    # Multi-band natural and opportunistic single-receiver log-likelihood stack
    ll_diurnal_lon = np.zeros_like(lons)
    ll_sso_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    slat_v, clat_v = np.sin(np.radians(lats)), np.cos(np.radians(lats))
    lons_rad = np.radians(lons)

    def _solar_tau_matrix(ts_arr: np.ndarray) -> np.ndarray:
        return local_solar_hour_angle(ts_arr[:, None], lons[None, :])

    def _solar_chi_deg_block(ts_arr: np.ndarray, r0: int, r1: int) -> np.ndarray:
        gm_v, rs_v, sd_v, *_ = j2000_solar_gmst(ts_arr)
        cd_v = np.sqrt(np.maximum(0.0, 1.0 - sd_v * sd_v))
        cos_ha = np.cos((gm_v - rs_v)[:, None] + lons_rad[None, :])
        cos_z = slat_v[r0:r1, None, None] * sd_v[None, :, None] + clat_v[r0:r1, None, None] * (cd_v[:, None] * cos_ha)[None, :, :]
        return np.degrees(np.arccos(np.clip(cos_z, -1.0, 1.0)))

    # VHF meteor-scatter apex flux and ambipolar diffusion decay likelihood (skipped under --natural-only)
    ll_met_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    met_eps: list[tuple[float, float, float]] = []
    met_tau_eps: list[tuple[float, float, float]] = []
    if not natural_only:
        for e in iono_epochs:
            tu_m = float(e["utc"])
            m_fm = e.get("vhf_meteor_fm")
            m_50 = e.get("vhf_meteor_50m")
            if isinstance(m_fm, dict):
                met_eps.append((tu_m, float(m_fm.get("pings", 0)) + (float(m_50.get("ping_frames_6db", 0)) if isinstance(m_50, dict) else 0.0), 1.0))
                if m_fm.get("median_decay_ms") is not None and int(m_fm.get("decay_samples", 1)) >= 1:
                    tau_ms_raw = float(m_fm["median_decay_ms"])
                    if tau_ms_raw <= 340.0:
                        met_tau_eps.append((tu_m, -math.log(max(12.0, tau_ms_raw)), float(m_fm.get("decay_samples", 1))))
            elif isinstance(m_50, dict):
                met_eps.append((tu_m, float(m_50["ping_frames_6db"]), 1.0))

        has_fm_met = any(isinstance(e.get("vhf_meteor_fm"), dict) for e in iono_epochs)
        span_met_s = (met_eps[-1][0] - met_eps[0][0]) if len(met_eps) >= 2 else 0.0
        if len(met_eps) >= 5 and span_met_s >= 4500.0:
            p_raw = [v for _, v, _ in met_eps]
            if (max(p_raw) - min(p_raw)) >= 3.0:
                w_m_spin = min(1.0, span_met_s / 18000.0)
                ts_m, v_m = circular_utc_voronoi_slots(met_eps, slot_hours=(0.5 if span_met_s < 14400.0 else (1.0 if has_fm_met else 2.0)))
                if len(ts_m) >= 4 and float(np.max(v_m) - np.min(v_m)) >= 0.8:
                    tau_m = _solar_tau_matrix(ts_m)
                    _, _, s_dec_sun, s_dec_apx, *_ = j2000_solar_gmst(ts_m)
                    c_dec_sun = np.sqrt(np.maximum(0.0, 1.0 - s_dec_sun * s_dec_sun))
                    c_dec_apx = np.sqrt(np.maximum(0.0, 1.0 - s_dec_apx * s_dec_apx))
                    cos_apx_h, cos_sun_h = np.cos(tau_m - 0.5 * math.pi), np.cos(tau_m - math.pi)
                    if has_fm_met:
                        ll_met_2d += _varpro_2d_surface_ll(
                            v_m,
                            lambda r0, r1: 0.72 * np.maximum(0.0, slat_v[r0:r1, None, None] * s_dec_apx[None, :, None] + clat_v[r0:r1, None, None] * (c_dec_apx[:, None] * cos_apx_h)[None, :, :])
                            + 0.28 * np.maximum(0.0, slat_v[r0:r1, None, None] * s_dec_sun[None, :, None] + clat_v[r0:r1, None, None] * (c_dec_sun[:, None] * cos_sun_h)[None, :, :]),
                            len(lats), len(lons), min_sig2=max(1.5, float(np.mean(v_m))), weight=w_m_spin,
                        )
                    else:
                        ym_log = np.log1p(v_m)
                        ym_c = ym_log - float(np.mean(ym_log))
                        ss_met_2d = np.empty((len(lats), len(lons)), dtype=np.float64)
                        for r0 in range(0, len(lats), 64):
                            r1 = min(len(lats), r0 + 64)
                            sl_b, cl_b = slat_v[r0:r1, None, None], clat_v[r0:r1, None, None]
                            sh_apx = sl_b * s_dec_apx[None, :, None] + cl_b * (c_dec_apx[:, None] * cos_apx_h)[None, :, :]
                            sh_sun = sl_b * s_dec_sun[None, :, None] + cl_b * (c_dec_sun[:, None] * cos_sun_h)[None, :, :]
                            g_mb = 0.72 * np.maximum(0.0, sh_apx) + 0.28 * np.maximum(0.0, sh_sun)
                            gc_mb = g_mb - np.mean(g_mb, axis=1, keepdims=True)
                            bh_mb = np.maximum(0.0, np.sum(ym_c[None, :, None] * gc_mb, axis=1) / (np.sum(gc_mb * gc_mb, axis=1) + 1e-9))
                            res_mb = ym_c[None, :, None] - bh_mb[:, None, :] * gc_mb
                            ss_met_2d[r0:r1] = np.sum(res_mb * res_mb, axis=1)
                        sm_min = float(np.min(ss_met_2d))
                        ll_met_2d += -0.5 * w_m_spin * (ss_met_2d - sm_min) / max(0.06, sm_min / max(1.0, float(len(ym_log) - 2)))
                    stacked_layers.append("vhf_meteor_apex_rate")

        span_mt_s = (met_tau_eps[-1][0] - met_tau_eps[0][0]) if len(met_tau_eps) >= 2 else 0.0
        if len(met_tau_eps) >= 2 and span_mt_s < 14400.0:
            # Early spin-up (< 4 h) sector prior from median underdense ambipolar diffusion decay time
            med_neg_ln = float(np.median([r[1] for r in met_tau_eps]))
            med_tau_ms = math.exp(-med_neg_ln)
            s_apx_est = float(np.clip(math.log(135.0 / max(15.0, med_tau_ms)) / 1.5, -0.85, 0.90))
            t_med_mt = np.array([float(np.median([r[0] for r in met_tau_eps]))], dtype=np.float64)
            tau_med0 = _solar_tau_matrix(t_med_mt)[0]
            s_da_0 = float(j2000_solar_gmst(t_med_mt)[3][0])
            c_da_0 = math.sqrt(max(0.0, 1.0 - s_da_0 * s_da_0))
            sh_apx_0 = slat_v[:, None] * s_da_0 + clat_v[:, None] * (c_da_0 * np.cos(tau_med0 - 0.5 * math.pi))[None, :]
            w_abs_mt = max(0.0, 1.0 - span_mt_s / 14400.0) * min(2.0, 0.45 * len(met_tau_eps))
            ll_abs_mt = -0.5 * w_abs_mt * ((sh_apx_0 - s_apx_est) / 0.45) ** 2
            ll_met_2d += ll_abs_mt - float(np.max(ll_abs_mt))
            if "vhf_meteor_diffusion_decay" not in stacked_layers:
                stacked_layers.append("vhf_meteor_diffusion_decay")

        if len(met_tau_eps) >= 4 and span_mt_s >= 2700.0:
            ts_mt, y_mt = (
                (np.array([r[0] for r in met_tau_eps], dtype=np.float64), np.array([r[1] for r in met_tau_eps], dtype=np.float64))
                if len(met_tau_eps) <= 144
                else circular_utc_voronoi_slots(met_tau_eps, slot_hours=0.25)
            )
            if len(ts_mt) >= 4 and float(np.max(y_mt) - np.min(y_mt)) >= 0.25:
                tau_mt = _solar_tau_matrix(ts_mt)
                _, _, _, s_da_t, *_ = j2000_solar_gmst(ts_mt)
                c_da_t = np.sqrt(np.maximum(0.0, 1.0 - s_da_t * s_da_t))
                cos_apx_t = np.cos(tau_mt - 0.5 * math.pi)
                ll_met_2d += _varpro_2d_surface_ll(
                    y_mt,
                    lambda r0, r1: np.maximum(0.0, slat_v[r0:r1, None, None] * s_da_t[None, :, None] + clat_v[r0:r1, None, None] * (c_da_t[:, None] * cos_apx_t)[None, :, :]),
                    len(lats), len(lons), min_sig2=0.05, weight=min(1.0, span_mt_s / 14400.0), ridge_lam=0.008, max_b=1.85,
                )
                if "vhf_meteor_diffusion_decay" not in stacked_layers:
                    stacked_layers.append("vhf_meteor_diffusion_decay")

    # Coherent HF skywave terminator Doppler likelihood with passive LO crystal deskewing (skipped under --natural-only)
    ll_skydop_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    skydop_rows: list[tuple[float, float, float]] = []
    if not natural_only:
        # Estimate relative receiver crystal drift ppm(t) passively from continuous local VHF/UHF groundwave carriers
        lo_tracks: dict[int, list[tuple[int, float]]] = {}
        for idx_e, e in enumerate(iono_epochs):
            for cr in e.get("local_lo_refs") or []:
                fc_v = float(cr["f_hz"])
                b_key = int(round(fc_v / 25_000.0))
                lo_tracks.setdefault(b_key, []).append((idx_e, fc_v))
        ppm_shift_ep = np.zeros(len(iono_epochs), dtype=np.float64)
        ppm_per_ep: dict[int, list[float]] = {}
        for pts_lo in lo_tracks.values():
            if len(pts_lo) >= 4:
                f_med_lo = float(np.median([x[1] for x in pts_lo]))
                for idx_e, fc_v in pts_lo:
                    dp_v = 1.0e6 * (fc_v - f_med_lo) / max(1.0e6, f_med_lo)
                    if abs(dp_v) <= 25.0:
                        ppm_per_ep.setdefault(idx_e, []).append(dp_v)
        for idx_e, p_list in ppm_per_ep.items():
            ppm_shift_ep[idx_e] = float(np.median(p_list))

        direct_sd = [(float(e["utc"]), float(e["skywave_doppler_hz"]), 1.0) for e in iono_epochs if "skywave_doppler_hz" in e]
        hf_ant_muted = len(iono_epochs) > 24 and any(float(b.get("floor_db", 54.0)) < 36.0 for e in iono_epochs for b in (e.get("bands") or []) if b.get("pll_locked", True))
        has_lo_deskew = (not hf_ant_muted) and ((len(iono_epochs) < 12) or (len(ppm_per_ep) >= max(4, int(0.30 * len(iono_epochs)))))
        if len(direct_sd) >= 5:
            skydop_rows = direct_sd
        elif has_lo_deskew:
            hf_tracks: list[list[tuple[int, float]]] = []
            for idx_e, e in enumerate(iono_epochs):
                raw_crs = e.get("hf_skywave_carriers") or []
                comb_ep = _detect_arithmetic_comb_indices([float(cr["f_hz"]) for cr in raw_crs]) if len(raw_crs) >= 3 else set()
                for idx_c, cr in enumerate(raw_crs):
                    if idx_c in comb_ep:
                        continue
                    f_corr_c = float(cr["f_hz"]) / (1.0 + ppm_shift_ep[idx_e] * 1.0e-6)
                    matched = False
                    for trk in hf_tracks:
                        if abs(f_corr_c - trk[-1][1]) <= 20.0:
                            trk.append((idx_e, f_corr_c))
                            matched = True
                            break
                    if not matched:
                        hf_tracks.append([(idx_e, f_corr_c)])
            cand_trks = [trk for trk in hf_tracks if len(trk) >= 5]
            trk_meds = [float(np.median([x[1] for x in trk])) for trk in cand_trks]
            comb_trks = _detect_arithmetic_comb_indices(trk_meds) if len(trk_meds) >= 3 else set()
            span_tot_ep_s = (float(iono_epochs[-1]["utc"]) - float(iono_epochs[0]["utc"])) if len(iono_epochs) >= 2 else 0.0
            ep_dfs: dict[int, list[float]] = {}
            for idx_t, (trk, f0_trk) in enumerate(zip(cand_trks, trk_meds)):
                if idx_t in comb_trks:
                    continue
                dfs_t = np.array([fc_v - f0_trk for _, fc_v in trk if abs(fc_v - f0_trk) <= 16.0], dtype=np.float64)
                if len(dfs_t) < 5:
                    continue
                # Reject non-fading continuous local crystal spurs lacking diurnal ionospheric Doppler modulation
                if span_tot_ep_s >= 43200.0 and len(trk) >= int(0.60 * len(iono_epochs)) and float(np.median(np.abs(dfs_t - np.median(dfs_t)))) < 0.08:
                    continue
                for idx_e, fc_v in trk:
                    if abs(fc_v - f0_trk) <= 16.0:
                        ep_dfs.setdefault(idx_e, []).append(fc_v - f0_trk)
            for idx_e in sorted(ep_dfs):
                skydop_rows.append((float(iono_epochs[idx_e]["utc"]), float(np.median(ep_dfs[idx_e])), float(len(ep_dfs[idx_e]))))

        span_sd_s = (skydop_rows[-1][0] - skydop_rows[0][0]) if len(skydop_rows) >= 2 else 0.0
        if len(skydop_rows) >= 4 and span_sd_s >= 2700.0:
            ts_sd, df_sd = (
                (np.array([r[0] for r in skydop_rows], dtype=np.float64), np.array([r[1] for r in skydop_rows], dtype=np.float64))
                if len(skydop_rows) <= 144
                else circular_utc_voronoi_slots(skydop_rows, slot_hours=0.25)
            )
            if len(ts_sd) >= 4 and float(np.max(df_sd) - np.min(df_sd)) >= 0.35:
                # Stream dMUF/dt templates in 64-row latitude blocks
                w_sd_spin = 1.5 * min(1.0, span_sd_s / 14400.0)
                ll_skydop_2d = _varpro_2d_surface_ll(
                    df_sd,
                    lambda r0, r1: np.stack([chapman_muf_grid(float(t_s), lats[r0:r1], lons)[1] for t_s in ts_sd], axis=1),
                    len(lats), len(lons), min_sig2=0.012, weight=w_sd_spin, sharp_edge=(span_sd_s >= 10800.0),
                    ridge_lam=(0.002 if span_sd_s < 10800.0 else 0.0), max_b=2.5,
                )
                stacked_layers.append("hf_skywave_terminator_doppler")

    sso_arcs: list[tuple[str, dict]] = []
    sso_rows_137: list[tuple[float, float]] = []
    sso_rows_436: list[tuple[float, float]] = []
    has_sso_self_2d = used_self_2d and (94.0 <= float(leo_meta.get("fitted_inc_deg", 0.0)) <= 104.5)
    if (not no_satellites) and (not natural_only):
        if not has_sso_self_2d:
            for tk_vp, fk_vp, fr_vp in valid_passes:
                if fr_vp < 900_000_000.0 and (len(tk_vp) >= 12 or (len(tk_vp) >= 8 and float(tk_vp[-1] - tk_vp[0]) >= 35.0)):
                    sso_arcs.append((("137m" if fr_vp < 250_000_000.0 else "436m"), {"t_utc": tk_vp.tolist(), "f_hz": fk_vp.tolist()}))
        for e in iono_epochs:
            tu_e = float(e.get("utc", 0.0))
            for b_key, b_tag, rows_dst in (("vhf_sso_137m", "137m", sso_rows_137), ("uhf_sso_436m", "436m", sso_rows_436)):
                bd = e.get(b_key)
                if isinstance(bd, dict):
                    if isinstance(bd.get("sso_arc"), dict):
                        sso_arcs.append((b_tag, bd["sso_arc"]))
                    elif int(bd.get("moving_tracks", 0)) >= 1:
                        rows_dst.append((tu_e, float(bd["moving_tracks"])))

    abs_lat_sso = float(leo_meta.get("best_abs_lat_deg", 40.0))
    sso_137_inv = 0
    sso_all_inv = 0
    for band_tag, arc_d in sso_arcs:
        ta_s = np.array(arc_d["t_utc"], dtype=np.float64)
        fa_s = np.array(arc_d["f_hz"], dtype=np.float64)
        if len(ta_s) < 12:
            continue
        tau_arc = _solar_tau_matrix(np.array([float(ta_s[0])], dtype=np.float64))[0]
        hemi_fits: list[tuple[np.ndarray, np.ndarray]] = []
        for sgn_h, h_rows in ((+1.0, lats >= 0.0), (-1.0, lats < 0.0)):
            ok_arc, _, raan_arc, _, _ = invert_sso_scurve_arc(ta_s, fa_s, sgn_h * abs_lat_sso, band_tag, check_prograde=True, project_drift=project_drift)
            if ok_arc:
                hemi_fits.append((h_rows, _sso_ltan_log_prior(tau_arc + raan_arc, band_tag, sharp=False)))
        if hemi_fits:
            sso_all_inv += 1
            if band_tag == "137m":
                sso_137_inv += 1
            for h_rows, ll_row_s in hemi_fits:
                ll_sso_2d[h_rows, :] += ll_row_s[None, :]
    if used_self_2d:
        sso_all_inv += int(leo_meta.get("used_passes", 0))
    if sso_all_inv > 0 or sso_rows_137 or sso_rows_436:
        stacked_layers.append("sso_ltan_doppler")

    for b_key_s, rows_s, ph_hr, scale_s in (("vhf_sso_137m", sso_rows_137, 8.75, 2.5), ("uhf_sso_436m", sso_rows_436, 10.25, 2.2)):
        if rows_s:
            if len(iono_epochs) >= 12:
                all_s_ep = [(float(e["utc"]), float((e.get(b_key_s) or {}).get("moving_tracks", 0)), 1.0) for e in iono_epochs if "utc" in e]
                ts_sv, w_sv = circular_utc_voronoi_slots(all_s_ep, slot_hours=2.0)
                if len(ts_sv) < 4 or float(np.sum(w_sv)) <= 1e-6:
                    continue
                tau_s = _solar_tau_matrix(ts_sv)
                w_s = w_sv[:, None]
            else:
                tau_s = _solar_tau_matrix(np.array([r[0] for r in rows_s], dtype=np.float64))
                w_s = np.array([r[1] for r in rows_s], dtype=np.float64)[:, None]
            ll_s = np.sum(w_s * np.cos(2.0 * (tau_s - (ph_hr / 12.0) * math.pi)), axis=0)
            ll_diurnal_lon += (ll_s - float(np.max(ll_s))) * (scale_s / math.sqrt(max(1.0, float(np.sum(w_s)))))

    p1090_raw: list[tuple[float, float, float]] = []
    k4_raw: list[tuple[float, float, float]] = []
    for e in iono_epochs:
        b1 = e.get("lband_1090m")
        if isinstance(b1, dict):
            tu = float(e["utc"])
            dur_s = float(sum(b1["windows_s"])) if isinstance(b1.get("windows_s"), list) and b1["windows_s"] else 8.0
            tot_f = float(b1.get("frames_total", b1.get("frames_8s", 0)))
            p1090_raw.append((tu, tot_f / max(1.0, dur_s), dur_s))
            if "wick_k4_p90" in b1:
                k4_raw.append((tu, float(b1["wick_k4_p90"]), dur_s))
    span_1090_s = (p1090_raw[-1][0] - p1090_raw[0][0]) if len(p1090_raw) >= 2 else 0.0
    if (not natural_only) and len(p1090_raw) >= 5 and span_1090_s >= 4500.0:
        ts_a, rate_a = circular_utc_voronoi_slots(p1090_raw, slot_hours=(0.5 if span_1090_s < 14400.0 else 2.0))
        if len(ts_a) >= 4 and float(np.max(rate_a) - np.min(rate_a)) >= 0.40:
            ll_diurnal_lon += min(1.0, span_1090_s / 18000.0) * varpro_template_ll(np.sqrt(rate_a + 0.05), _diurnal_1090_template(_solar_tau_matrix(ts_a)))
            stacked_layers.append("lband_1090m_diurnal")
    if (not natural_only) and len(k4_raw) >= 8 and (k4_raw[-1][0] - k4_raw[0][0]) >= 21600.0:
        ts_k, k4_v = circular_utc_voronoi_slots(k4_raw, slot_hours=2.0)
        if len(ts_k) >= 5 and float(np.max(k4_v) - np.min(k4_v)) >= 0.04:
            ll_diurnal_lon += 0.5 * varpro_template_ll(np.log1p(np.maximum(0.0, k4_v)), _diurnal_1090_template(_solar_tau_matrix(ts_k)))

    # Cosmic-noise riometer D-region Lyman-alpha absorption likelihood
    ll_rio_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    # Require >= 50% Gaussian bins and bounded floor variance/excursion on the 35.5 MHz riometer reference
    ref35_bins = [int(b["gauss_bins"]) for e in iono_epochs for b in (e.get("bands") or []) if b.get("f_mhz") == 35.5 and "gauss_bins" in b]
    ref35_fls = [float(b["gauss_floor_db"]) for e in iono_epochs for b in (e.get("bands") or []) if b.get("f_mhz") == 35.5 and "gauss_floor_db" in b]
    rio_ref_clean = (not ref35_bins or float(np.mean(ref35_bins)) >= 360.0) and (len(ref35_fls) < 6 or (float(np.std(ref35_fls)) <= 0.32 and float(np.ptp(ref35_fls)) <= 0.95))
    rio_rows = [(float(e["utc"]), float(e["riometer_cna_db"]), 1.0) for e in iono_epochs if rio_ref_clean and "riometer_cna_db" in e]
    if len(rio_rows) >= 6 and (rio_rows[-1][0] - rio_rows[0][0]) >= 54000.0:
        ts_r, y_r = (
            (np.array([r[0] for r in rio_rows], dtype=np.float64), np.array([r[1] for r in rio_rows], dtype=np.float64))
            if len(rio_rows) <= 144
            else circular_utc_voronoi_slots(rio_rows, slot_hours=0.25)
        )
        if len(ts_r) >= 5 and float(np.max(y_r) - np.min(y_r)) >= 0.35:
            def _cna_blk(r0: int, r1: int) -> np.ndarray:
                chi_b = _solar_chi_deg_block(ts_r, r0, r1)
                cos_eff = np.maximum(0.0, np.cos(np.radians(np.minimum(110.0, chi_b))) + 0.107)
                return (cos_eff ** 1.3) / (1.0 + np.exp((chi_b - 96.14) / 1.1))

            ll_rio_2d = _varpro_2d_surface_ll(y_r, _cna_blk, len(lats), len(lons), min_sig2=0.015, weight=1.0)
            stacked_layers.append("natural_cosmic_riometer_cna")

    # Multi-session Galactic synchrotron drift-scan consensus likelihood
    gal_eps = [(float(e["utc"]), float(e["galactic_dicke"]["diff_db"])) for e in iono_epochs if isinstance(e.get("galactic_dicke"), dict) and "diff_db" in e["galactic_dicke"]]
    ll_gal_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    gal_series_cands: list[tuple[str, bool, list[tuple[float, float, float]]]] = []

    # Upper-HF Gaussian cosmic window (27-29 MHz regressed per session against >= 30.5 MHz thermal reference)
    # Split hardware-gain sessions at outages > 45 min or restarts shifting the 446 MHz reference floor by >= 1.5 dB
    gal_iono_eps = list(iono_epochs)
    gal_sess_id: dict[float, int] = {}
    n_gal_sess = 1
    if len(gal_iono_eps) >= 6:
        t0_gal_all = float(gal_iono_eps[0]["utc"])
        cruise_dts_g = [
            float(gal_iono_eps[i_d]["utc"]) - float(gal_iono_eps[i_d - 1]["utc"])
            for i_d in range(1, len(gal_iono_eps))
            if (float(gal_iono_eps[i_d]["utc"]) - t0_gal_all) > 21600.0
        ]
        med_dt_g = float(np.median(cruise_dts_g)) if len(cruise_dts_g) >= 8 else 900.0

        def _ref446_med(sub_e: list[dict]) -> float | None:
            vals_r = [float(x["galactic_dicke"]["fl_446_db"]) for x in sub_e if isinstance(x.get("galactic_dicke"), dict) and "fl_446_db" in x["galactic_dicke"]]
            return float(np.median(vals_r)) if len(vals_r) >= 4 else None

        segs_g: list[list[dict]] = [[gal_iono_eps[0]]]
        for idx_eg in range(1, len(gal_iono_eps)):
            e_g = gal_iono_eps[idx_eg]
            tu_g = float(e_g["utc"])
            tp_g = float(segs_g[-1][-1]["utc"])
            dt_g = tu_g - tp_g
            sid_c = e_g.get("session_id")
            sid_p = segs_g[-1][-1].get("session_id")
            split_g = False
            if dt_g > 2700.0:
                split_g = True
            else:
                restart_cand = ((sid_c is not None or sid_p is not None) and sid_c != sid_p) or (
                    sid_c is None and sid_p is None and (tu_g - t0_gal_all) > 21600.0 and len(cruise_dts_g) >= 8 and med_dt_g >= 600.0 and dt_g < 0.82 * med_dt_g
                )
                if restart_cand:
                    m_pre = _ref446_med(segs_g[-1][-20:])
                    m_post = _ref446_med(gal_iono_eps[idx_eg : min(len(gal_iono_eps), idx_eg + 20)])
                    if m_pre is not None and m_post is not None and abs(m_post - m_pre) >= 1.5:
                        split_g = True
            if split_g:
                segs_g.append([e_g])
            else:
                segs_g[-1].append(e_g)
        if len(segs_g) > 1:
            long_segs_g = [sg for sg in segs_g if (float(sg[-1]["utc"]) - float(sg[0]["utc"])) >= 43200.0]
            if long_segs_g and sum(len(sg) for sg in long_segs_g) >= 24:
                segs_g = long_segs_g
                gal_iono_eps = [e_g for sg in segs_g for e_g in sg]
        n_gal_sess = len(segs_g)
        for sid_g, sg in enumerate(segs_g):
            for e_g in sg:
                gal_sess_id[float(e_g["utc"])] = sid_g

    def _weighted_median_1d(vals_v: np.ndarray, wts_v: np.ndarray) -> float:
        if len(vals_v) == 1:
            return float(vals_v[0])
        if float(np.ptp(wts_v)) <= 1e-12:
            return float(np.median(vals_v))
        ord_w = np.argsort(vals_v)
        vs_w, ws_w = vals_v[ord_w], wts_v[ord_w]
        cw_w = np.cumsum(ws_w)
        half_w = 0.5 * float(cw_w[-1])
        i_hi_w = int(np.searchsorted(cw_w, half_w, side="left"))
        if i_hi_w > 0 and abs(float(cw_w[i_hi_w - 1]) - half_w) <= 1e-12:
            return 0.5 * (float(vs_w[i_hi_w - 1]) + float(vs_w[i_hi_w]))
        return float(vs_w[min(i_hi_w, len(vs_w) - 1)])

    def _huber_irls_persess(ts_v: np.ndarray, r_mat_v: np.ndarray, y_v: np.ndarray) -> list[tuple[float, float, float]]:
        """Per-session 3.2-MAD thermal-reference gating, independent Huber IRLS slopes, and inverse-MAD^2 session weights."""
        sids_v = np.array([gal_sess_id.get(float(tv), 0) for tv in ts_v], dtype=np.int32)
        rows_out: list[tuple[float, float, float]] = []
        for s_k in range(n_gal_sess):
            m_s = sids_v == s_k
            if int(np.sum(m_s)) < 5:
                continue
            ts_s, rm_s, y_s = ts_v[m_s], r_mat_v[m_s], y_v[m_s]
            inl_s = np.ones(len(ts_s), dtype=bool)
            for j_c in range(rm_s.shape[1]):
                med_j = float(np.median(rm_s[:, j_c]))
                mad_j = float(np.median(np.abs(rm_s[:, j_c] - med_j))) * 1.4826 + 1e-6
                inl_s &= (np.abs(rm_s[:, j_c] - med_j) <= 3.2 * mad_j)
            if int(np.sum(inl_s)) < 5 or float(np.std(rm_s[inl_s, 0])) <= 1e-6:
                continue
            ts_i, rm_i, y_i = ts_s[inl_s], rm_s[inl_s], y_s[inl_s]
            x_m = np.column_stack([np.ones(len(y_i), dtype=np.float64), rm_i])
            w_h = np.ones(len(y_i), dtype=np.float64)
            coef_h = np.zeros(x_m.shape[1], dtype=np.float64)
            for _ in range(6):
                sw_h = np.sqrt(w_h)
                coef_h, *_ = np.linalg.lstsq(x_m * sw_h[:, None], y_i * sw_h, rcond=None)
                r_h = y_i - x_m @ coef_h
                sc_h = float(np.median(np.abs(r_h - np.median(r_h)))) * 1.4826 + 1e-6
                u_h = np.abs(r_h) / (1.345 * sc_h)
                w_h = np.where(u_h <= 1.0, 1.0, 1.0 / np.maximum(u_h, 1e-6))
            r_fin = y_i - x_m @ coef_h
            sig_mad_s = float(np.median(np.abs(r_fin - np.median(r_fin)))) * 1.4826 + 1e-4
            wt_s = 1.0 / max(0.04, sig_mad_s * sig_mad_s)
            for tu_i, rv_i in zip(ts_i.tolist(), r_fin.tolist()):
                rows_out.append((tu_i, rv_i, wt_s))
        rows_out.sort(key=lambda r: r[0])
        return rows_out

    hf_g_eps = [e for e in gal_iono_eps if any("gauss_floor_db" in b and b.get("pll_locked", True) for b in (e.get("bands") or []))]
    f_ref_hf_clean: float | None = None
    if len(hf_g_eps) >= 5 and (float(hf_g_eps[-1]["utc"]) - float(hf_g_eps[0]["utc"])) >= 2700.0:
        f_all_hf = sorted({float(b["f_mhz"]) for e in hf_g_eps for b in e.get("bands", []) if b.get("pll_locked", True) and "gauss_floor_db" in b})
        ref_cands_hf: list[tuple[float, float]] = []
        for fm_r in f_all_hf:
            if fm_r >= 30.5:
                g_cnts_r = [int(b.get("gauss_bins", 700)) for e in hf_g_eps for b in e.get("bands", []) if float(b["f_mhz"]) == fm_r and "gauss_floor_db" in b]
                if len(g_cnts_r) >= 5 and float(np.mean(g_cnts_r)) >= 360.0:
                    ref_cands_hf.append((float(np.mean(g_cnts_r)), fm_r))
        if ref_cands_hf:
            _, f_ref_h = max(ref_cands_hf)
            f_ref_hf_clean = f_ref_h
            hf_cands_top = [fm_c for fm_c in f_all_hf if 25.0 <= fm_c <= 29.0 and (f_ref_h - fm_c) >= 2.0]
            for fm_h in (hf_cands_top[-1:] if hf_cands_top else []):
                if True:
                    g_all_pairs: list[tuple[float, float, float, bool]] = []
                    for e in hf_g_eps:
                        b_map = {float(b["f_mhz"]): b for b in e.get("bands", []) if b.get("pll_locked", True) and "gauss_floor_db" in b}
                        if fm_h in b_map and f_ref_h in b_map:
                            bf_t, bf_r = b_map[fm_h], b_map[f_ref_h]
                            if int(bf_t.get("gauss_bins", 700)) >= 420 and int(bf_r.get("gauss_bins", 700)) >= 420:
                                ref_quiet = int(bf_r.get("bins_above_6db", 0)) <= 10
                                g_all_pairs.append((float(e["utc"]), float(bf_t["gauss_floor_db"]), float(bf_r["gauss_floor_db"]), ref_quiet))
                    quiet_pairs = [p for p in g_all_pairs if p[3]]
                    use_pairs = quiet_pairs if (len(quiet_pairs) >= 12 and (quiet_pairs[-1][0] - quiet_pairs[0][0]) >= 14400.0) else g_all_pairs
                    if len(use_pairs) >= 5 and (use_pairs[-1][0] - use_pairs[0][0]) >= 2700.0:
                        ts_p = np.array([p[0] for p in use_pairs], dtype=np.float64)
                        yf_p = np.array([p[1] for p in use_pairs], dtype=np.float64)
                        yr_p = np.array([p[2] for p in use_pairs], dtype=np.float64)
                        rows_hf = _huber_irls_persess(ts_p, yr_p[:, None], yf_p)
                        if len(rows_hf) >= 5 and (rows_hf[-1][0] - rows_hf[0][0]) >= 2700.0:
                            gal_series_cands.append((f"hf_gauss_{fm_h}M", True, rows_hf))

    # VHF/UHF Dicke continuum ladder with Gaussian-bin gating and per-session Huber IRLS thermal regression
    raw_gd_eps = [e for e in gal_iono_eps if isinstance(e.get("galactic_dicke"), dict) and "fl_446_db" in e["galactic_dicke"]]
    used_raw_gd = False
    if len(raw_gd_eps) >= 5 and (float(raw_gd_eps[-1]["utc"]) - float(raw_gd_eps[0]["utc"])) >= 2700.0:
        has_bin_tags = any("fl_49_db_gauss_bins" in e["galactic_dicke"] or "fl_74_db_gauss_bins" in e["galactic_dicke"] for e in raw_gd_eps)
        if has_bin_tags:
            used_raw_gd = True
            min_occ_gd = max(5, int(round(0.25 * len(raw_gd_eps))))
            for fl_k, lv_k in (("fl_49_db", True), ("fl_74_db", True), ("fl_151_db", False), ("fl_408_db", False)):
                gd_rows_b: list[tuple[float, float, list[float]]] = []
                for e in raw_gd_eps:
                    gd_e = e["galactic_dicke"]
                    if fl_k not in gd_e or int(gd_e.get(f"{fl_k}_gauss_bins", 700)) < 420 or int(gd_e.get("fl_446_db_gauss_bins", 700)) < 420:
                        continue
                    r_vec = [float(gd_e["fl_446_db"])]
                    if lv_k:
                        if "fl_408_db" in gd_e and int(gd_e.get("fl_408_db_gauss_bins", 0)) >= 420:
                            r_vec.append(float(gd_e["fl_408_db"]))
                        if f_ref_hf_clean is not None:
                            b_ref_m = next((b for b in (e.get("bands") or []) if b.get("pll_locked", True) and float(b["f_mhz"]) == f_ref_hf_clean and "gauss_floor_db" in b), None)
                            if b_ref_m is not None and int(b_ref_m.get("gauss_bins", 0)) >= 420:
                                r_vec.append(float(b_ref_m["gauss_floor_db"]))
                    gd_rows_b.append((float(e["utc"]), float(gd_e[fl_k]), r_vec))
                if gd_rows_b:
                    max_dim = max(len(r[2]) for r in gd_rows_b)
                    rich_rows = [r for r in gd_rows_b if len(r[2]) == max_dim]
                    use_gd = rich_rows if len(rich_rows) >= min_occ_gd else [(r[0], r[1], r[2][:1]) for r in gd_rows_b]
                    if len(use_gd) >= min_occ_gd and (use_gd[-1][0] - use_gd[0][0]) >= 2700.0:
                        ts_gr = np.array([r[0] for r in use_gd], dtype=np.float64)
                        yk_r = np.array([r[1] for r in use_gd], dtype=np.float64)
                        r_mat = np.array([r[2] for r in use_gd], dtype=np.float64)
                        rows_gd = _huber_irls_persess(ts_gr, r_mat, yk_r)
                        if len(rows_gd) >= min_occ_gd and (rows_gd[-1][0] - rows_gd[0][0]) >= 2700.0:
                            # Reject > 140 MHz channels whose residual spread exceeds expected < 0.25 dB omnidirectional Galactic contrast
                            if (not lv_k) and float(np.std([r[1] for r in rows_gd])) > 0.25:
                                continue
                            gal_series_cands.append((fl_k, lv_k, rows_gd))
    if not used_raw_gd:
        for key_g, low_vhf in _coherent_galactic_channels(iono_epochs):
            g_rows = [(float(e["utc"]), float(e["galactic_dicke"][key_g]), 1.0) for e in iono_epochs if isinstance(e.get("galactic_dicke"), dict) and key_g in e["galactic_dicke"]]
            if len(g_rows) >= 5 and (g_rows[-1][0] - g_rows[0][0]) >= 2700.0:
                gal_series_cands.append((key_g, low_vhf, g_rows))

    selected_gal_beam = str(beam_model or "baseline").strip().lower()
    win_gal_beam = selected_gal_beam
    if gal_series_cands:
        is_auto_bm = selected_gal_beam == "auto"
        cand_beams_g = ("baseline", "cosine", "cos2", "monopole_null") if is_auto_bm else (selected_gal_beam,)
        lats_bm = lats[::4] if is_auto_bm else lats
        lons_bm = lons[::4] if is_auto_bm else lons
        lons_rad_bm = lons_rad[::4] if is_auto_bm else lons_rad
        bm_surfaces: dict[str, tuple[float, np.ndarray]] = {}
        for bm_g in cand_beams_g:
            _, t_ant_map = _galactic_synchrotron_sky_map(lats_bm, beam_mode=bm_g)
            eval_surfaces: list[tuple[str, bool, float, float, float, float, np.ndarray]] = []
            for nm_g, low_vhf, g_ch_rows in gal_series_cands:
                span_ch_s = g_ch_rows[-1][0] - g_ch_rows[0][0]
                if len(g_ch_rows) <= 64:
                    gmst_sl = np.array([float(j2000_solar_gmst(tu_g)[0]) % (2.0 * math.pi) for tu_g, _, _ in g_ch_rows], dtype=np.float64)
                    y_gal = np.array([df_g for _, df_g, _ in g_ch_rows], dtype=np.float64)
                    enough_sid = len(g_ch_rows) >= 5 and span_ch_s >= 2700.0
                else:
                    sid_buckets: dict[int, list[tuple[float, float, float]]] = {}
                    for tu_g, df_g, wt_g in g_ch_rows:
                        gmst_r_g = float(j2000_solar_gmst(tu_g)[0])
                        sid_buckets.setdefault(int((math.degrees(gmst_r_g) % 360.0) // 7.5), []).append((gmst_r_g, df_g, wt_g))
                    enough_sid = len(sid_buckets) >= 5
                    gmst_sl = np.array(
                        [math.atan2(np.mean([math.sin(x[0]) for x in sid_buckets[k]]), np.mean([math.cos(x[0]) for x in sid_buckets[k]])) % (2.0 * math.pi) for k in sorted(sid_buckets)],
                        dtype=np.float64,
                    )
                    y_gal = np.array(
                        [_weighted_median_1d(np.array([x[1] for x in sid_buckets[k]], dtype=np.float64), np.array([x[2] for x in sid_buckets[k]], dtype=np.float64)) for k in sorted(sid_buckets)],
                        dtype=np.float64,
                    )
                if enough_sid and float(np.max(y_gal) - np.min(y_gal)) >= (0.14 if low_vhf else 0.10):
                    f_idx = ((gmst_sl[:, None] + lons_rad_bm[None, :]) % (2.0 * math.pi)) * (72.0 / (2.0 * math.pi))
                    i0_g = np.floor(f_idx).astype(np.int32) % 72
                    i1_g = (i0_g + 1) % 72
                    fr_g = f_idx - np.floor(f_idx)
                    r_decay = max(0.0, 1.0 - span_ch_s / 61200.0)
                    ll_b = _varpro_2d_surface_ll(
                        y_gal,
                        lambda r0, r1, _lv=low_vhf, _i0=i0_g, _i1=i1_g, _fr=fr_g, _tm=t_ant_map: (
                            np.log1p(0.85 * ((1.0 - _fr)[None, :, :] * _tm[r0:r1][:, _i0] + _fr[None, :, :] * _tm[r0:r1][:, _i1]))
                            if _lv
                            else ((1.0 - _fr)[None, :, :] * _tm[r0:r1][:, _i0] + _fr[None, :, :] * _tm[r0:r1][:, _i1])
                        ),
                        len(lats_bm), len(lons_bm), min_sig2=0.015, weight=min(1.0, span_ch_s / 14400.0),
                        ridge_lam=((0.00035 if low_vhf else 0.0008) * r_decay), max_b=(5.5 if low_vhf else 3.0),
                    )
                    ib_g, jb_g = np.unravel_index(int(np.argmax(ll_b)), ll_b.shape)
                    g_best_b = (1.0 - fr_g[:, jb_g]) * t_ant_map[ib_g, i0_g[:, jb_g]] + fr_g[:, jb_g] * t_ant_map[ib_g, i1_g[:, jb_g]]
                    if low_vhf:
                        g_best_b = np.log1p(0.85 * g_best_b)
                    yc_b = y_gal - float(np.mean(y_gal))
                    gc_b = g_best_b - float(np.mean(g_best_b))
                    r_corr_b = max(0.05, float(np.dot(yc_b, gc_b) / (math.sqrt(float(np.dot(yc_b, yc_b) * np.dot(gc_b, gc_b))) + 1e-18)))
                    eval_surfaces.append((nm_g, low_vhf, float(lats_bm[ib_g]), float(lons_bm[jb_g]), r_corr_b, max(3.0, float(len(y_gal)) - 3.0), ll_b))

            if eval_surfaces:
                k_ev = len(eval_surfaces)
                r_fit_g = np.array([e_s[4] for e_s in eval_surfaces], dtype=np.float64)
                if k_ev >= 3:
                    aff_g = np.array([
                        sum(math.exp(-0.5 * (float(geodesic_distance_km(eval_surfaces[i_e][2], eval_surfaces[i_e][3], eval_surfaces[j_e][2], eval_surfaces[j_e][3])) / 2800.0) ** 2) for j_e in range(k_ev) if j_e != i_e)
                        for i_e in range(k_ev)
                    ], dtype=np.float64)
                    w_raw_g = (aff_g * aff_g * r_fit_g) if float(np.max(aff_g)) >= 0.12 else r_fit_g
                else:
                    w_raw_g = r_fit_g
                w_vec_g = w_raw_g / math.sqrt(float(np.sum(w_raw_g * w_raw_g)) + 1e-18)
                scale_gal = 1.0 if len(valid_passes) < 2 else 0.5
                ll_bm_2d = np.zeros((len(lats_bm), len(lons_bm)), dtype=np.float64)
                for w_ch, (_, _, _, _, _, _, ll_b) in zip(w_vec_g, eval_surfaces):
                    if float(w_ch) > 1e-4:
                        ll_bm_2d += (scale_gal * float(w_ch)) * ll_b
                mean_lp_raw = sum(-0.5 * dof_c * math.log(max(0.04, 1.0 - min(0.995, r_c * r_c))) for _, _, _, _, r_c, dof_c, _ in eval_surfaces) / float(k_ev)
                if k_ev >= 3:
                    coh_bm = 0.35 + 0.65 * (float(np.mean(aff_g)) / float(k_ev - 1))
                elif k_ev == 2:
                    d01_km = float(geodesic_distance_km(eval_surfaces[0][2], eval_surfaces[0][3], eval_surfaces[1][2], eval_surfaces[1][3]))
                    coh_bm = 0.45 + 0.55 * math.exp(-0.5 * (d01_km / 2800.0) ** 2)
                else:
                    coh_bm = 1.0
                bm_surfaces[bm_g] = (coh_bm * mean_lp_raw, ll_bm_2d)

        if bm_surfaces:
            win_gal_beam = max(bm_surfaces, key=lambda k_bm: bm_surfaces[k_bm][0])
            if len(bm_surfaces) == 1:
                ll_gal_raw = bm_surfaces[win_gal_beam][1]
            else:
                lp_max = max(v_bm[0] for v_bm in bm_surfaces.values())
                scale_gal_m = 1.0 if len(valid_passes) < 2 else 0.5
                ll_marg_g = np.full((len(lats_bm), len(lons_bm)), -1.0e9, dtype=np.float64)
                for lprof_b, ll_b_2d in bm_surfaces.values():
                    ll_marg_g = np.logaddexp(ll_marg_g, (ll_b_2d - float(np.max(ll_b_2d))) + scale_gal_m * (lprof_b - lp_max))
                ll_gal_raw = ll_marg_g - float(np.max(ll_marg_g))
            if is_auto_bm:
                ll_g_li = np.column_stack([np.interp(lats, lats_bm, ll_gal_raw[:, j_b]) for j_b in range(len(lons_bm))])
                lons_bm_ex = np.append(lons_bm, 180.0)
                ll_g_ex = np.column_stack([ll_g_li, ll_g_li[:, 0]])
                ll_gal_2d += np.vstack([np.interp(lons, lons_bm_ex, ll_g_ex[i_b]) for i_b in range(len(lats))])
            else:
                ll_gal_2d += ll_gal_raw
            stacked_layers.append("natural_galactic_synchrotron")

    # Dispersed VLF lightning sferic waveguide cutoff step likelihood
    ll_tweek_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    tw_rows = [
        (float(e["utc"]), -float(e["vlf_tweek"]["fc1_hz"]), float(e["vlf_tweek"].get("strokes", 5)))
        for e in iono_epochs
        if isinstance(e.get("vlf_tweek"), dict) and "fc1_hz" in e["vlf_tweek"] and int(e["vlf_tweek"].get("strokes", 5)) >= 3
    ]
    if len(tw_rows) >= 5 and (tw_rows[-1][0] - tw_rows[0][0]) >= 14400.0:
        ts_tw, y_tw = (
            (np.array([r[0] for r in tw_rows], dtype=np.float64), np.array([r[1] for r in tw_rows], dtype=np.float64))
            if len(tw_rows) <= 144
            else circular_utc_voronoi_slots(tw_rows, slot_hours=0.25)
        )
        if len(ts_tw) >= 5 and float(np.max(y_tw) - np.min(y_tw)) >= 180.0:
            ll_tweek_2d = _varpro_2d_surface_ll(
                y_tw / 1000.0,
                lambda r0, r1: 1.0 / (1.0 + np.exp(-(_solar_chi_deg_block(ts_tw, r0, r1) - 96.5) / 1.3)),
                len(lats), len(lons), min_sig2=0.010, weight=1.5, sharp_edge=True,
            )
            stacked_layers.append("natural_sferic_tweek_waveguide")

    # Sidereal-difference 21 cm neutral-hydrogen barycentric orbital acceleration likelihood
    ll_hi_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    if len(hi_epochs) >= 8:
        t_sid_earth = 86164.0905
        hi_pts = [(float(e.get("t", e.get("utc", 0.0))), float(e["f_hi_hz"])) for e in hi_epochs if "f_hi_hz" in e]
        sid_pairs: list[tuple[float, float, float]] = []
        for i_h in range(len(hi_pts)):
            t1_h, f1_h = hi_pts[i_h]
            best_j = None
            for j_h in range(i_h + 1, len(hi_pts)):
                dt_h = hi_pts[j_h][0] - t1_h
                if dt_h < 0.8 * t_sid_earth:
                    continue
                k_sid = round(dt_h / t_sid_earth)
                rem_s = abs(dt_h - k_sid * t_sid_earth)
                if k_sid >= 1 and rem_s <= 900.0 and (best_j is None or k_sid > best_j[0] or (k_sid == best_j[0] and rem_s < best_j[1])):
                    best_j = (k_sid, rem_s, hi_pts[j_h][0], hi_pts[j_h][1])
            if best_j is not None:
                sid_pairs.append((t1_h, best_j[2], best_j[3] - f1_h))
        if len(sid_pairs) >= 6:
            t1_arr = np.array([p[0] for p in sid_pairs], dtype=np.float64)
            t2_arr = np.array([p[1] for p in sid_pairs], dtype=np.float64)
            df_obs = np.array([p[2] for p in sid_pairs], dtype=np.float64)
            v1_e = earth_heliocentric_velocity_mps(t1_arr)
            v2_e = earth_heliocentric_velocity_mps(t2_arr)
            # Cauchy-Schwarz physical orbital velocity bound rejects impossible spur jumps regardless of location
            df_cs_max = (HI_REST_HZ / C_MPS) * np.linalg.norm(v2_e - v1_e, axis=1) + 12_000.0
            ok_cs = np.abs(df_obs) <= df_cs_max
            if int(np.sum(ok_cs)) >= 6:
                t1_arr, t2_arr, df_obs = t1_arr[ok_cs], t2_arr[ok_cs], df_obs[ok_cs]
                v1_e, v2_e = v1_e[ok_cs], v2_e[ok_cs]
                gm1 = j2000_solar_gmst(t1_arr)[0]
                gm2 = j2000_solar_gmst(t2_arr)[0]
                ss_hi = np.empty((len(lats), len(lons)), dtype=np.float64)
                s_cau_hi = 3500.0
                for r0 in range(0, len(lats), 64):
                    r1 = min(len(lats), r0 + 64)
                    cl_b, sl_b = clat_v[r0:r1, None, None], slat_v[r0:r1, None, None]
                    ra1 = gm1[:, None] + lons_rad[None, :]
                    ra2 = gm2[:, None] + lons_rad[None, :]
                    dot1 = cl_b * (v1_e[None, :, 0:1] * np.cos(ra1)[None, :, :] + v1_e[None, :, 1:2] * np.sin(ra1)[None, :, :]) + sl_b * v1_e[None, :, 2:3]
                    dot2 = cl_b * (v2_e[None, :, 0:1] * np.cos(ra2)[None, :, :] + v2_e[None, :, 1:2] * np.sin(ra2)[None, :, :]) + sl_b * v2_e[None, :, 2:3]
                    df_pred = (HI_REST_HZ / C_MPS) * (dot2 - dot1)
                    res_hi = df_obs[None, :, None] - df_pred
                    ss_hi[r0:r1] = np.sum((s_cau_hi ** 2) * np.log1p((res_hi / s_cau_hi) ** 2), axis=1)
                sh_min = float(np.min(ss_hi))
                sig2_hi = max(16.0, sh_min / max(1.0, float(len(t1_arr) - 2)))
                ll_hi_2d = -0.5 * (ss_hi - sh_min) / sig2_hi
                stacked_layers.append("natural_hi21cm_sidereal_barycentric")

    # Fast 10-minute (< 45 min) pure-natural sky layers (decametric iris, VLF tweek waveguide, short Dicke/riometer, 21 cm profile)
    has_fast_nat_obs = any(
        isinstance(e.get("iris_bands"), list)
        or isinstance(e.get("vlf"), dict)
        or isinstance(e.get("gal_ladder"), list)
        or isinstance(e.get("hi_21cm_fast"), dict)
        or (isinstance(e.get("vlf_tweek"), dict) and "natural_sferic_tweek_waveguide" not in stacked_layers)
        for e in iono_epochs
    )
    allow_short_gr = ("natural_galactic_synchrotron" not in stacked_layers) and ("natural_cosmic_riometer_cna" not in stacked_layers)
    span_iono_s = (float(iono_epochs[-1].get("utc", 0.0)) - float(iono_epochs[0].get("utc", 0.0))) if len(iono_epochs) >= 2 else 0.0
    ll_fast_nat_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    if has_fast_nat_obs or (allow_short_gr and span_iono_s < 2700.0 and (natural_only or no_satellites)):
        ll_fast_nat_2d, fn_layers = _score_fast_natural_sky_layers(iono_epochs, lats, lons, allow_short_gal_rio=allow_short_gr)
        for fn_ly in fn_layers:
            if fn_ly not in stacked_layers:
                stacked_layers.append(fn_ly)

    lat2, lon2 = lats[:, None], lons[None, :]
    ll_tot = (
        ll_lat_1d[:, None]
        + ll_self_sso_2d
        + ll_j3_hemi[:, None]
        + ll_iono
        + ll_met_2d
        + ll_skydop_2d
        + ll_diurnal_lon[None, :]
        + ll_sso_2d
        + ll_rio_2d
        + ll_gal_2d
        + ll_tweek_2d
        + ll_hi_2d
        + ll_fast_nat_2d
    )
    post_global = np.exp(ll_tot - np.max(ll_tot)) * np.maximum(np.cos(np.radians(lat2)), 1e-4)
    post_global /= np.sum(post_global)

    dlat_step = float(lats[1] - lats[0])
    dlon_step = float(lons[1] - lons[0])
    n_lon_g = len(lons)
    conjugates = []
    for h_label, h_mask in (("N", lat2 >= 0.0), ("S", lat2 < 0.0)):
        p_h = np.where(h_mask, post_global, 0.0)
        prob_h = float(np.sum(p_h))
        if prob_h >= 0.01:
            ll_h = np.where(h_mask, ll_tot, -1e18)
            ih, jh = np.unravel_index(int(np.argmax(ll_h)), ll_h.shape)
            di_sub = parabolic_peak_offset(float(ll_tot[ih - 1, jh]), float(ll_tot[ih, jh]), float(ll_tot[ih + 1, jh])) if 0 < ih < len(lats) - 1 else 0.0
            dj_sub = parabolic_peak_offset(float(ll_tot[ih, (jh - 1) % n_lon_g]), float(ll_tot[ih, jh]), float(ll_tot[ih, (jh + 1) % n_lon_g]))
            if 0 < ih < len(lats) - 1:
                jm1, jp1 = (jh - 1) % n_lon_g, (jh + 1) % n_lon_g
                c00 = float(ll_tot[ih, jh])
                gi = 0.5 * (float(ll_tot[ih + 1, jh]) - float(ll_tot[ih - 1, jh]))
                gj = 0.5 * (float(ll_tot[ih, jp1]) - float(ll_tot[ih, jm1]))
                hii = float(ll_tot[ih + 1, jh]) - 2.0 * c00 + float(ll_tot[ih - 1, jh])
                hjj = float(ll_tot[ih, jp1]) - 2.0 * c00 + float(ll_tot[ih, jm1])
                hij = 0.25 * (float(ll_tot[ih + 1, jp1]) - float(ll_tot[ih + 1, jm1]) - float(ll_tot[ih - 1, jp1]) + float(ll_tot[ih - 1, jm1]))
                det_h = hii * hjj - hij * hij
                if hii < -1e-9 and hjj < -1e-9 and det_h > 1e-12:
                    di_2d = -(hjj * gi - hij * gj) / det_h
                    dj_2d = -(hii * gj - hij * gi) / det_h
                    if abs(di_2d) <= 0.85 and abs(dj_2d) <= 0.85:
                        di_sub, dj_sub = float(di_2d), float(dj_2d)
            la_h = float(lats[ih]) + di_sub * dlat_step
            lo_h = ((float(lons[jh]) + dj_sub * dlon_step + 180.0) % 360.0) - 180.0
            dlon_h = ((lon2 - lo_h + 180.0) % 360.0) - 180.0
            b_mask = h_mask & (np.abs(lat2 - la_h) <= 25.0) & (np.abs(dlon_h) <= 45.0)
            p_b = np.where(b_mask, post_global, 0.0)
            p_norm = p_b / max(float(np.sum(p_b)), 1e-18)
            la_m = float(np.sum(p_norm * lat2))
            lo_m = ((lo_h + float(np.sum(p_norm * dlon_h)) + 180.0) % 360.0) - 180.0
            la_s = float(np.sqrt(np.sum(p_norm * ((lat2 - la_m) ** 2))))
            lo_s = float(np.sqrt(np.sum(p_norm * (dlon_h ** 2))))
            lat_km_1s = la_s * 111.13
            lon_km_1s = lo_s * 111.32 * max(0.05, abs(math.cos(math.radians(la_h))))
            conjugates.append({
                "hemisphere": h_label,
                "probability": round(prob_h, 4),
                "map_lat_deg": round(la_h, 3),
                "map_lon_deg": round(lo_h, 3),
                "mean_lat_deg": round(la_m, 3),
                "mean_lon_deg": round(lo_m, 3),
                "uncertainty_1sigma_deg": [round(la_s, 3), round(lo_s, 3)],
                "uncertainty_1sigma_km": [round(lat_km_1s, 1), round(lon_km_1s, 1)],
            })
    conjugates.sort(key=lambda m: m["probability"], reverse=True)
    top = conjugates[0]

    t_cal_hpd = 15.0 if "natural_diurnal_sky_trajectory" in stacked_layers else 1.0
    dens_hpd = np.exp((ll_tot - float(np.max(ll_tot))) / t_cal_hpd)
    clat_hpd = np.maximum(np.cos(np.radians(lat2)), 1e-4)
    post_hpd = dens_hpd * clat_hpd
    post_hpd /= float(np.sum(post_hpd))
    cell_area_km2 = np.broadcast_to((MEAN_EARTH_R_KM ** 2) * math.radians(dlat_step) * math.radians(dlon_step) * clat_hpd, post_hpd.shape)
    ord_hpd = np.argsort(dens_hpd.ravel())[::-1]
    csum_hpd = np.cumsum(post_hpd.ravel()[ord_hpd])
    carea_hpd = np.cumsum(cell_area_km2.ravel()[ord_hpd])
    i50_hpd = min(len(ord_hpd) - 1, int(np.searchsorted(csum_hpd, 0.50)))
    i90_hpd = min(len(ord_hpd) - 1, int(np.searchsorted(csum_hpd, 0.90)))
    a50_km2, a90_km2 = float(carea_hpd[i50_hpd]), float(carea_hpd[i90_hpd])

    return {
        "mode": "COLDSTART_WHOLE_EARTH_NAV",
        "no_satellites": no_satellites,
        "no_pilot": no_pilot,
        "natural_only": natural_only,
        "stacked_layers": stacked_layers,
        "leo_coplanar": leo_meta,
        "iono_epochs_used": len(iono_epochs),
        "meteor_50m_epochs": len(met_eps),
        "skywave_doppler_epochs": len(skydop_rows),
        "riometer_cna_epochs": len(rio_rows),
        "sferic_tweek_epochs": len(tw_rows),
        "hi_21cm_epochs": len(hi_epochs),
        **({"hi_21cm_stack": hi_stack_meta} if hi_stack_meta else {}),
        "sso_137m_detections": len(sso_rows_137) + sum(1 for b, _ in sso_arcs if b == "137m"),
        "sso_436m_detections": len(sso_rows_436) + sum(1 for b, _ in sso_arcs if b == "436m"),
        "sso_137m_arcs_inverted": sso_137_inv,
        "sso_arcs_inverted": sso_all_inv,
        "galactic_dicke_epochs": len(gal_eps),
        "galactic_beam_model": win_gal_beam,
        "diurnal_1090m_epochs": (0 if natural_only else len(p1090_raw)),
        "solar_muf_scale": round(best_s_muf, 3),
        "muf_slope_db_per_hr": (round(muf_slope_db_hr, 3) if muf_slope_db_hr is not None else None),
        "map_lat_deg": top["map_lat_deg"],
        "map_lon_deg": top["map_lon_deg"],
        "posterior_mean_lat_deg": top["mean_lat_deg"],
        "posterior_mean_lon_deg": top["mean_lon_deg"],
        "uncertainty_1sigma_deg": top["uncertainty_1sigma_deg"],
        "uncertainty_1sigma_km": top["uncertainty_1sigma_km"],
        "credible_region_hpd": {
            "dispersion_scale": round(t_cal_hpd, 2),
            "area_50_km2": round(a50_km2, 1),
            "equiv_radius_50_km": round(math.sqrt(a50_km2 / math.pi), 1),
            "area_90_km2": round(a90_km2, 1),
            "equiv_radius_90_km": round(math.sqrt(a90_km2 / math.pi), 1),
        },
        "hemisphere_probability": top["probability"],
        "conjugate_solutions": conjugates,
    }


def solve_blackout_clock(
    survey_json: str,
    lat0: float,
    lon0: float,
    passes: list[str] | None = None,
    reference_date: str = "",
    no_satellites: bool = False,
    natural_only: bool = False,
) -> dict:
    """Recover absolute UTC clock offset at a known (lat0, lon0) station from passive sky and orbital observables."""
    all_files = list(dict.fromkeys([survey_json, *(passes or [])]))
    iono_epochs: list[dict] = []
    for fp in all_files:
        iono_epochs.extend(_extract_iono_epochs_from_file(fp))
    iono_epochs.sort(key=lambda e: float(e.get("utc", 0.0)))
    if not iono_epochs:
        raise SystemExit("Clock recovery requires at least one epoch in --survey-json")

    raw_last_utc = float(iono_epochs[-1]["utc"])
    base_shift = 0.0
    if reference_date.strip():
        dt_ref = datetime.datetime.strptime(reference_date.strip(), "%Y-%m-%d").replace(hour=12, tzinfo=datetime.timezone.utc)
        med_raw = float(np.median([float(e["utc"]) for e in iono_epochs]))
        base_shift = round((dt_ref.timestamp() - med_raw) / 86400.0) * 86400.0

    eps_shifted = [{**e, "utc": float(e["utc"]) + base_shift} for e in iono_epochs]
    dt_grid = np.linspace(-43200.0, 43080.0, 720)
    lon_virt = ((lon0 + 360.0 * (dt_grid / 86400.0) + 180.0) % 360.0) - 180.0
    lat_arr = np.array([lat0], dtype=np.float64)

    ll_clk = np.zeros(len(dt_grid), dtype=np.float64)
    if not natural_only:
        cl_prep_c, _, hf_open_c, span_clk_hr = _prepare_chapman_clusters(eps_shifted)
        s_muf_c = 0.58 if (span_clk_hr >= 8.0 and not hf_open_c) else 1.0
        ll_clk += _score_chapman_scales(cl_prep_c, lat_arr, lon_virt, [s_muf_c], use_jac_prior=False)[0][0]

    def _solar_tau_clk(ts_arr: np.ndarray) -> np.ndarray:
        return local_solar_hour_angle(ts_arr[:, None] + dt_grid[None, :], lon0)

    met_raw_c = [(float(e["utc"]), float(e["vhf_meteor_50m"]["ping_frames_6db"]), 1.0) for e in eps_shifted if isinstance(e.get("vhf_meteor_50m"), dict)]
    if (not natural_only) and len(met_raw_c) >= 6 and (max(v for _, v, _ in met_raw_c) - min(v for _, v, _ in met_raw_c)) >= 3.0:
        ts_m, vm_sl = circular_utc_voronoi_slots(met_raw_c, 2.0)
        if len(ts_m) >= 4 and float(np.max(vm_sl) - np.min(vm_sl)) >= 0.8:
            tau_m = _solar_tau_clk(ts_m)
            _, _, s_ds, s_da, *_ = j2000_solar_gmst(ts_m[:, None] + dt_grid[None, :])
            c_ds, c_da = np.sqrt(np.maximum(0.0, 1.0 - s_ds * s_ds)), np.sqrt(np.maximum(0.0, 1.0 - s_da * s_da))
            sl0, cl0 = math.sin(math.radians(lat0)), math.cos(math.radians(lat0))
            g_m = 0.72 * np.maximum(0.0, sl0 * s_da + cl0 * c_da * np.cos(tau_m - 0.5 * math.pi)) + 0.28 * np.maximum(0.0, sl0 * s_ds + cl0 * c_ds * np.cos(tau_m - math.pi))
            ll_clk += varpro_template_ll(np.log1p(vm_sl), g_m, min_sig2=0.04)

    coh_clk_chans = _coherent_galactic_channels(eps_shifted)
    if coh_clk_chans:
        _, t_map_c = _galactic_synchrotron_sky_map(lat_arr)
        for key_gc, low_vc in coh_clk_chans:
            gal_c = [(float(e["utc"]), float(e["galactic_dicke"][key_gc])) for e in eps_shifted if isinstance(e.get("galactic_dicke"), dict) and key_gc in e["galactic_dicke"]]
            if len(gal_c) >= 6 and (max(v for _, v in gal_c) - min(v for _, v in gal_c)) >= (0.20 if low_vc else 0.12):
                ts_g, yg = circular_utc_voronoi_slots([(t, v, 1.0) for t, v in gal_c], 1.0)
                if len(ts_g) >= 5:
                    gmst_g = j2000_solar_gmst(ts_g[:, None] + dt_grid[None, :])[0]
                    f_idx = ((gmst_g + math.radians(lon0)) % (2.0 * math.pi)) * (72.0 / (2.0 * math.pi))
                    i0_c = np.floor(f_idx).astype(np.int32) % 72
                    i1_c = (i0_c + 1) % 72
                    fr_c = f_idx - np.floor(f_idx)
                    interp_c = (1.0 - fr_c) * t_map_c[0, i0_c] + fr_c * t_map_c[0, i1_c]
                    tpl_c = np.log1p(0.85 * interp_c) if low_vc else interp_c
                    ll_clk += (1.0 / math.sqrt(len(coh_clk_chans))) * varpro_template_ll(yg, tpl_c, min_sig2=0.04)

    if not natural_only:
        p1090_raw_c = []
        for e in eps_shifted:
            b1 = e.get("lband_1090m")
            if isinstance(b1, dict):
                dur_s = float(sum(b1["windows_s"])) if isinstance(b1.get("windows_s"), list) and b1["windows_s"] else 8.0
                tot_f = float(b1.get("frames_total", b1.get("frames_8s", 0)))
                p1090_raw_c.append((float(e["utc"]), tot_f / max(1.0, dur_s), dur_s))
        if len(p1090_raw_c) >= 6:
            ts_a, rate_a = circular_utc_voronoi_slots(p1090_raw_c, 2.0)
            if len(ts_a) >= 4 and float(np.max(rate_a) - np.min(rate_a)) >= 0.40:
                ll_clk += varpro_template_ll(np.sqrt(rate_a + 0.05), _diurnal_1090_template(_solar_tau_clk(ts_a)), min_sig2=0.04)

    fitted_sso_nodes: list[tuple[str, float, float]] = []
    if not no_satellites:
        s137_c = [(float(e["utc"]), float(e["vhf_sso_137m"]["moving_tracks"])) for e in eps_shifted if isinstance(e.get("vhf_sso_137m"), dict) and int(e["vhf_sso_137m"].get("moving_tracks", 0)) >= 1 and "sso_arc" not in e["vhf_sso_137m"]]
        if s137_c:
            tau_s = _solar_tau_clk(np.array([r[0] for r in s137_c]))
            ws = np.array([r[1] for r in s137_c])[:, None]
            ll_s = np.sum(ws * np.cos(2.0 * (tau_s - (8.75 / 12.0) * math.pi)), axis=0)
            ll_clk += (ll_s - float(np.max(ll_s))) * (2.5 / math.sqrt(float(np.sum(ws))))
        for e in eps_shifted:
            for b_key, b_tag in (("vhf_sso_137m", "137m"), ("uhf_sso_436m", "436m")):
                bd = e.get(b_key)
                if isinstance(bd, dict) and isinstance(bd.get("sso_arc"), dict):
                    ta_s = np.array(bd["sso_arc"]["t_utc"], dtype=np.float64) + base_shift
                    fa_s = np.array(bd["sso_arc"]["f_hz"], dtype=np.float64)
                    if len(ta_s) >= 12:
                        ok_a, _, raan_a, _, _ = invert_sso_scurve_arc(ta_s, fa_s, lat0, b_tag, check_prograde=False)
                        if ok_a:
                            fitted_sso_nodes.append((b_tag, float(ta_s[0]), raan_a))
                            ll_clk += _sso_ltan_log_prior(_solar_tau_clk(np.array([float(ta_s[0])]))[0] + raan_a, b_tag, sharp=True)

    j_best = int(np.argmax(ll_clk))
    dt_map = float(dt_grid[j_best]) + 120.0 * refined_subbin_delta(ll_clk, j_best)
    p_clk = np.exp(ll_clk - np.max(ll_clk))
    p_clk /= np.sum(p_clk)
    ddt = ((dt_grid - dt_map + 43200.0) % 86400.0) - 43200.0
    p_w = np.where(np.abs(ddt) <= 10800.0, p_clk, 0.0)
    p_w /= max(1e-18, float(np.sum(p_w)))
    dt_mean = base_shift + dt_map + float(np.sum(p_w * ddt))
    dt_sig = float(np.sqrt(np.sum(p_w * (ddt ** 2))))
    dt_map_tot = base_shift + dt_map
    rec_utc = raw_last_utc + dt_map_tot
    rec_iso = datetime.datetime.fromtimestamp(rec_utc, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "mode": "BLACKOUT_UTC_CLOCK_RECOVERY",
        "station_lat_lon": [lat0, lon0],
        "no_satellites": no_satellites,
        "natural_only": natural_only,
        "sso_nodes_used": len(fitted_sso_nodes),
        "raw_final_epoch_utc": round(raw_last_utc, 3),
        "map_clock_offset_seconds": round(dt_map_tot, 2),
        "posterior_mean_offset_seconds": round(dt_mean, 2),
        "uncertainty_1sigma_seconds": round(dt_sig, 2),
        "recovered_utc_epoch": round(rec_utc, 3),
        "recovered_utc_iso": rec_iso,
    }


def solve_locate(args: argparse.Namespace) -> dict:
    """Dispatch single-station whole-Earth location, blackout UTC clock recovery, spoof auditing, TLE fixes, or zenith ephemeris."""
    passes = list(getattr(args, "passes", None) or [])
    if getattr(args, "tle", None):
        if len(passes) < 2:
            raise SystemExit("locate --tle requires two pass JSON files in --passes <pass1.json> <pass2.json>")
        return solve_tle_locate(passes[0], passes[1], str(args.tle))

    survey_json = getattr(args, "survey_json", None)
    if getattr(args, "ephem", False) or (not survey_json and getattr(args, "lat", None) is not None and getattr(args, "lon", None) is not None):
        return astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), float(args.lat), float(args.lon))

    if not survey_json:
        raise SystemExit("locate requires --survey-json <file> (or --tle <cat.tle> --passes p1 p2, or --lat <deg> --lon <deg> for zenith ephemeris)")

    no_sats = bool(getattr(args, "no_satellites", False))
    no_pilot = bool(getattr(args, "no_pilot", False))
    nat_only = bool(getattr(args, "natural_only", False))

    hi_stack_arg = getattr(args, "hi_stack", None)
    beam_model_arg = str(getattr(args, "beam_model", "baseline") or "baseline")

    if getattr(args, "claimed_lat", None) is not None and getattr(args, "claimed_lon", None) is not None:
        c_lat, c_lon = float(args.claimed_lat), float(args.claimed_lon)
        sol_pos = solve_coldstart_nav(survey_json, passes, no_satellites=no_sats, no_pilot=no_pilot, natural_only=nat_only, hi_stack=hi_stack_arg, beam_model=beam_model_arg)
        sol_clk = solve_blackout_clock(survey_json, c_lat, c_lon, passes, no_satellites=no_sats, natural_only=nat_only)
        phys_lat, phys_lon = float(sol_pos["map_lat_deg"]), float(sol_pos["map_lon_deg"])
        clk_off_s = float(sol_clk["map_clock_offset_seconds"])
        dist_km = geodesic_distance_km(c_lat, c_lon, phys_lat, phys_lon)
        return {
            "mode": "RECEIVER_SPOOF_AND_CLOCK_AUDIT",
            "claimed_lat_lon": [c_lat, c_lon],
            "physical_lat_lon": [phys_lat, phys_lon],
            "position_discrepancy_km": round(dist_km, 2),
            "clock_discrepancy_seconds": round(clk_off_s, 2),
            "location_spoof_flagged": bool(dist_km > float(getattr(args, "pos_tol_km", 250.0))),
            "clock_tamper_flagged": bool(abs(clk_off_s) > float(getattr(args, "clock_tol_s", 900.0))),
        }

    if getattr(args, "lat", None) is not None and getattr(args, "lon", None) is not None:
        return solve_blackout_clock(
            survey_json,
            float(args.lat),
            float(args.lon),
            passes,
            reference_date=str(getattr(args, "reference_date", "") or ""),
            no_satellites=no_sats,
            natural_only=nat_only,
        )

    return solve_coldstart_nav(survey_json, passes, no_satellites=no_sats, no_pilot=no_pilot, natural_only=nat_only, hi_stack=hi_stack_arg, beam_model=beam_model_arg)


def solve_origin(args: argparse.Namespace) -> dict:
    """Classify a single-station RF emission (orbital, airborne, sidereal, stationary, or OTH skywave) and invert Keplerian gravimetry."""
    lat0 = float(args.lat)
    lon0_opt = getattr(args, "lon", None)
    no_pilot = bool(getattr(args, "no_pilot", False))
    src_str = str(args.input_file).strip()
    is_uri = src_str.startswith(("kiwi://", "spyserver://", "http://", "https://"))
    in_path = pathlib.Path(src_str)

    skywave_blk: dict | None = None
    grav_fit: dict | None = None
    ts_tr = np.zeros(0, dtype=np.float64)
    fs_tr = np.zeros(0, dtype=np.float64)
    f_nom = float(args.freq_mhz) * 1e6 if getattr(args, "freq_mhz", None) else 0.0
    multipath_delay_ms: float | None = None

    if is_uri or in_path.suffix.lower() in (".iq", ".wav", ".cf32", ".fc32", ".cfile", ".cs16", ".sc16", ".s16", ".cs8", ".sc8", ".s8"):
        iq, fs_raw, t0_iq, uri_mhz = load_iq_source(src_str, default_rate_hz=float(getattr(args, "rate_hz", 2_048_000)))
        rate_hz = int(round(fs_raw))
        if f_nom <= 0.0 and uri_mhz is not None:
            f_nom = float(uri_mhz) * 1e6
        dec_env = max(1, rate_hz // 20_000)
        fs_env = rate_hz / float(dec_env)
        n_env = len(iq) // dec_env
        if n_env >= 512:
            p_env = (np.abs(iq[: n_env * dec_env]) ** 2).reshape(n_env, dec_env).mean(axis=1).astype(np.float64)
            p_env -= np.mean(p_env)
            n_acf = 1 << int(math.ceil(math.log2(2 * len(p_env))))
            acf = np.fft.irfft(np.abs(np.fft.rfft(p_env, n=n_acf)) ** 2)[: len(p_env)]
            acf /= max(1e-18, float(acf[0]))
            k_lo, k_hi = max(3, int(round(0.00065 * fs_env))), min(len(acf) - 2, int(round(0.0045 * fs_env)))
            if k_hi > k_lo + 4:
                seg_acf = acf[k_lo:k_hi]
                med_a = float(np.median(seg_acf))
                mad_a = float(np.median(np.abs(seg_acf - med_a))) * 1.4826 + 1e-9
                pk_k = int(np.argmax(seg_acf))
                if (float(seg_acf[pk_k]) - med_a) / mad_a >= 5.5:
                    multipath_delay_ms = 1000.0 * float(k_lo + pk_k) / fs_env
        ts_tr, fs_tr = extract_iq_carrier_track(iq, float(rate_hz), t0_iq, f_center_hz=(f_nom if f_nom > 0 else 100e6), step_s=0.5, nfft=32768, min_snr_db=8.0)
        if f_nom <= 0.0 and len(fs_tr):
            f_nom = round(float(np.median(fs_tr)), -3)
    else:
        data = json.loads(in_path.read_text(encoding="utf-8-sig"))
        arc = data.get("leo_arc") or data.get("iridium_arc") or data
        bursts = arc.get("bursts") or arc.get("bursts_sample") or []
        if bursts:
            grav_fit = fit_tracks_and_invert_orbit(bursts, lat0, pilots=arc.get("pilots"), ignore_pilots=no_pilot)
            if lon0_opt is None:
                return grav_fit
        if isinstance(data.get("hf_skywave"), dict):
            skywave_blk = data["hf_skywave"]
            f_nom = float(skywave_blk["f_mhz"]) * 1e6
            if skywave_blk.get("multipath_delay_ms") is not None:
                multipath_delay_ms = float(skywave_blk["multipath_delay_ms"])
        elif isinstance(data.get("sso_arc"), dict):
            ts_tr = np.array(data["sso_arc"]["t_utc"], dtype=np.float64)
            fs_tr = np.array(data["sso_arc"]["f_hz"], dtype=np.float64)
            f_nom = round(float(np.median(fs_tr)), -2)
        elif isinstance(data.get("track"), list) and data["track"]:
            ts_tr = np.array([float(x["t"]) for x in data["track"]], dtype=np.float64)
            fs_tr = np.array([float(x["f_hz"]) for x in data["track"]], dtype=np.float64)
            f_nom = float(data.get("f_nom_hz", round(float(np.median(fs_tr)), -2)))
        else:
            ts_tr, fs_tr, f_nom, _ = _extract_dominant_track_from_file(str(in_path), ignore_pilots=no_pilot)
            if len(ts_tr) < 6 and bursts:
                b_clean = [{k: v for k, v in b.items() if k != "f_corr_hz"} for b in bursts] if no_pilot else bursts
                pts, f_ref_b = _normalize_burst_channels(b_clean, None if no_pilot else arc.get("pilots"))
                t0_b = float(bursts[0]["t"])
                ts_tr = np.array([t0_b + p[1] for p in pts], dtype=np.float64)
                fs_tr = np.array([p[2] for p in pts], dtype=np.float64)
                f_nom = f_ref_b

    if lon0_opt is None:
        raise SystemExit("origin requires --lon <deg> when classifying skywave, sidereal, airborne, or sub-satellite coordinates")
    lon0 = float(lon0_opt)

    if (f_nom > 0.0 and f_nom <= 36.5e6) and (skywave_blk is not None or multipath_delay_ms is not None):
        f_mhz_sw = f_nom / 1e6
        r_e, r_ion = MEAN_EARTH_R_KM, MEAN_EARTH_R_KM + F2_PEAK_KM
        d_grid = np.linspace(250.0, 3800.0, 711)
        th_g = d_grid / r_e
        s1_g = np.sqrt(r_e * r_e + r_ion * r_ion - 2.0 * r_e * r_ion * np.cos(0.5 * th_g))
        s2_g = np.sqrt(r_e * r_e + r_ion * r_ion - 2.0 * r_e * r_ion * np.cos(0.25 * th_g))
        dtau_ms_g = ((4.0 * s2_g - 2.0 * s1_g) / C_KMS) * 1000.0
        if multipath_delay_ms is not None:
            d_est_km = float(d_grid[int(np.argmin(np.abs(dtau_ms_g - multipath_delay_ms)))])
            d_cands = np.linspace(max(250.0, d_est_km - 220.0), min(3800.0, d_est_km + 220.0), 19)
        else:
            d_est_km, d_cands = 1600.0, np.linspace(500.0, 3500.0, 25)

        az_grid = np.linspace(0.0, 358.0, 180)
        mid_lats, mid_lons = great_circle_destination(lat0, lon0, (0.5 * d_cands)[:, None], az_grid[None, :])
        tx_lats, tx_lons = great_circle_destination(lat0, lon0, d_cands[:, None], az_grid[None, :])
        th_c = d_cands / r_e
        s1_c = np.sqrt(r_e * r_e + r_ion * r_ion - 2.0 * r_e * r_ion * np.cos(0.5 * th_c))
        sin_inc = (r_e * np.sin(0.5 * th_c)) / s1_c
        sec_inc = 1.0 / np.sqrt(np.maximum(0.06, 1.0 - sin_inc * sin_inc))
        sec_ref = 1.0 / math.sqrt(1.0 - ((r_e * math.cos(math.radians(12.0))) / r_ion) ** 2)
        obliq_scale = (sec_inc / sec_ref)[:, None]

        ll_sw = np.zeros((len(d_cands), len(az_grid)), dtype=np.float64)
        if multipath_delay_ms is not None:
            ll_sw += -0.5 * (((d_cands - d_est_km) / 95.0) ** 2)[:, None]

        sw_epochs = (skywave_blk or {}).get("epochs") or []
        lat_l, lon_l = np.linspace(-80.0, 80.0, 161), np.linspace(-180.0, 179.0, 360)
        i_ml = np.clip(np.round((mid_lats + 80.0) / 1.0).astype(int), 0, 160)
        j_ml = np.clip(np.round((mid_lons + 180.0) / 1.0).astype(int), 0, 359)
        for ep_s in sw_epochs:
            mg_s, _, _ = chapman_muf_grid(float(ep_s["utc"]), lat_l, lon_l)
            muf_mid = mg_s[i_ml, j_ml] * obliq_scale
            if bool(ep_s.get("open", float(ep_s.get("snr_db", 10.0)) >= 6.0)):
                ll_sw += np.where(muf_mid >= f_mhz_sw, -0.15 * ((muf_mid - f_mhz_sw) / 4.5) ** 2, -0.5 * ((f_mhz_sw - muf_mid) / 0.85) ** 2)
            else:
                ll_sw += np.where(muf_mid < f_mhz_sw, 0.0, -0.5 * ((muf_mid - f_mhz_sw) / 0.85) ** 2)

        id_b, ia_b = np.unravel_index(int(np.argmax(ll_sw)), ll_sw.shape)
        return {
            "classification": "SKYWAVE_OTH_TERRESTRIAL",
            "carrier_mhz": round(f_mhz_sw, 4),
            "multipath_delay_ms": (round(multipath_delay_ms, 4) if multipath_delay_ms is not None else None),
            "estimated_range_km": round(float(d_cands[id_b]), 1),
            "estimated_azimuth_deg": round(float(az_grid[ia_b]), 1),
            "estimated_origin_lat_deg": round(float(tx_lats[id_b, ia_b]), 2),
            "estimated_origin_lon_deg": round(float(tx_lons[id_b, ia_b]), 2),
        }

    if len(ts_tr) < 6:
        raise SystemExit("origin requires at least 6 carrier measurements or an HF skywave observation")

    t_r = ts_tr - ts_tr[0]
    span_s = float(t_r[-1])
    t_mid = 0.5 * span_s
    c_lin = np.polyfit(t_r - t_mid, fs_tr, deg=1)
    rms_lin = float(np.sqrt(np.mean((fs_tr - np.polyval(c_lin, t_r - t_mid)) ** 2)))
    slope_hz_s = float(c_lin[0])

    if abs(slope_hz_s) <= 0.45 and rms_lin <= 10.0 and span_s < 900.0:
        return {
            "classification": "STATIONARY_TERRESTRIAL",
            "carrier_mhz": round(f_nom / 1e6, 6),
            "span_seconds": round(span_s, 2),
            "drift_hz_per_s": round(slope_hz_s, 4),
            "residual_rms_hz": round(rms_lin, 2),
        }

    if span_s >= 900.0:
        lst_s = j2000_solar_gmst(ts_tr)[0] + math.radians(lon0)
        v_eq = (OMEGA_EARTH * WGS84_A * math.cos(math.radians(lat0))) * (f_nom / C_MPS)
        x_sid = np.column_stack([np.ones_like(lst_s), v_eq * np.sin(lst_s), -v_eq * np.cos(lst_s)])
        b_sid = np.linalg.lstsq(x_sid, fs_tr, rcond=None)[0]
        rms_sid = float(np.sqrt(np.mean((fs_tr - x_sid @ b_sid) ** 2)))
        cos_dec_est = math.hypot(float(b_sid[1]), float(b_sid[2]))
        if rms_sid <= 12.0 and rms_sid < 0.55 * rms_lin and 0.05 <= cos_dec_est <= 1.08:
            return {
                "classification": "SIDEREAL_EXTRASOLAR",
                "carrier_mhz": round(f_nom / 1e6, 6),
                "estimated_ra_deg": round(math.degrees(math.atan2(float(b_sid[2]), float(b_sid[1]))) % 360.0, 3),
                "estimated_abs_dec_deg": round(math.degrees(math.acos(min(1.0, cos_dec_est))), 3),
                "residual_rms_hz": round(rms_sid, 2),
            }

    def _air_res(pa: np.ndarray) -> np.ndarray:
        dt_a = t_r - float(pa[0])
        v_a, d_a, df_a = float(pa[1]), float(pa[2]), float(pa[3])
        rdot_a = (v_a * v_a * dt_a) / np.sqrt(d_a * d_a + (v_a * dt_a) ** 2)
        ftx_a = f_nom + df_a
        return (ftx_a - ftx_a * (rdot_a / C_MPS)) - fs_tr

    sol_air = solve_nls(_air_res, np.array([t_mid, 240.0, 8000.0, float(np.median(fs_tr) - f_nom)]), [-120.0, 25.0, 200.0, -120000.0], [span_s + 120.0, 950.0, 80000.0, 120000.0], max_nfev=80)
    rms_air = float(np.sqrt(np.mean(sol_air.fun ** 2)))

    r_e_loc = local_earth_radius_m(lat0)
    sol_sph0 = solve_nls(
        lambda ps: _project_pass_nuisance(t_r, spherical_shell_doppler(t_r, float(ps[0]), float(ps[1]), float(ps[2]), f_nom, float(ps[3]), r_e_loc) - fs_tr, no_pilot),
        np.array([t_mid, 0.05, 750.0, float(np.median(fs_tr) - f_nom)]),
        [-220.0, 1e-4, 340.0, -120000.0],
        [span_s + 220.0, 0.50, 1600.0, 120000.0],
        soft_scale=30.0,
    )
    t_tca_0 = float(sol_sph0.x[0])
    h_seed_o = float(np.clip(sol_sph0.x[2], 360.0, 1550.0))
    om_seed_o = math.sqrt(GM_EARTH / ((WGS84_A + h_seed_o * 1000.0) ** 3))

    lr0 = math.radians(lat0)
    sun_mean_rate = 2.0 * math.pi / (365.24219 * 86400.0)
    best_orb = None
    for inc_seed, i_lo, i_hi in ((86.4, 74.0, 92.0), (98.2, 95.5, 102.5), (53.0, 28.0, 73.5)):
        ir0 = math.radians(inc_seed)
        if abs(math.tan(ir0)) > 0.1 and abs(math.tan(lr0) / math.tan(ir0)) > 0.98:
            continue
        for br_o in (0, 1):
            rc_base, u_tca_b = orbital_tangent_seed(lat0, inc_seed, br_o)
            for s_off in (-0.08, +0.08):
                rc_o = rc_base + s_off
                us_o = u_tca_b - om_seed_o * t_tca_0
                sol_o = solve_nls(
                    lambda po: _project_pass_nuisance(t_r, eci_rotating_doppler(t_r, float(po[1]), float(po[0]), float(po[2]), 0.0, f_nom, lat0, inc_deg=float(po[3]))[0] - fs_tr, no_pilot),
                    np.array([rc_o, us_o, h_seed_o, inc_seed]),
                    [rc_o - 0.55, -2.0 * np.pi, max(340.0, h_seed_o - 180.0), i_lo],
                    [rc_o + 0.55, 2.0 * np.pi, min(1650.0, h_seed_o + 180.0), i_hi],
                    max_nfev=75,
                )
                rms_o = float(np.sqrt(np.mean(sol_o.fun ** 2)))
                _, _, _, _, rd_cand = j2_secular_rates(float(sol_o.x[2]), float(sol_o.x[3]))
                eff_rms = rms_o * (0.97 if abs(rd_cand - sun_mean_rate) / sun_mean_rate <= 0.15 else 1.0)
                if best_orb is None or eff_rms < best_orb[0]:
                    best_orb = (eff_rms, rms_o, br_o, float(sol_o.x[0]), float(sol_o.x[1]), float(sol_o.x[2]), float(sol_o.x[3]))

    if best_orb is None or (rms_air < 0.70 * best_orb[1] and float(sol_air.x[1]) < 900.0):
        return {
            "classification": "AIRBORNE_SUBORBITAL",
            "carrier_mhz": round(f_nom / 1e6, 6),
            "estimated_speed_mps": round(float(sol_air.x[1]), 1),
            "slant_range_min_km": round(float(sol_air.x[2]) / 1000.0, 2),
            "residual_rms_hz": round(rms_air, 2),
        }

    _, rms_f, br_f, raan_rel_f, u0_f, h_f, inc_f = best_orb
    a_f, _, gam_f, om_u_f, raan_dot_f = j2_secular_rates(h_f, inc_f)
    ci_f, si_f = math.cos(math.radians(inc_f)), math.sin(math.radians(inc_f))
    if abs(raan_dot_f - sun_mean_rate) / sun_mean_rate <= 0.18:
        orb_regime = "SUN_SYNCHRONOUS_LEO"
    elif inc_f < 76.0:
        orb_regime = "PROGRADE_MID_INCLINATION_LEO"
    elif inc_f <= 94.0:
        orb_regime = "POLAR_WALKER_LEO"
    else:
        orb_regime = "RETROGRADE_LEO"

    t_fine = np.linspace(-60.0, span_s + 60.0, 2401)
    _, rho_fine = eci_rotating_doppler(t_fine, u0_f, raan_rel_f, h_f, 0.0, f_nom, lat0, inc_deg=inc_f)
    i_tca = int(np.argmin(rho_fine))
    t_tca, rho_min = float(t_fine[i_tca]), float(rho_fine[i_tca])
    sin_el = (a_f * a_f - r_e_loc * r_e_loc - rho_min * rho_min) / (2.0 * r_e_loc * rho_min)
    el_max = math.degrees(math.asin(float(np.clip(sin_el, -1.0, 1.0))))

    u_tca, rn_tca = u0_f + om_u_f * t_tca, raan_rel_f + raan_dot_f * t_tca
    r_orb_m = a_f * (1.0 - 0.5 * gam_f * (3.0 * si_f * si_f - 2.0))
    xs = r_orb_m * (math.cos(rn_tca) * math.cos(u_tca) - math.sin(rn_tca) * math.sin(u_tca) * ci_f)
    ys = r_orb_m * (math.sin(rn_tca) * math.cos(u_tca) + math.cos(rn_tca) * math.sin(u_tca) * ci_f)
    zs = r_orb_m * (math.sin(u_tca) * si_f)
    th_tca = OMEGA_EARTH * t_tca
    x_loc = xs * math.cos(th_tca) + ys * math.sin(th_tca)
    y_loc = -xs * math.sin(th_tca) + ys * math.cos(th_tca)
    sub_lon = ((lon0 + math.degrees(math.atan2(y_loc, x_loc)) + 180.0) % 360.0) - 180.0
    sub_lat = math.degrees(math.atan2(zs, (1.0 - WGS84_E2) * math.hypot(x_loc, y_loc)))

    gmst0_r, ras0, *_ = j2000_solar_gmst(float(ts_tr[0]))
    raan_eci_deg = (math.degrees(float(gmst0_r)) + lon0 + math.degrees(raan_rel_f)) % 360.0
    ltan_hr = (((math.radians(raan_eci_deg) - float(ras0) + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)) * 24.0

    out_orb = {
        "classification": "SPACEBORNE_ORBITAL",
        "orbital_regime": orb_regime,
        "orbital_branch": ("ascending" if br_f == 0 else "descending"),
        "carrier_mhz": round(f_nom / 1e6, 6),
        "altitude_km": round(h_f, 1),
        "inclination_deg": round(inc_f, 2),
        "raan_eci_deg": round(raan_eci_deg, 2),
        "ltan_solar_hours": round(ltan_hr, 2),
        "slant_range_min_km": round(rho_min / 1000.0, 2),
        "max_elevation_deg": round(el_max, 2),
        "subsat_tca_lat_deg": round(sub_lat, 2),
        "subsat_tca_lon_deg": round(sub_lon, 2),
        "residual_rms_hz": round(rms_f, 2),
    }
    if grav_fit is not None and grav_fit.get("tracks"):
        out_orb["gravimetry"] = grav_fit["tracks"]
    return out_orb


def _http_get_bytes(url: str, timeout: float = 20.0) -> bytes:
    """Fetch public radio observation payloads over HTTP with generic client headers."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        enc = (resp.headers.get("Content-Encoding") or "").lower()
    if "gzip" in enc or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw


def capture_kiwisdr_iq(
    host: str,
    port: int,
    freq_khz: float,
    seconds: float,
    return_gps_flag: bool = False,
    return_meta: bool = False,
):
    """Stream GPSDO-timestamped 12 kHz complex IQ from a public KiwiSDR WebSocket endpoint."""
    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    ts_tag = int(time.time())
    path = f"/kiwi/{ts_tag}/SND"
    with socket.create_connection((host, int(port)), timeout=6.0) as sock:
        sock.settimeout(6.0)
        hs = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Origin: http://{host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(hs.encode("ascii"))
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            ch = sock.recv(4096)
            if not ch:
                raise RuntimeError(f"KiwiSDR handshake closed by {host}:{port}")
            buf.extend(ch)
        del buf[: buf.index(b"\r\n\r\n") + 4]

        def _rx_bytes(n_bytes: int) -> bytes:
            while len(buf) < n_bytes:
                c = sock.recv(max(4096, n_bytes - len(buf)))
                if not c:
                    raise EOFError("KiwiSDR stream ended early")
                buf.extend(c)
            out = bytes(buf[:n_bytes])
            del buf[:n_bytes]
            return out

        def _ws_send_bin(msg: str) -> None:
            mb = msg.encode("ascii")
            mask = os.urandom(4)
            ln = len(mb)
            head = bytearray([0x82, 0x80 | ln]) if ln < 126 else bytearray([0x82, 0x80 | 126]) + struct.pack(">H", ln)
            sock.sendall(bytes(head) + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(mb)))

        _ws_send_bin("SET auth t=kiwi p=#")
        sr_exact: float | None = None
        iq_chunks: list[np.ndarray] = []
        pkt_gps: list[tuple[int, float]] = []
        n_got = 0
        t_wall_start = time.time()
        t_deadline = t_wall_start + seconds + 7.5
        while (sr_exact is None or n_got < int(round((seconds + 1.0) * sr_exact))) and time.time() < t_deadline:
            b0, b1 = _rx_bytes(2)
            opcode = b0 & 0x0F
            plen = b1 & 0x7F
            if plen == 126:
                plen = struct.unpack(">H", _rx_bytes(2))[0]
            elif plen == 127:
                plen = struct.unpack(">Q", _rx_bytes(8))[0]
            mk = _rx_bytes(4) if (b1 & 0x80) else None
            pl = _rx_bytes(plen)
            if mk is not None:
                pl = bytes(x ^ mk[i & 3] for i, x in enumerate(pl))
            if opcode == 0x08:
                break
            if pl[:3] == b"MSG":
                txt = pl[4:].decode("utf-8", errors="replace")
                if "too_busy=1" in txt or "badp=1" in txt:
                    raise RuntimeError(f"KiwiSDR {host}:{port} busy or restricted")
                if sr_exact is None and "sample_rate=" in txt:
                    for tok in txt.split():
                        if tok.startswith("sample_rate="):
                            sr_exact = float(tok.split("=", 1)[1])
                            break
                    if sr_exact is not None:
                        r_in = int(round(sr_exact))
                        for cmd_s in (
                            f"SET AR OK in={r_in} out=44100",
                            f"SET mod=iq low_cut=-5000 high_cut=5000 freq={freq_khz:.3f}",
                            "SET agc=0 hang=0 thresh=-100 slope=0 decay=1000 manGain=50",
                            "SET compression=0",
                            "SET squelch=0 max=0",
                        ):
                            _ws_send_bin(cmd_s)
            elif pl[:3] == b"SND" and len(pl) > 20:
                has_gps_hdr = (len(pl) >= 2068) and ((len(pl) - 20) % 4 == 0)
                off = 20 if has_gps_hdr else 10
                if has_gps_hdr:
                    gps_sol, _, gs, gns = struct.unpack("<BBII", pl[10:20])
                    if gs > 0 and gps_sol < 200:
                        pkt_gps.append((n_got, float(gs) + float(gns) * 1.0e-9))
                pcm = pl[off:]
                n_pairs = len(pcm) // 4
                if n_pairs > 0:
                    s16 = np.frombuffer(pcm[: n_pairs * 4], dtype=">i2").astype(np.float64)
                    iq_c = s16[0::2] + 1j * s16[1::2]
                    iq_chunks.append(iq_c)
                    n_got += len(iq_c)
                if len(iq_chunks) % 25 == 0:
                    _ws_send_bin("SET keepalive")
    if not iq_chunks:
        raise RuntimeError(f"No IQ frames received from KiwiSDR {host}:{port}")
    iq_raw = np.concatenate(iq_chunks)
    iq_raw -= np.mean(iq_raw)
    rate_nom = 12_000.0
    is_clone = (sr_exact is not None and abs(sr_exact - 12_000.0) <= 0.05) or (int(port) in (8888, 18073))
    hw_class = "kiwi_122m" if is_clone else "kiwi_66m"
    if len(pkt_gps) >= 8:
        ks_p = np.array([p[0] for p in pkt_gps], dtype=np.float64)
        ts_raw = np.array([p[1] for p in pkt_gps], dtype=np.float64)
        ts_p = ts_raw[0] + ((ts_raw - ts_raw[0] + 302_400.0) % 604_800.0) - 302_400.0
        slp, t_gps0 = np.polyfit(ks_p, ts_p, 1)
        sr_gps = 1.0 / float(slp)
        gps_jitter_us = float(np.sqrt(np.mean((ts_p - (slp * ks_p + t_gps0)) ** 2))) * 1.0e6
        if 11980.0 <= sr_gps <= 12020.0 and gps_jitter_us <= 2500.0:
            gps_now = time.time() - 315_964_800.0 + 18.0
            week_base_unix = math.floor((gps_now - float(t_gps0)) / 604_800.0 + 0.5) * 604_800.0 + 315_964_800.0 - 18.0
            t_utc0 = week_base_unix + float(t_gps0)
            n_out = min(int(round(seconds * rate_nom)), max(0, int(math.floor(((len(iq_raw) - 9.0) / sr_gps) * rate_nom))))
            iq_sync = kaiser_sinc_resample(iq_raw, sr_gps, rate_nom, t0_shift_s=0.0, n_out=n_out).astype(np.complex64)
            if return_meta:
                return iq_sync, rate_nom, t_utc0, {
                    "has_gps": True,
                    "hw_class": hw_class,
                    "sr_adc_hz": round(float(sr_exact or sr_gps), 4),
                    "sr_gps_hz": round(float(sr_gps), 5),
                    "gps_jitter_us": round(gps_jitter_us, 2),
                }
            if return_gps_flag:
                return iq_sync, rate_nom, t_utc0, True
            return iq_sync, rate_nom, t_utc0
    sr_use = sr_exact if sr_exact is not None else rate_nom
    iq_trim = iq_raw[: int(round(seconds * sr_use))].astype(np.complex64)
    if return_meta:
        return iq_trim, sr_use, t_wall_start, {
            "has_gps": False,
            "hw_class": hw_class,
            "sr_adc_hz": round(float(sr_use), 4),
            "sr_gps_hz": None,
            "gps_jitter_us": None,
        }
    if return_gps_flag:
        return iq_trim, sr_use, t_wall_start, False
    return iq_trim, sr_use, t_wall_start


def capture_spyserver_iq(host: str, port: int, freq_hz: int, seconds: float) -> tuple[np.ndarray, float, float]:
    """Stream Int16 complex IQ from a public Airspy SpyServer TCP endpoint."""
    with socket.create_connection((host, int(port)), timeout=6.0) as sock:
        sock.settimeout(6.0)

        def _send_cmd(cmd_id: int, body: bytes) -> None:
            sock.sendall(struct.pack("<II", cmd_id, len(body)) + body)

        _send_cmd(0, struct.pack("<I", 0x02000600) + b"blindfix")
        _send_cmd(2, struct.pack("<II", 1, 1))           # SETTING_STREAMING_MODE = STREAM_MODE_IQ_ONLY
        _send_cmd(2, struct.pack("<II", 102, 2))         # SETTING_IQ_FORMAT = STREAM_FORMAT_INT16
        _send_cmd(2, struct.pack("<II", 101, int(freq_hz)))
        _send_cmd(2, struct.pack("<II", 0, 1))           # SETTING_STREAMING_ENABLED = 1

        def _rx_n(nb: int) -> bytes:
            b = bytearray()
            while len(b) < nb:
                c = sock.recv(nb - len(b))
                if not c:
                    raise EOFError("SpyServer closed connection")
                b.extend(c)
            return bytes(b)

        rate_hz = 600_000.0
        chunks: list[np.ndarray] = []
        t0 = time.time()
        while (time.time() - t0) < seconds:
            hdr = _rx_n(20)
            dev_id, msg_type, _, _, body_len = struct.unpack("<5I", hdr)
            body = _rx_n(body_len)
            if (msg_type & 0xFFFF) == 0 and body_len >= 40:
                max_sr = struct.unpack("<I", body[8:12])[0]
                min_dec = struct.unpack("<I", body[24:28])[0]
                dec_use = min_dec + 2 if min_dec < 12 else min_dec
                if max_sr > 0 and dec_use < 24:
                    rate_hz = float(max_sr >> dec_use)
                _send_cmd(2, struct.pack("<II", 1, 1))
                _send_cmd(2, struct.pack("<II", 100, int(dec_use)))
                _send_cmd(2, struct.pack("<II", 101, int(freq_hz)))
                _send_cmd(2, struct.pack("<II", 0, 1))
            elif (msg_type & 0xFFFF) == 100 and body_len >= 2:
                u8 = np.frombuffer(body[: (body_len // 2) * 2], dtype=np.uint8).astype(np.float32) - 127.5
                chunks.append(u8[0::2] + 1j * u8[1::2])
            elif (msg_type & 0xFFFF) == 101 and body_len >= 4:
                s16 = np.frombuffer(body[: (body_len // 4) * 4], dtype="<i2").astype(np.float32)
                chunks.append(s16[0::2] + 1j * s16[1::2])
            elif (msg_type & 0xFFFF) == 103 and body_len >= 8:
                f32 = np.frombuffer(body[: (body_len // 8) * 8], dtype="<f4")
                chunks.append(f32[0::2] + 1j * f32[1::2])
    if not chunks:
        raise RuntimeError(f"No IQ blocks received from SpyServer {host}:{port}")
    iq_all = np.concatenate(chunks)
    iq_all -= np.mean(iq_all)
    return iq_all, rate_hz, t0


def fetch_satnogs_observations(obs_ids: list[int]) -> list[dict]:
    """Fetch public SatNOGS ground-station observation metadata and archive URLs."""
    records = []
    for oid in obs_ids:
        raw = _http_get_bytes(f"https://network.satnogs.org/api/observations/{int(oid)}/?format=json")
        obj = json.loads(raw.decode("utf-8"))
        records.append({
            "id": int(oid),
            "station_lat": float(obj["station_lat"]),
            "station_lon": float(obj["station_lng"]),
            "start_iso": obj.get("start"),
            "end_iso": obj.get("end"),
            "archive_url": obj.get("payload") or obj.get("waterfall"),
        })
    return records


def _parse_lat_lon_pair(val: str | None) -> tuple[float, float] | None:
    """Parse a comma-separated 'lat,lon' string into a pair of floating-point degrees."""
    if not val or not str(val).strip():
        return None
    pts = [float(x.strip()) for x in str(val).split(",")]
    if len(pts) != 2:
        raise SystemExit(f"Expected 'lat,lon' coordinate pair, got: {val}")
    return pts[0], pts[1]


def _parse_bbox_spec(val: str | None) -> tuple[float, float, float, float] | None:
    """Parse a 'lat_min,lat_max,lon_min,lon_max' bounding-box string into a 4-tuple of degrees."""
    if not val or not str(val).strip():
        return None
    pts = [float(x.strip()) for x in str(val).split(",")]
    if len(pts) != 4:
        raise SystemExit(f"Expected 'lat_min,lat_max,lon_min,lon_max' bbox, got: {val}")
    return pts[0], pts[1], pts[2], pts[3]


def _parse_near_spec(val: str | None) -> tuple[float, float, float] | None:
    """Parse a 'lat,lon,radius_km' geodesic cap string into a 3-tuple."""
    if not val or not str(val).strip():
        return None
    pts = [float(x.strip()) for x in str(val).split(",")]
    if len(pts) != 3:
        raise SystemExit(f"Expected 'lat,lon,radius_km' for --near, got: {val}")
    return pts[0], pts[1], pts[2]


def discover_global_receivers(
    freq_hz: float,
    seconds: float = 8.0,
    network: str = "all",
    max_stations: int = 0,
    min_spacing_km: float = 0.0,
    require_gps: bool = False,
    genuine_kiwi: bool = False,
    bbox: tuple[float, float, float, float] | None = None,
    near_target: tuple[float, float, float] | None = None,
    azimuth_target: tuple[float, float] | None = None,
) -> list[dict]:
    """Query and filter online public KiwiSDR and Airspy SpyServer directories with azimuthal GDOP stratification."""
    net_m = network.strip().lower()
    f_hz = float(freq_hz)
    dur_s = float(seconds)
    pool_out: list[dict] = []

    def _in_region(la: float, lo: float) -> bool:
        if bbox is not None:
            la0, la1, lo0, lo1 = bbox
            if not (la0 <= la <= la1):
                return False
            if lo0 <= lo1:
                if not (lo0 <= lo <= lo1):
                    return False
            elif not (lo >= lo0 or lo <= lo1):
                return False
        if near_target is not None:
            if geodesic_distance_km(la, lo, near_target[0], near_target[1]) > near_target[2]:
                return False
        return True

    if net_m in ("all", "kiwi") and 0.0 <= f_hz <= 32_000_000.0:
        f_khz = f_hz / 1000.0
        txt_kw = ""
        for kw_url in ("http://rx.linkfanel.net/kiwisdr_com.js", "http://kiwisdr.com/.public/"):
            with contextlib.suppress(Exception):
                txt_kw = _http_get_bytes(kw_url, timeout=15.0).decode("utf-8", errors="replace")
                if "[" in txt_kw and "]" in txt_kw:
                    break
        if "[" in txt_kw and "]" in txt_kw:
            arr_s = re.sub(r",\s*\]", "]", txt_kw[txt_kw.index("[") : txt_kw.rindex("]") + 1])
            with contextlib.suppress(Exception):
                for nd in json.loads(arr_s):
                    if str(nd.get("offline", "no")).lower() != "no":
                        continue
                    free_sl = int(nd.get("users_max", 0)) - int(nd.get("users", 99))
                    if free_sl < 1:
                        continue
                    fixes = int(nd.get("fixes_min", 0))
                    if require_gps and fixes < 1:
                        continue
                    m_gps = re.search(r"\(([-\d.]+),\s*([-\d.]+)\)", str(nd.get("gps", "")))
                    if not m_gps:
                        continue
                    lat, lon = float(m_gps.group(1)), float(m_gps.group(2))
                    if (abs(lat) < 0.01 and abs(lon) < 0.01) or not _in_region(lat, lon):
                        continue
                    b_str = str(nd.get("bands", "0-30000000"))
                    m_b = re.match(r"(\d+)-(\d+)", b_str)
                    if m_b and not (float(m_b.group(1)) <= f_hz <= float(m_b.group(2))):
                        continue
                    m_u = re.match(r"https?://([^/:]+)(?::(\d+))?", str(nd.get("url", "")))
                    if not m_u:
                        continue
                    host, port = m_u.group(1), int(m_u.group(2) or 8073)
                    hw_str = (str(nd.get("sdr_hw", "")) + " " + str(nd.get("name", ""))).lower()
                    likely_clone = (port in (8888, 18073)) or any(k in hw_str for k in ("web-888", "web888", "raspsdr", "rx888", "rx-888"))
                    if genuine_kiwi and likely_clone:
                        continue
                    snr_tok = str(nd.get("snr", "0,0")).split(",")[0]
                    snr_v = int(snr_tok) if snr_tok.isdigit() else 0
                    uri = f"kiwi://{host}:{port}/{f_khz:.3f}/{dur_s:.1f}"
                    pool_out.append({
                        "net": "kiwi",
                        "hw_class": ("kiwi_122m" if likely_clone else "kiwi_66m"),
                        "host": host,
                        "port": port,
                        "lat": lat,
                        "lon": lon,
                        "has_gps": fixes >= 1,
                        "fixes_min": fixes,
                        "snr_db": snr_v,
                        "free_slots": free_sl,
                        "uri": uri,
                        "spec": f"{lat:.5f},{lon:.5f},{uri}",
                    })

    if net_m in ("all", "spyserver") and not require_gps and not genuine_kiwi:
        with contextlib.suppress(Exception):
            raw_sp = _http_get_bytes("https://airspy.com/directory/status.json", timeout=15.0)
            d_sp = json.loads(raw_sp.decode("utf-8", errors="replace"))
            srvs = d_sp["servers"] if isinstance(d_sp, dict) and "servers" in d_sp else [v for v in d_sp.values() if isinstance(v, dict)]
            for s in srvs:
                if not s.get("online"):
                    continue
                free_c = int(s.get("maxClients", 0)) - int(s.get("currentClientCount", 99))
                if free_c < 1 or not s.get("streamingHost"):
                    continue
                f_min = float(s.get("minimumFrequency", 0.0))
                f_max = float(s.get("maximumFrequency", 2.0e9))
                if not (f_min <= f_hz <= f_max):
                    continue
                if (not s.get("fullControlAllowed", False)) and abs(float(s.get("currentCenterFrequency", -1e12)) - f_hz) > 50_000.0:
                    continue
                loc = s.get("antennaLocation") or {}
                if "lat" not in loc or "long" not in loc:
                    continue
                lat, lon = float(loc["lat"]), float(loc["long"])
                if (abs(lat) < 0.01 and abs(lon) < 0.01) or not _in_region(lat, lon):
                    continue
                host, port = str(s["streamingHost"]), int(s.get("streamingPort", 5555))
                uri = f"spyserver://{host}:{port}/{int(round(f_hz))}/{dur_s:.1f}"
                pool_out.append({
                    "net": "spyserver",
                    "hw_class": "spyserver",
                    "host": host,
                    "port": port,
                    "lat": lat,
                    "lon": lon,
                    "has_gps": False,
                    "fixes_min": 0,
                    "snr_db": 20,
                    "free_slots": free_c,
                    "uri": uri,
                    "spec": f"{lat:.5f},{lon:.5f},{uri}",
                })

    pool_out.sort(key=lambda x: (1 if x["has_gps"] else 0, 0 if x["hw_class"] == "kiwi_122m" else 1, min(3, x["free_slots"]), x["snr_db"], x["fixes_min"]), reverse=True)
    eff_spacing = float(min_spacing_km) if float(min_spacing_km) > 0.0 else (35.0 if (azimuth_target is not None or int(max_stations) > 0) else 0.0)
    if eff_spacing > 0.0:
        dedup: list[dict] = []
        for c in pool_out:
            if all(geodesic_distance_km(c["lat"], c["lon"], k["lat"], k["lon"]) >= eff_spacing for k in dedup):
                dedup.append(c)
        pool_out = dedup

    cap_n = int(max_stations)
    if cap_n > 0 and len(pool_out) > cap_n:
        if azimuth_target is not None:
            t_la, t_lo = azimuth_target
            sectors: list[list[dict]] = [[] for _ in range(12)]
            for c in pool_out:
                d_t = geodesic_distance_km(t_la, t_lo, c["lat"], c["lon"])
                if d_t > 4500.0:
                    continue
                sec = int(great_circle_azimuth_deg(t_la, t_lo, c["lat"], c["lon"]) // 30.0) % 12
                sectors[sec].append(c)
            picked: list[dict] = []
            while len(picked) < cap_n and any(sectors):
                for sec in range(12):
                    if sectors[sec] and len(picked) < cap_n:
                        picked.append(sectors[sec].pop(0))
            if len(picked) < cap_n:
                seen_u = {p["uri"] for p in picked}
                picked.extend([c for c in pool_out if c["uri"] not in seen_u][: cap_n - len(picked)])
            pool_out = picked
        else:
            # Quality-weighted farthest-point geodesic stratification prevents single-country clustering
            picked = [pool_out[0]]
            rem_p = pool_out[1:]
            lats_r = np.array([c["lat"] for c in rem_p], dtype=np.float64)
            lons_r = np.array([c["lon"] for c in rem_p], dtype=np.float64)
            qual_r = np.array([1.0 + 0.5 * (1.0 if c["has_gps"] else 0.0) + 0.02 * min(35, c["snr_db"]) for c in rem_p], dtype=np.float64)
            min_d = geodesic_distance_km(picked[0]["lat"], picked[0]["lon"], lats_r, lons_r)
            taken = np.zeros(len(rem_p), dtype=bool)
            while len(picked) < cap_n and not np.all(taken):
                scores = np.where(taken, -1.0, qual_r * np.sqrt(np.maximum(1.0, min_d)))
                ib = int(np.argmax(scores))
                taken[ib] = True
                picked.append(rem_p[ib])
                min_d = np.minimum(min_d, geodesic_distance_km(rem_p[ib]["lat"], rem_p[ib]["lon"], lats_r, lons_r))
            pool_out = picked
    return pool_out


def solve_discover(args: argparse.Namespace) -> dict:
    """Run CLI global SDR receiver discovery with hardware, geographic, and GDOP filtering."""
    f_hz = float(args.freq_mhz) * 1.0e6 if getattr(args, "freq_mhz", None) is not None else float(args.freq_khz) * 1000.0
    az_tgt = _parse_lat_lon_pair(getattr(args, "target", None))
    cands = discover_global_receivers(
        f_hz,
        seconds=float(args.seconds),
        network=str(args.network),
        max_stations=int(args.max_stations),
        min_spacing_km=float(args.min_spacing_km),
        require_gps=bool(args.gps_only),
        genuine_kiwi=bool(args.genuine_kiwi),
        bbox=_parse_bbox_spec(getattr(args, "bbox", None)),
        near_target=_parse_near_spec(getattr(args, "near", None)),
        azimuth_target=az_tgt,
    )
    sectors_hit = 0
    if az_tgt is not None and cands:
        azs = [int(great_circle_azimuth_deg(az_tgt[0], az_tgt[1], c["lat"], c["lon"]) // 30.0) % 12 for c in cands]
        sectors_hit = len(set(azs))
    res = {
        "mode": "GLOBAL_SDR_DISCOVERY",
        "freq_hz": f_hz,
        "selected_stations": len(cands),
        "gps_locked_count": sum(1 for c in cands if c["has_gps"]),
        "genuine_66m_count": sum(1 for c in cands if c.get("hw_class") == "kiwi_66m"),
        "azimuth_sectors_30deg": sectors_hit,
        "stations": cands,
    }
    if getattr(args, "out", None):
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".json":
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            out_p.write_text("\n".join(c["spec"] for c in cands), encoding="utf-8")
        res["saved"] = str(out_p)
    return res


def deskew_unlocked_streams(records: list[dict]) -> list[dict]:
    """Align crystal-drifting and buffer-jittered IQ streams onto GPSDO-locked anchors using in-band carriers and HBT sferics."""
    if len(records) < 2:
        return records
    anchors = [r for r in records if r.get("has_gps")]
    unlocked = [r for r in records if not r.get("has_gps")]
    if not unlocked or not anchors:
        return records

    anc_meta = []
    for a in anchors:
        iq_a = np.asarray(a["iq"], dtype=np.complex128)
        fs_a = float(a["fs"])
        n_a = len(iq_a)
        fg_a = np.fft.fftshift(np.fft.fftfreq(n_a, 1.0 / fs_a))
        sp_a = np.abs(np.fft.fftshift(np.fft.fft(iq_a * np.hanning(n_a)))) ** 2
        med_a = float(np.median(sp_a)) + 1e-18
        ac_m = np.abs(fg_a) >= 45.0
        f_ref_a: float | None = None
        if np.any(ac_m):
            ac_idx = np.where(ac_m)[0]
            ipk = int(ac_idx[int(np.argmax(sp_a[ac_idx]))])
            if float(sp_a[ipk]) >= 15.0 * med_a and 0 < ipk < n_a - 1:
                f_ref_a = float(fg_a[ipk]) + refined_subbin_delta(sp_a, ipk, log_domain=True) * (fs_a / float(n_a))
        env_a, fs_e = decimate_power_envelope(iq_a, fs_a, 1000.0)
        anc_meta.append((a, f_ref_a, env_a, fs_e))

    for u in unlocked:
        dists = [geodesic_distance_km(u["lat"], u["lon"], am[0]["lat"], am[0]["lon"]) for am in anc_meta]
        ia = int(np.argmin(dists))
        anc_r, f_ref_a, env_a, fs_e = anc_meta[ia]
        iq_u = np.asarray(u["iq"], dtype=np.complex128).copy()
        fs_u = float(u["fs"])
        fs_target = float(anc_r["fs"])
        if fs_u >= 1.8 * fs_target:
            dec_f = max(2, int(round(fs_u / fs_target)))
            nd_u = len(iq_u) // dec_f
            iq_u = iq_u[: nd_u * dec_f].reshape(nd_u, dec_f).mean(axis=1)
            fs_u = fs_u / float(dec_f)
        if abs(fs_u - fs_target) > 1e-3 and 0.75 <= (fs_u / fs_target) <= 1.35:
            iq_u = kaiser_sinc_resample(iq_u, fs_u, fs_target)
            fs_u = fs_target
        u["fs"] = fs_u

        n_u = len(iq_u)
        df_corr = 0.0
        if f_ref_a is not None and n_u >= 256:
            fg_u = np.fft.fftshift(np.fft.fftfreq(n_u, 1.0 / fs_u))
            sp_u = np.abs(np.fft.fftshift(np.fft.fft(iq_u * np.hanning(n_u)))) ** 2
            med_u = float(np.median(sp_u)) + 1e-18
            win_m = np.abs(fg_u - f_ref_a) <= 85.0
            if np.any(win_m):
                w_idx = np.where(win_m)[0]
                jpk = int(w_idx[int(np.argmax(sp_u[w_idx]))])
                if float(sp_u[jpk]) >= 8.0 * med_u and 0 < jpk < n_u - 1:
                    f_meas_u = float(fg_u[jpk]) + refined_subbin_delta(sp_u, jpk, log_domain=True) * (fs_u / float(n_u))
                    df_corr = f_meas_u - f_ref_a
                    tv_u = np.arange(n_u, dtype=np.float64) / fs_u
                    iq_u *= np.exp(-2j * math.pi * df_corr * tv_u)

        dt_corr = 0.0
        if len(iq_u) >= max(64, int(round(64 * fs_u / fs_e))) and len(env_a) >= 64:
            env_u, _ = decimate_power_envelope(iq_u, fs_u, fs_e)
            n_c = min(len(env_a), len(env_u))
            n_fft_e = 1 << int(math.ceil(math.log2(2 * n_c)))
            max_lag = min(n_c // 2 - 2, int(round(0.85 * fs_e)))
            if max_lag >= 4:
                lag_s, snr_z = hbt_cross_correlate_delay(
                    np.fft.rfft(env_a[:n_c], n=n_fft_e),
                    np.fft.rfft(env_u[:n_c], n=n_fft_e),
                    n_c,
                    n_fft_e,
                    max_lag,
                    fs_e,
                )
                if snr_z >= 4.5:
                    # Positive lag_s indicates the feature arrives at a later sample index in u (stream u started earlier by lag_s)
                    u["t0"] = float(anc_r["t0"]) - lag_s
                    u["has_utc"] = True
                    dt_corr = float(anc_r["t0"]) - lag_s
        u["iq"] = iq_u
        u["deskew_hz"] = round(df_corr, 4)
        u["deskewed_t0"] = round(dt_corr, 6) if dt_corr != 0.0 else None
    return records


def resolve_station_specs(args: argparse.Namespace, default_freq_hz: float, default_seconds: float = 8.0) -> list[str]:
    """Combine explicit station specs, station files, and automatic global directory discovery."""
    specs: list[str] = [str(s).lstrip("\ufeff").strip() for s in (getattr(args, "stations", None) or []) if str(s).strip()]
    if getattr(args, "stations_file", None):
        sf_p = pathlib.Path(args.stations_file)
        if sf_p.suffix.lower() == ".json":
            d_sf = json.loads(sf_p.read_text(encoding="utf-8-sig"))
            for st_item in d_sf.get("stations", []):
                if "spec" in st_item:
                    specs.append(str(st_item["spec"]))
                elif "file" in st_item:
                    specs.append(f"{float(st_item['lat']):.5f},{float(st_item['lon']):.5f},{sf_p.parent / st_item['file']}")
        else:
            for ln in sf_p.read_text(encoding="utf-8-sig").splitlines():
                s_ln = ln.strip()
                if s_ln and not s_ln.startswith("#"):
                    specs.append(s_ln)
    if getattr(args, "auto_global", False):
        disc = discover_global_receivers(
            default_freq_hz,
            seconds=float(getattr(args, "seconds", default_seconds)),
            network=str(getattr(args, "network", "all")),
            max_stations=int(getattr(args, "max_stations", 0)),
            min_spacing_km=float(getattr(args, "min_spacing_km", 0.0)),
            require_gps=bool(getattr(args, "gps_only", False)),
            genuine_kiwi=bool(getattr(args, "genuine_kiwi", False)),
            bbox=_parse_bbox_spec(getattr(args, "bbox", None)),
            near_target=_parse_near_spec(getattr(args, "near", None)),
            azimuth_target=_parse_lat_lon_pair(getattr(args, "target", None)),
        )
        specs.extend(d["spec"] for d in disc)
    return specs


def load_station_cohort(specs: list[str], loader_fn, max_parallel: int = 28) -> list[dict]:
    """Load multi-station IQ records in parallel, skipping unreachable live network endpoints."""
    if not specs:
        return []

    def _safe_one(sp_raw: str) -> dict | None:
        s_clean = sp_raw.lstrip("\ufeff").strip()
        is_live = any(u in s_clean for u in ("kiwi://", "spyserver://", "http://", "https://"))
        try:
            return loader_fn(s_clean)
        except Exception:
            if is_live:
                return None
            raise

    n_workers = min(max(1, int(max_parallel)), len(specs))
    if n_workers == 1:
        return [r for r in (_safe_one(s) for s in specs) if r is not None]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        return [r for r in pool.map(_safe_one, specs) if r is not None]


def align_utc_streams(records: list[dict], min_overlap_s: float = 3.0) -> tuple[float | None, float | None]:
    """Align UTC-tagged IQ records onto their common overlap interval via sub-sample Kaiser-sinc resampling."""
    utc_r = [r for r in records if r.get("has_utc") and "iq" in r and len(r["iq"]) >= 32]
    if len(utc_r) < 2:
        return None, None
    t0s = np.array([float(r["t0"]) for r in utc_r], dtype=np.float64)
    t1s = np.array([float(r["t0"]) + (len(r["iq"]) - 9.0) / float(r["fs"]) for r in utc_r], dtype=np.float64)
    cand_a = np.unique(np.round(t0s, 3))
    cand_b = np.unique(np.round(t1s, 3))
    best_win: tuple[float, float, float] | None = None
    for a in cand_a:
        for b in cand_b:
            dur = float(b - a)
            if dur < min_overlap_s:
                continue
            n_cov = int(np.sum((t0s <= a + 1e-4) & (t1s >= b - 1e-4)))
            if n_cov >= 2:
                sc = n_cov * math.sqrt(dur)
                if best_win is None or sc > best_win[0]:
                    best_win = (sc, float(a), float(b))
    if best_win is None:
        return None, None
    _, tw0, tw1 = best_win
    fs_common = float(np.median([float(r["fs"]) for r in utc_r]))
    nc = int(math.floor((tw1 - tw0) * fs_common))
    if nc < 32:
        return None, None
    for r in utc_r:
        t_sh = tw0 - float(r["t0"])
        t_end_r = float(r["t0"]) + (len(r["iq"]) - 9.0) / float(r["fs"])
        if t_sh >= -1e-4 and t_end_r >= tw1 - 1e-4:
            if abs(t_sh) <= 1e-7 and abs(float(r["fs"]) - fs_common) <= 1e-5 and len(r["iq"]) >= nc:
                r["iq"] = r["iq"][:nc]
            else:
                r["iq"] = kaiser_sinc_resample(r["iq"], float(r["fs"]), fs_common, t0_shift_s=max(0.0, t_sh), n_out=nc)
            r["fs"] = fs_common
            r["rate_hz"] = fs_common
            r["t0"] = tw0
            r["aligned_common"] = True
    return tw0, tw0 + nc / fs_common


def run_harvest(args: argparse.Namespace) -> dict:
    """Capture synchronized multi-station KiwiSDR and SpyServer IQ cohorts with Kaiser-sinc UTC alignment and crystal deskewing."""
    f_hz = float(args.freq_mhz) * 1.0e6 if getattr(args, "freq_mhz", None) is not None else float(args.freq_khz) * 1000.0
    dur_s = float(args.seconds)
    max_par = max(2, int(args.max_parallel))
    explicit_specs = resolve_station_specs(
        argparse.Namespace(stations=getattr(args, "stations", []), stations_file=getattr(args, "stations_file", None), auto_global=False),
        default_freq_hz=f_hz,
        default_seconds=dur_s,
    )
    if explicit_specs:
        cands = []
        for sp in explicit_specs:
            pts = sp.split(",", 2)
            if len(pts) != 3:
                continue
            la_c, lo_c, u_str = float(pts[0]), float(pts[1]), pts[2].strip()
            up = urllib.parse.urlparse(u_str)
            net_c = "kiwi" if u_str.startswith("kiwi://") else ("spyserver" if u_str.startswith("spyserver://") else "file")
            port_c = int(up.port or (8073 if net_c == "kiwi" else 5555))
            cands.append({
                "net": net_c,
                "hw_class": ("kiwi_122m" if port_c in (8888, 18073) else ("kiwi_66m" if net_c == "kiwi" else net_c)),
                "host": up.hostname or pathlib.Path(u_str).name,
                "port": port_c,
                "lat": la_c,
                "lon": lo_c,
                "has_gps": net_c == "kiwi",
                "free_slots": 2,
                "uri": u_str,
                "spec": sp,
            })
    else:
        cands = discover_global_receivers(
            f_hz,
            seconds=dur_s,
            network=str(args.network),
            max_stations=int(args.max_stations),
            min_spacing_km=float(args.min_spacing_km),
            require_gps=bool(args.gps_only),
            genuine_kiwi=bool(getattr(args, "genuine_kiwi", False)),
            bbox=_parse_bbox_spec(getattr(args, "bbox", None)),
            near_target=_parse_near_spec(getattr(args, "near", None)),
            azimuth_target=_parse_lat_lon_pair(getattr(args, "target", None)),
        )
    if not cands:
        raise SystemExit(f"No reachable online public receivers found covering {f_hz / 1e3:.1f} kHz")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors_pool = [c for c in cands if c["has_gps"] and c.get("free_slots", 1) >= 2][:3]
    rest_pool = [c for c in cands if c not in anchors_pool]
    if len(cands) <= max_par or not anchors_pool:
        waves = [cands[i : i + max_par] for i in range(0, len(cands), max_par)]
    else:
        step_w = max(1, max_par - len(anchors_pool))
        waves = [anchors_pool + rest_pool[i : i + step_w] for i in range(0, len(rest_pool), step_w)]

    gen_only = bool(getattr(args, "genuine_kiwi", False))

    def _cap_cand(c: dict) -> dict | None:
        try:
            if c["net"] == "kiwi":
                iq_v, fs_v, t0_v, meta_k = capture_kiwisdr_iq(c["host"], c["port"], f_hz / 1000.0, dur_s, return_meta=True)
                if gen_only and meta_k["hw_class"] == "kiwi_122m":
                    return None
                if bool(args.gps_only) and not meta_k["has_gps"]:
                    return None
                return {
                    **c,
                    "iq": iq_v.astype(np.complex128),
                    "fs": float(fs_v),
                    "t0": float(t0_v),
                    "has_gps": bool(meta_k["has_gps"]),
                    "has_utc": bool(meta_k["has_gps"]),
                    "hw_class": meta_k["hw_class"],
                    "sr_adc_hz": meta_k["sr_adc_hz"],
                    "gps_jitter_us": meta_k["gps_jitter_us"],
                }
            iq_v, fs_v, t0_v, _ = load_iq_source(c["uri"], default_rate_hz=48_000.0)
            return {**c, "iq": iq_v.astype(np.complex128), "fs": float(fs_v), "t0": float(t0_v), "has_gps": False, "has_utc": False}
        except Exception:
            return None

    saved_specs: list[str] = []
    manifest_nodes: list[dict] = []
    seen_hosts: set[tuple[str, int]] = set()
    min_ov = max(2.5, min(6.0, 0.45 * dur_s))
    for w_idx, w_cands in enumerate(waves):
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_par, len(w_cands))) as pool:
            got_w = [r for r in pool.map(_cap_cand, w_cands) if r is not None]
        if not got_w:
            continue
        deskew_unlocked_streams(got_w)
        tw0, tw1 = align_utc_streams(got_w, min_overlap_s=min_ov)
        for r in got_w:
            if tw0 is not None and r.get("has_utc") and not r.get("aligned_common"):
                continue
            hk = (str(r["host"]), int(r["port"]))
            if hk in seen_hosts:
                continue
            seen_hosts.add(hk)
            idx_n = len(saved_specs)
            p_cf = out_dir / f"rx_{idx_n:04d}.cf32"
            np.asarray(r["iq"], dtype=np.complex64).tofile(p_cf)
            saved_specs.append(f"{r['lat']:.5f},{r['lon']:.5f},{p_cf}")
            manifest_nodes.append({
                "index": idx_n,
                "wave": w_idx,
                "net": r["net"],
                "hw_class": r.get("hw_class", r["net"]),
                "host": r["host"],
                "port": int(r["port"]),
                "lat": r["lat"],
                "lon": r["lon"],
                "fs_hz": float(r["fs"]),
                "sr_adc_hz": r.get("sr_adc_hz"),
                "gps_jitter_us": r.get("gps_jitter_us"),
                "t0_utc": round(float(r["t0"]), 7),
                "aligned_common": bool(r.get("aligned_common", False)),
                "gps_locked": bool(r["has_gps"]),
                "deskew_hz": r.get("deskew_hz", 0.0),
                "samples": int(len(r["iq"])),
                "file": p_cf.name,
            })

    st_txt = out_dir / "stations.txt"
    st_txt.write_text("\n".join(saved_specs), encoding="utf-8")
    mf_path = out_dir / "manifest.json"
    summary = {
        "mode": "GLOBAL_MAXIMUM_APERTURE_HARVEST",
        "freq_hz": f_hz,
        "discovered_online": len(cands),
        "waves_executed": len(waves),
        "stations_captured": len(saved_specs),
        "baselines_unlocked": len(saved_specs) * (len(saved_specs) - 1) // 2,
        "gps_disciplined_count": sum(1 for m in manifest_nodes if m["gps_locked"]),
        "genuine_66m_count": sum(1 for m in manifest_nodes if m.get("hw_class") == "kiwi_66m"),
        "crystal_deskewed_count": sum(1 for m in manifest_nodes if not m["gps_locked"]),
        "stations_file": str(st_txt),
        "manifest_file": str(mf_path),
    }
    mf_path.write_text(json.dumps({**summary, "stations": manifest_nodes}, indent=2), encoding="utf-8")
    return summary


def load_iq_source(src: str, default_rate_hz: float = 48_000.0) -> tuple[np.ndarray, float, float, float | None]:
    """Load complex IQ samples, sample rate, start UTC, and nominal carrier frequency from a file or URI."""
    s = src.strip()
    if s.startswith("kiwi://"):
        u = urllib.parse.urlparse(s)
        segs = [x for x in u.path.split("/") if x]
        f_khz = float(segs[0]) if segs else 14074.0
        dur_s = float(segs[1]) if len(segs) > 1 else 6.0
        iq, fs, t0 = capture_kiwisdr_iq(u.hostname or "localhost", u.port or 8073, f_khz, dur_s)
        return iq, fs, t0, f_khz / 1000.0
    if s.startswith("spyserver://"):
        u = urllib.parse.urlparse(s)
        segs = [x for x in u.path.split("/") if x]
        f_hz = int(float(segs[0])) if segs else 137_500_000
        dur_s = float(segs[1]) if len(segs) > 1 else 6.0
        iq, fs, t0 = capture_spyserver_iq(u.hostname or "localhost", u.port or 5555, f_hz, dur_s)
        return iq, fs, t0, f_hz / 1.0e6
    if s.startswith("http://") or s.startswith("https://"):
        raw_b = _http_get_bytes(s)
        ext = ".wav" if raw_b[:4] == b"RIFF" else ".cf32"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(raw_b)
            tmp_p = pathlib.Path(tf.name)
        try:
            fs = default_rate_hz
            if ext == ".wav":
                with wave.open(str(tmp_p), "rb") as wf:
                    fs = float(wf.getframerate())
            iq = load_iq_samples(tmp_p)
            return iq - np.mean(iq), fs, time.time(), None
        finally:
            tmp_p.unlink(missing_ok=True)
    p = pathlib.Path(s)
    fs = default_rate_hz
    if p.suffix.lower() == ".wav":
        with wave.open(str(p), "rb") as wf:
            fs = float(wf.getframerate())
    iq = load_iq_samples(p)
    t0_f = p.stat().st_mtime - len(iq) / fs
    return iq - np.mean(iq), fs, t0_f, None


def _load_uncontrolled_station(spec: str, default_rate_hz: float = 48_000.0) -> dict:
    """Parse a 'lat,lon,path_or_uri' station specification into coordinates and IQ, envelope, or Doppler series."""
    parts = spec.lstrip("\ufeff").split(",", 2)
    if len(parts) != 3:
        raise SystemExit(f"Station spec must be 'lat,lon,path_or_uri': {spec}")
    s_lat, s_lon, src = float(parts[0]), float(parts[1]), parts[2].strip()
    if not src.startswith(("kiwi://", "spyserver://", "http://", "https://")):
        p = pathlib.Path(src)
        if p.suffix.lower() == ".json":
            d = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(d.get("envelope"), list):
                return {"lat": s_lat, "lon": s_lon, "env": np.array(d["envelope"], dtype=np.float64), "rate_hz": float(d.get("rate_hz", default_rate_hz)), "t0": float(d.get("t0_utc", 1_704_320_000.0))}
            if isinstance(d.get("track"), list):
                return {
                    "lat": s_lat,
                    "lon": s_lon,
                    "t_track": np.array([float(x["t"]) for x in d["track"]], dtype=np.float64),
                    "f_track": np.array([float(x["f_hz"]) for x in d["track"]], dtype=np.float64),
                    "f_nom": float(d.get("f_nom_hz", round(float(np.median([float(x["f_hz"]) for x in d["track"]])), -2))),
                }
            ts_t, fs_t, fn_t, _ = _extract_dominant_track_from_file(str(p), ignore_pilots=True)
            return {"lat": s_lat, "lon": s_lon, "t_track": ts_t, "f_track": fs_t, "f_nom": fn_t}
    if src.startswith("kiwi://"):
        u = urllib.parse.urlparse(src)
        segs = [x for x in u.path.split("/") if x]
        f_khz = float(segs[0]) if segs else 14074.0
        dur_s = float(segs[1]) if len(segs) > 1 else 6.0
        iq, fs, t0_f, meta_k = capture_kiwisdr_iq(u.hostname or "localhost", u.port or 8073, f_khz, dur_s, return_meta=True)
        return {
            "lat": s_lat,
            "lon": s_lon,
            "host": f"{u.hostname}:{u.port or 8073}",
            "iq": iq,
            "fs": fs,
            "rate_hz": fs,
            "t0": t0_f,
            "f_mhz": f_khz / 1000.0,
            "has_gps": bool(meta_k["has_gps"]),
            "has_utc": bool(meta_k["has_gps"]),
            "hw_class": meta_k["hw_class"],
        }
    iq, fs, t0_f, f_mhz = load_iq_source(src, default_rate_hz=default_rate_hz)
    return {"lat": s_lat, "lon": s_lon, "host": pathlib.Path(src).name, "iq": iq, "fs": fs, "rate_hz": fs, "t0": t0_f, "f_mhz": f_mhz, "has_gps": False, "has_utc": False, "hw_class": "generic"}


def load_cohort_records(
    args: argparse.Namespace,
    default_freq_hz: float = 14_074_000.0,
    default_rate_hz: float = 48_000.0,
) -> tuple[list[dict], float]:
    """Load a harvested cohort directory or manifest while preserving GPSDO timestamps and ADC hardware classes."""
    gen_only = bool(getattr(args, "genuine_kiwi", False))
    cohort_arg = getattr(args, "cohort", None)
    mf_path: pathlib.Path | None = None
    if cohort_arg:
        cp = pathlib.Path(cohort_arg)
        mf_path = (cp / "manifest.json") if cp.is_dir() else cp
        if not mf_path.is_file() and cp.is_dir() and (cp / "meta.json").is_file():
            mf_path = cp / "meta.json"
    elif getattr(args, "stations_file", None):
        sf_cand = pathlib.Path(args.stations_file)
        if sf_cand.is_file() and (sf_cand.parent / "manifest.json").is_file():
            mf_path = sf_cand.parent / "manifest.json"

    if mf_path is not None and mf_path.is_file():
        mf = json.loads(mf_path.read_text(encoding="utf-8-sig"))
        f_hz = float(mf.get("freq_hz") or (float(mf["freq_khz"]) * 1000.0 if "freq_khz" in mf else default_freq_hz))
        if getattr(args, "freq_mhz", None) is not None:
            f_hz = float(args.freq_mhz) * 1.0e6
        bbox_f = _parse_bbox_spec(getattr(args, "bbox", None))
        near_f = _parse_near_spec(getattr(args, "near", None))
        base_d = mf_path.parent
        recs: list[dict] = []
        for m in mf.get("stations", []):
            la_m, lo_m = float(m["lat"]), float(m["lon"])
            if bbox_f is not None:
                if not (bbox_f[0] <= la_m <= bbox_f[1] and ((bbox_f[2] <= lo_m <= bbox_f[3]) if bbox_f[2] <= bbox_f[3] else (lo_m >= bbox_f[2] or lo_m <= bbox_f[3]))):
                    continue
            if near_f is not None and geodesic_distance_km(la_m, lo_m, near_f[0], near_f[1]) > near_f[2]:
                continue
            hw_c = str(m.get("hw_class") or ("kiwi_122m" if int(m.get("port", 8073)) in (8888, 18073) else "kiwi_66m"))
            if gen_only and hw_c == "kiwi_122m":
                continue
            f_name = m.get("file") or f"rx_{int(m['index']):04d}.cf32"
            p_iq = base_d / f_name
            if not p_iq.is_file():
                p_iq = base_d / f"rx_{int(m['index']):03d}.cf32"
            iq = load_iq_samples(p_iq)
            iq = iq - np.mean(iq)
            fs_v = float(m.get("fs_hz") or m.get("fs") or default_rate_hz)
            t0_v = float(m.get("t0_utc") or m.get("t0") or 0.0)
            gps_ok = bool(m.get("gps_locked", m.get("has_gps", True)))
            recs.append({
                "index": int(m.get("index", len(recs))),
                "host": str(m.get("host", p_iq.stem)),
                "lat": float(m["lat"]),
                "lon": float(m["lon"]),
                "iq": iq,
                "fs": fs_v,
                "rate_hz": fs_v,
                "t0": t0_v,
                "f_mhz": f_hz / 1.0e6,
                "has_gps": gps_ok,
                "has_utc": gps_ok or (m.get("deskew_hz", 0.0) != 0.0),
                "hw_class": hw_c,
            })
        if len(recs) >= 2:
            t0_vals = {round(float(r["t0"]), 5) for r in recs}
            if len(t0_vals) > 1:
                align_utc_streams(recs, min_overlap_s=2.5)
        win_arg = tuple(float(x) for x in args.window_s) if getattr(args, "window_s", None) else None
        return _apply_cohort_window(recs, win_arg), f_hz

    f_hz = float(args.freq_mhz) * 1.0e6 if getattr(args, "freq_mhz", None) is not None else (float(args.freq_khz) * 1000.0 if getattr(args, "freq_khz", None) is not None else default_freq_hz)
    spec_list = resolve_station_specs(args, default_freq_hz=f_hz, default_seconds=float(getattr(args, "seconds", 8.0)))
    stations = load_station_cohort(spec_list, lambda s: _load_uncontrolled_station(s, default_rate_hz=default_rate_hz), max_parallel=int(getattr(args, "max_parallel", 28)))
    if gen_only:
        stations = [s for s in stations if s.get("hw_class") != "kiwi_122m"]
    if stations and all("iq" in st for st in stations):
        deskew_unlocked_streams(stations)
        align_utc_streams(stations, min_overlap_s=2.5)
        for st in stations:
            st["rate_hz"] = float(st["fs"])
            if st.get("f_mhz") and f_hz == default_freq_hz and getattr(args, "freq_mhz", None) is None:
                f_hz = float(st["f_mhz"]) * 1.0e6
    win_arg = tuple(float(x) for x in args.window_s) if getattr(args, "window_s", None) else None
    return _apply_cohort_window(stations, win_arg), f_hz


def _apply_cohort_window(recs: list[dict], window_s: tuple[float, float] | None) -> list[dict]:
    """Slice cohort IQ records to the relative time window [start_s, end_s]."""
    if window_s is None or not recs:
        return recs
    w0, w1 = max(0.0, float(window_s[0])), float(window_s[1])
    if w1 <= w0 + 0.15:
        return recs
    out_r: list[dict] = []
    for r in recs:
        if "iq" not in r:
            out_r.append(r)
            continue
        fs_r = float(r["fs"])
        i0 = max(0, int(round(w0 * fs_r)))
        i1 = min(len(r["iq"]), int(round(w1 * fs_r)))
        if i1 - i0 >= 64:
            out_r.append({**r, "iq": r["iq"][i0:i1], "t0": float(r.get("t0", 0.0)) + i0 / fs_r})
    return out_r


def wgs84_surface_grid_ecef(lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Compute a flattened (len(lats) * len(lons), 3) grid of WGS84 surface ECEF coordinates in meters."""
    la2, lo2 = np.radians(lats_deg)[:, None], np.radians(lons_deg)[None, :]
    nc_g = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(la2) ** 2)
    return np.stack([
        (nc_g * np.cos(la2) * np.cos(lo2)).ravel(),
        (nc_g * np.cos(la2) * np.sin(lo2)).ravel(),
        np.broadcast_to(nc_g * (1.0 - WGS84_E2) * np.sin(la2), (len(lats_deg), len(lons_deg))).ravel(),
    ], axis=1)


def hbt_cross_correlate_delay(
    f_ref_rfft: np.ndarray,
    f_target_rfft: np.ndarray,
    n_len: int,
    n_fft: int,
    max_lag_samp: int,
    fs_hz: float,
) -> tuple[float, float]:
    """Estimate sub-sample Hanbury Brown-Twiss power-envelope delay and MAD-normalized z-score."""
    cc = np.fft.irfft(np.conj(f_ref_rfft) * f_target_rfft, n=n_fft) / float(n_len)
    win = np.concatenate([cc[n_fft - max_lag_samp :], cc[: max_lag_samp + 1]])
    lags = np.arange(-max_lag_samp, max_lag_samp + 1, dtype=np.float64)
    pk = int(np.argmax(win))
    med_w = float(np.median(win))
    mad_w = float(np.median(np.abs(win - med_w))) * 1.4826 + 1e-9
    snr_z = (float(win[pk]) - med_w) / mad_w
    return float(lags[pk] + refined_subbin_delta(win, pk)) / fs_hz, snr_z


def triangulate_spherical_wavefront(
    obs_lat_lon_t: list[tuple[float, float, float]],
    *,
    h_km: float = 0.0,
    v_kms_fixed: float | None = None,
    v_bounds_kms: tuple[float, float] = (0.22, 1.15),
    v_seed_kms: float = 0.55,
    dt_seed_s: float = -10.0,
    dt_bounds_s: tuple[float, float] = (-14400.0, 0.1),
    soft_scale: float = 1.0,
    lat_bound_deg: float = 85.0,
    corridor_arcs: list[tuple[np.ndarray, np.ndarray, bool]] | None = None,
) -> tuple[float, float, float, float, float]:
    """Triangulate emitter coordinates and propagation speed from spherical wavefront arrival times."""
    t_min = min(x[2] for x in obs_lat_lon_t)
    dt_obs = np.array([x[2] - t_min for x in obs_lat_lon_t], dtype=np.float64)
    rx_lats = np.array([x[0] for x in obs_lat_lon_t], dtype=np.float64)
    rx_lons = np.array([x[1] for x in obs_lat_lon_t], dtype=np.float64)

    if v_kms_fixed is not None:
        v_f = float(v_kms_fixed)
        g_la = np.linspace(-70.0, 70.0, 71)
        g_lo = np.linspace(-180.0, 178.0, 180)
        best_sp = (1e18, 0.0, 0.0)
        dt_rel0 = np.array([x[2] - obs_lat_lon_t[0][2] for x in obs_lat_lon_t], dtype=np.float64)
        lrs = np.radians(g_lo)
        for la_c in g_la:
            pr = math.radians(la_c)
            d_mat = geodesic_distance_km(rx_lats[:, None], rx_lons[:, None], la_c, g_lo[None, :])
            ss_row = np.sum((((d_mat - d_mat[0:1, :]) / v_f - dt_rel0[:, None]) / 0.0004) ** 2, axis=0)
            if corridor_arcs:
                u_cand = np.stack([math.cos(pr) * np.cos(lrs), math.cos(pr) * np.sin(lrs), np.full_like(lrs, math.sin(pr))], axis=0)
                for u_tx, u_rx, hit_ef in corridor_arcs:
                    if hit_ef:
                        ss_row += np.maximum(0.0, (spherical_segment_distance_km(u_cand, u_tx, u_rx) - 350.0) / 350.0) ** 2
            jb = int(np.argmin(ss_row))
            if float(ss_row[jb]) < best_sp[0]:
                best_sp = (float(ss_row[jb]), float(la_c), float(g_lo[jb]))

        def _fixed_res(p: np.ndarray) -> np.ndarray:
            la_p, lo_p, dt_ms = float(p[0]), float(p[1]), float(p[2])
            d_vec = np.hypot(geodesic_distance_km(la_p, lo_p, rx_lats, rx_lons), h_km)
            res = [((dt_ms * 1.0e-3 + float(d_k) / v_f) - float(dt_k)) / 0.0002 for d_k, dt_k in zip(d_vec, dt_obs)]
            if corridor_arcs:
                pr, lr = math.radians(la_p), math.radians(lo_p)
                u_p = np.array([math.cos(pr) * math.cos(lr), math.cos(pr) * math.sin(lr), math.sin(pr)])
                for u_tx, u_rx, hit_ef in corridor_arcs:
                    if hit_ef:
                        res.append(max(0.0, float(spherical_segment_distance_km(u_p, u_tx, u_rx)) - 350.0) / 400.0)
            return np.array(res, dtype=np.float64)

        sol_f = solve_nls(_fixed_res, np.array([best_sp[1], best_sp[2], -10.0]), [-lat_bound_deg, -360.0, -150.0], [lat_bound_deg, 360.0, 10.0])
        d_fit = np.hypot(geodesic_distance_km(float(sol_f.x[0]), float(sol_f.x[1]), rx_lats, rx_lons), h_km)
        rms_s = float(np.sqrt(np.mean((float(sol_f.x[2]) * 1.0e-3 + d_fit / v_f - dt_obs) ** 2)))
        lon_w = ((float(sol_f.x[1]) + 180.0) % 360.0) - 180.0
        return float(sol_f.x[0]), lon_w, t_min + float(sol_f.x[2]) * 1.0e-3, v_f, rms_s

    la_init, lo_init = float(np.mean(rx_lats)), float(np.mean(rx_lons))

    def _free_res(p: np.ndarray) -> np.ndarray:
        d_vec = np.hypot(geodesic_distance_km(float(p[0]), float(p[1]), rx_lats, rx_lons), h_km)
        return (float(p[2]) + d_vec / float(p[3])) - dt_obs

    lo_b = [-lat_bound_deg, -360.0, dt_bounds_s[0], v_bounds_kms[0]]
    hi_b = [lat_bound_deg, 360.0, dt_bounds_s[1], v_bounds_kms[1]]
    best_w = None
    for dlat_s in (-4.0, 0.0, 4.0):
        for dlon_s in (-4.0, 0.0, 4.0):
            x_s = np.array([np.clip(la_init + dlat_s, -lat_bound_deg + 2.0, lat_bound_deg - 2.0), lo_init + dlon_s, dt_seed_s, v_seed_kms])
            s_h = solve_nls(_free_res, x_s, lo_b, hi_b, soft_scale=soft_scale, max_nfev=90)
            s_l2 = solve_nls(_free_res, s_h.x, lo_b, hi_b, max_nfev=90)
            rms_w = float(np.sqrt(np.mean(s_l2.fun ** 2)))
            if best_w is None or rms_w < best_w[0]:
                best_w = (rms_w, s_l2.x)
    rms_win, xw = best_w
    lon_w = ((float(xw[1]) + 180.0) % 360.0) - 180.0
    return float(xw[0]), lon_w, t_min + float(xw[2]), float(xw[3]), rms_win


def solve_zero_anchor_slam(args: argparse.Namespace) -> dict:
    """Jointly solve receiver coordinates, emitter positions, clock skews, and drift rates across anonymous nodes."""
    node_paths = list(args.nodes)
    if len(node_paths) < 4:
        raise SystemExit("array --nodes requires at least 4 anonymous station JSON files for joint receiver-emitter bundle adjustment")

    nodes_raw = [json.loads(pathlib.Path(p).read_text(encoding="utf-8-sig")) for p in node_paths]
    anchor_idx = int(args.anchor_node) if getattr(args, "anchor_node", None) is not None else -1
    anchor_ll = (float(args.anchor_lat), float(args.anchor_lon)) if (anchor_idx >= 0 and getattr(args, "anchor_lat", None) is not None and getattr(args, "anchor_lon", None) is not None) else None
    nat_only = bool(getattr(args, "natural_only", False))
    cs_list = []
    for p_str, nd_obj in zip(node_paths, nodes_raw):
        has_leo = bool(nd_obj.get("leo_arc") or nd_obj.get("bursts") or nd_obj.get("pass_files"))
        cs_list.append(solve_coldstart_nav(p_str, list(nd_obj.get("pass_files", [])), no_satellites=(not has_leo), no_pilot=True, natural_only=nat_only))

    if anchor_ll is not None:
        pref_hemi = "N" if anchor_ll[0] >= 0.0 else "S"
    else:
        n_vote = sum(float(c["probability"]) for cs in cs_list for c in cs.get("conjugate_solutions", []) if c["hemisphere"] == "N")
        s_vote = sum(float(c["probability"]) for cs in cs_list for c in cs.get("conjugate_solutions", []) if c["hemisphere"] == "S")
        pref_hemi = "N" if n_vote >= s_vote else "S"

    sky_seeds: list[tuple[float, float]] = []
    sky_sigs: list[tuple[float, float]] = []
    for cs_sol in cs_list:
        chosen = None
        for cj in cs_sol.get("conjugate_solutions", []):
            if cj["hemisphere"] == pref_hemi and float(cj["probability"]) >= 0.22:
                chosen = cj
                break
        if chosen is not None:
            sky_seeds.append((float(chosen["map_lat_deg"]), float(chosen["map_lon_deg"])))
            u_sig = chosen.get("uncertainty_1sigma_deg") or [3.5, 4.5]
        else:
            sky_seeds.append((float(cs_sol["map_lat_deg"]), float(cs_sol["map_lon_deg"])))
            u_sig = cs_sol.get("uncertainty_1sigma_deg") or [3.5, 4.5]
        sky_sigs.append((float(np.clip(u_sig[0], 0.35, 6.0)), float(np.clip(u_sig[1], 0.50, 8.0))))

    n_nodes = len(nodes_raw)
    ev_lists = [nd["events"] for nd in nodes_raw]
    n_events_raw = min(len(ev) for ev in ev_lists)
    if n_events_raw < 4:
        raise SystemExit("array --nodes requires at least 4 shared transient events across the anonymous nodes")

    def _event_envelope(ev_item: dict, target_fs: float | None = None) -> tuple[np.ndarray, float, float, bool]:
        if "iq_re" in ev_item and "iq_im" in ev_item:
            fs_e = float(ev_item.get("rate_hz", 2_000.0))
            z_e = np.asarray(ev_item["iq_re"], dtype=np.float64) + 1j * np.asarray(ev_item["iq_im"], dtype=np.float64)
            z_e = z_e - np.mean(z_e)
            z_e = z_e / (float(np.std(z_e)) + 1e-12)
            return z_e, fs_e, float(ev_item.get("t0_raw", 0.0)), True
        if "envelope" in ev_item:
            fs_e = float(ev_item.get("rate_hz", 20_000.0))
            env_e = np.asarray(ev_item["envelope"], dtype=np.float64)
            env_e = (env_e - float(np.mean(env_e))) / (float(np.std(env_e)) + 1e-12)
            return env_e, fs_e, float(ev_item.get("t0_raw", 0.0)), False
        src_e = str(ev_item.get("iq_file") or ev_item.get("uri") or "")
        iq_e, fs_raw, t0_f, _ = load_iq_source(src_e, default_rate_hz=float(ev_item.get("rate_hz", 48_000.0)))
        bp_e = ev_item.get("bandpass_hz")
        if isinstance(bp_e, (list, tuple)) and len(bp_e) == 2:
            z_sub, fs_sub, _ = extract_subband_iq(iq_e, fs_raw, (float(bp_e[0]), float(bp_e[1])), min_fs_sub=float(target_fs or 1500.0))
            z_sub = z_sub.astype(np.complex128)
            z_sub = (z_sub - np.mean(z_sub)) / (float(np.std(z_sub)) + 1e-12)
            return z_sub, float(fs_sub), float(ev_item.get("t0_raw", t0_f)), True
        env_e, fs_e = decimate_power_envelope(iq_e, fs_raw, target_fs or min(fs_raw, 24_000.0))
        return env_e, fs_e, float(ev_item.get("t0_raw", t0_f)), False

    ev_loaded = [[_event_envelope(ev_lists[k][m]) if k == 0 else None for k in range(n_nodes)] for m in range(n_events_raw)]
    for m in range(n_events_raw):
        fs_m0 = ev_loaded[m][0][1]  # type: ignore[index]
        for k in range(1, n_nodes):
            ev_loaded[m][k] = _event_envelope(ev_lists[k][m], target_fs=fs_m0)

    is_complex_slam = all(bool(ev_loaded[m][0][3]) for m in range(n_events_raw))  # type: ignore[index]
    span_raw_s = float(max(ev_loaded[m][0][2] for m in range(n_events_raw)) - min(ev_loaded[m][0][2] for m in range(n_events_raw)))  # type: ignore[index]
    gate_pad_s = 0.014 + 65.0e-6 * span_raw_s

    def _scot_wide_xcorr(z_i: np.ndarray, z_j: np.ndarray, fs_sub: float, max_lag_s: float) -> tuple[np.ndarray, np.ndarray]:
        n_c = min(len(z_i), len(z_j))
        zi_c, zj_c = z_i[:n_c], z_j[:n_c]
        blk = max(256, min(n_c, int(round(3.2 * fs_sub))))
        step = max(128, blk // 2)
        starts = list(range(0, n_c - blk + 1, step)) or [0]
        nfft_c = 1 << int(math.ceil(math.log2(2 * blk)))
        win_c = np.hanning(blk)[None, :]
        bx = np.stack([zi_c[s0 : s0 + blk] for s0 in starts], axis=0) * win_c
        by = np.stack([zj_c[s0 : s0 + blk] for s0 in starts], axis=0) * win_c
        prod = np.conj(np.fft.fft(bx, n=nfft_c, axis=1)) * np.fft.fft(by, n=nfft_c, axis=1)
        ap = np.abs(prod)
        reg = 0.18 * float(np.percentile(ap, 75)) + 1e-12
        cc_c = np.fft.fftshift(np.mean(np.abs(np.fft.ifft(prod / (np.sqrt(ap) + reg), axis=1)), axis=0))
        lags_c = (np.arange(nfft_c, dtype=np.float64) - (nfft_c // 2)) / fs_sub
        msk_c = np.abs(lags_c) <= max_lag_s
        return lags_c[msk_c], cc_c[msk_c]

    # Stack cross-correlations across all M events per pair (i, j) so aperiodic sferics or multi-wavefield VLF/HF lock coarse buffer skew
    fs_ref0 = float(ev_loaded[0][0][1])  # type: ignore[index]
    n_len0 = min(len(ev_loaded[m][0][0]) for m in range(n_events_raw))  # type: ignore[index]
    coarse_lag_s: dict[tuple[int, int], float] = {}
    sm_k = max(3, 2 * int(round(0.004 * fs_ref0)) + 1)
    sm_w = np.ones(sm_k, dtype=np.float64) / float(sm_k)
    if is_complex_slam:
        max_lag_c = min(0.55, 0.35 * (n_len0 / max(fs_ref0, 1.0)))
        scot_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        for i_n in range(n_nodes):
            for j_n in range(i_n + 1, n_nodes):
                acc_c = None
                lg_ref = None
                for m in range(n_events_raw):
                    zi_m = ev_loaded[m][i_n][0]  # type: ignore[index]
                    zj_m = ev_loaded[m][j_n][0]  # type: ignore[index]
                    fs_m = float(ev_loaded[m][0][1])  # type: ignore[index]
                    lg_m, cc_m = _scot_wide_xcorr(zi_m, zj_m, fs_m, max_lag_c)
                    scot_cache[(m, i_n, j_n)] = (lg_m, cc_m)
                    med_cm = float(np.median(cc_m))
                    mad_cm = 1.4826 * float(np.median(np.abs(cc_m - med_cm))) + 1e-12
                    cc_z = np.maximum(0.0, (cc_m - med_cm) / mad_cm)
                    if acc_c is None:
                        acc_c, lg_ref = cc_z.copy(), lg_m
                    elif len(cc_z) == len(acc_c):
                        acc_c += cc_z
                sm_cc = np.convolve(acc_c, sm_w, mode="same")  # type: ignore[arg-type]
                coarse_lag_s[(i_n, j_n)] = float(lg_ref[int(np.argmax(sm_cc))])  # type: ignore[index]
    else:
        n_fft0 = 1 << int(math.ceil(math.log2(2 * n_len0)))
        half_w0 = n_len0 // 2 - 2
        rffts_all = []
        for m in range(n_events_raw):
            row_rf = []
            for k in range(n_nodes):
                ek_v = ev_loaded[m][k][0]  # type: ignore[index]
                ek_pad = ek_v[:n_len0] if len(ek_v) >= n_len0 else np.pad(ek_v, (0, n_len0 - len(ek_v)))
                row_rf.append(np.fft.rfft(ek_pad, n=n_fft0))
            rffts_all.append(row_rf)
        lags_0 = np.arange(-half_w0, half_w0 + 1, dtype=np.float64) / fs_ref0
        for i_n in range(n_nodes):
            for j_n in range(i_n + 1, n_nodes):
                acc_cc = np.zeros(2 * half_w0 + 1, dtype=np.float64)
                for m in range(n_events_raw):
                    cc_full = np.fft.irfft(np.conj(rffts_all[m][i_n]) * rffts_all[m][j_n], n=n_fft0) / float(n_len0)
                    win_c = np.concatenate([cc_full[n_fft0 - half_w0 :], cc_full[: half_w0 + 1]])
                    acc_cc += np.maximum(0.0, win_c)
                sm_cc = np.convolve(acc_cc, sm_w, mode="same")
                coarse_lag_s[(i_n, j_n)] = float(lags_0[int(np.argmax(sm_cc))])

    valid_dt_cols: list[np.ndarray] = []
    valid_obs_cols: list[np.ndarray] = []
    valid_t_evs: list[float] = []
    min_snr_slam = 1e9
    for m in range(n_events_raw):
        e0, fs_m, t0_0, is_cmplx_m = ev_loaded[m][0]  # type: ignore[misc]
        t0s_m = [t0_0] + [float(ev_loaded[m][k][2]) for k in range(1, n_nodes)]  # type: ignore[index]
        pairs_m: list[dict] = []
        if is_cmplx_m and is_complex_slam:
            for i_n in range(n_nodes):
                for j_n in range(i_n + 1, n_nodes):
                    lg_m, win_m = scot_cache[(m, i_n, j_n)]
                    c_lag = coarse_lag_s[(i_n, j_n)]
                    g_idx = np.where(np.abs(lg_m - c_lag) <= gate_pad_s)[0]
                    if len(g_idx) < 5:
                        continue
                    pk_l = int(np.argmax(win_m[g_idx]))
                    if pk_l == 0 or pk_l == len(g_idx) - 1:
                        continue
                    pk = int(g_idx[pk_l])
                    med_w = float(np.median(win_m))
                    mad_w = float(np.median(np.abs(win_m - med_w))) * 1.4826 + 1e-12
                    snr_z = (float(win_m[pk]) - med_w) / mad_w
                    if snr_z >= 5.0:
                        lag_s = float(lg_m[pk]) + refined_subbin_delta(win_m, pk) / fs_m
                        pairs_m.append({"i": i_n, "j": j_n, "dt_s": (t0s_m[j_n] - t0s_m[i_n]) + lag_s, "z_sigma": snr_z})
        else:
            n_len = len(e0)
            n_fft = 1 << int(math.ceil(math.log2(2 * n_len)))
            half_w = n_len // 2 - 2
            lags_m = np.arange(-half_w, half_w + 1, dtype=np.float64)
            rffts_m = [np.fft.rfft(e0, n=n_fft)]
            for k in range(1, n_nodes):
                ek = ev_loaded[m][k][0]  # type: ignore[index]
                ek = ek[:n_len] if len(ek) >= n_len else np.pad(ek, (0, n_len - len(ek)))
                rffts_m.append(np.fft.rfft(ek, n=n_fft))
            for i_n in range(n_nodes):
                for j_n in range(i_n + 1, n_nodes):
                    cc_m = np.fft.irfft(np.conj(rffts_m[i_n]) * rffts_m[j_n], n=n_fft) / float(n_len)
                    win_m = np.concatenate([cc_m[n_fft - half_w :], cc_m[: half_w + 1]])
                    c_lag = coarse_lag_s[(i_n, j_n)]
                    g_idx = np.where(np.abs(lags_m / fs_m - c_lag) <= gate_pad_s)[0]
                    if len(g_idx) < 5:
                        continue
                    pk_l = int(np.argmax(win_m[g_idx]))
                    if pk_l == 0 or pk_l == len(g_idx) - 1:
                        continue
                    pk = int(g_idx[pk_l])
                    med_w = float(np.median(win_m))
                    mad_w = float(np.median(np.abs(win_m - med_w))) * 1.4826 + 1e-9
                    snr_z = (float(win_m[pk]) - med_w) / mad_w
                    if snr_z >= 4.0 and float(win_m[pk]) >= 0.16:
                        lag_s = float(lags_m[pk] + refined_subbin_delta(win_m, pk)) / fs_m
                        pairs_m.append({"i": i_n, "j": j_n, "dt_s": (t0s_m[j_n] - t0s_m[i_n]) + lag_s, "z_sigma": snr_z})
        vet_m, clos_ms, t_pot_m, _ = closure_vet_baselines(n_nodes, pairs_m, tol_s=0.00090)
        adj_m: dict[int, set[int]] = {}
        for p_v in vet_m:
            u_i, v_j = int(p_v["i"]), int(p_v["j"])
            adj_m.setdefault(u_i, set()).add(v_j)
            adj_m.setdefault(v_j, set()).add(u_i)
        visited_m: set[int] = set()
        comp_best: set[int] = set()
        for start_u in sorted(adj_m):
            if start_u in visited_m:
                continue
            comp_cur: set[int] = {start_u}
            q_bfs = [start_u]
            while q_bfs:
                cur_u = q_bfs.pop()
                for nxt_v in adj_m.get(cur_u, ()):
                    if nxt_v not in comp_cur:
                        comp_cur.add(nxt_v)
                        q_bfs.append(nxt_v)
            visited_m |= comp_cur
            if len(comp_cur) > len(comp_best) or (len(comp_cur) == len(comp_best) and 0 in comp_cur and 0 not in comp_best):
                comp_best = comp_cur
        if len(comp_best) >= max(4, n_nodes - 2) and clos_ms <= 0.95:
            ref_u = 0 if 0 in comp_best else min(comp_best)
            col_dt = np.array([float(t_pot_m[k] - t_pot_m[ref_u]) if k in comp_best else 0.0 for k in range(n_nodes)], dtype=np.float64)
            col_obs = np.array([k in comp_best for k in range(n_nodes)], dtype=bool)
            valid_dt_cols.append(col_dt)
            valid_obs_cols.append(col_obs)
            valid_t_evs.append(t0_0)
            min_snr_slam = min(min_snr_slam, min(float(p["z_sigma"]) for p in vet_m if int(p["i"]) in comp_best and int(p["j"]) in comp_best))

    if len(valid_dt_cols) < 4:
        raise SystemExit(f"array --nodes requires at least 4 cycle-closure-consistent transient events (got {len(valid_dt_cols)} of {n_events_raw})")
    dt_meas = np.column_stack(valid_dt_cols)
    obs_mask = np.column_stack(valid_obs_cols)
    t_events = np.array(valid_t_evs, dtype=np.float64)
    n_events = len(t_events)

    span_ev_s = float(np.max(t_events) - np.min(t_events))
    solve_clk_drift = bool(n_events >= 6 and span_ev_s >= 120.0)
    t_ev_centered = t_events - float(np.mean(t_events))
    t_ev_norm = t_ev_centered / max(1.0, float(np.sqrt(np.sum(t_ev_centered ** 2))))

    all_obs_node0 = bool(np.all(obs_mask[0]))

    def _project_clock_nuisance(raw_mat: np.ndarray, robust: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clk_0 = np.zeros(n_nodes, dtype=np.float64)
        drift_s_per_s = np.zeros(n_nodes, dtype=np.float64)
        resid = np.zeros_like(raw_mat)
        if all_obs_node0:
            raw_diff = raw_mat - raw_mat[0:1, :]
            for k_r in range(1, n_nodes):
                mk = obs_mask[k_r]
                if not np.any(mk):
                    continue
                vals_k = raw_diff[k_r, mk]
                c_k = float(np.median(vals_k)) if robust else float(np.mean(vals_k))
                clk_0[k_r] = c_k
                res_k = vals_k - c_k
                if solve_clk_drift and int(np.sum(mk)) >= 3:
                    tc_k = t_ev_centered[mk] - float(np.mean(t_ev_centered[mk]))
                    denom_k = float(np.sum(tc_k ** 2))
                    if denom_k > 1e-9:
                        slp_k = float(np.dot(res_k, tc_k)) / denom_k
                        drift_s_per_s[k_r] = slp_k
                        clk_0[k_r] = c_k - slp_k * float(np.mean(t_ev_centered[mk]))
                        res_k = raw_diff[k_r, mk] - clk_0[k_r] - slp_k * t_ev_centered[mk]
                resid[k_r, mk] = res_k
            return resid, clk_0, drift_s_per_s
        # General missing-reference alternating projection: eliminate per-event emission offsets t_em[m] and per-node clocks clk_0[k]
        t_em = np.zeros(n_events, dtype=np.float64)
        for _ in range(12):
            for m_e in range(n_events):
                mm = obs_mask[:, m_e]
                if np.any(mm):
                    v_m = raw_mat[mm, m_e] - clk_0[mm] - drift_s_per_s[mm] * t_ev_centered[m_e]
                    t_em[m_e] = float(np.median(v_m)) if robust else float(np.mean(v_m))
            for k_r in range(n_nodes):
                mk = obs_mask[k_r]
                if not np.any(mk):
                    continue
                v_k = raw_mat[k_r, mk] - t_em[mk]
                c_k = float(np.median(v_k)) if robust else float(np.mean(v_k))
                clk_0[k_r] = c_k
                if solve_clk_drift and int(np.sum(mk)) >= 3:
                    tc_k = t_ev_centered[mk] - float(np.mean(t_ev_centered[mk]))
                    denom_k = float(np.sum(tc_k ** 2))
                    if denom_k > 1e-9:
                        slp_k = float(np.dot(v_k - c_k, tc_k)) / denom_k
                        drift_s_per_s[k_r] = slp_k
                        clk_0[k_r] = c_k - slp_k * float(np.mean(t_ev_centered[mk]))
            shift_c = float(clk_0[0])
            clk_0 -= shift_c
            t_em += shift_c
        for k_r in range(n_nodes):
            mk = obs_mask[k_r]
            if np.any(mk):
                resid[k_r, mk] = raw_mat[k_r, mk] - t_em[mk] - clk_0[k_r] - drift_s_per_s[k_r] * t_ev_centered[mk]
        return resid, clk_0, drift_s_per_s

    allow_3d = bool(getattr(args, "allow_3d_emitters", False)) or any(bool(nd.get("allow_3d_emitters", False)) for nd in nodes_raw)
    use_wg = (not allow_3d) and str(getattr(args, "propagation", "auto")).strip().lower() == "waveguide"
    f_wg_hz = float(getattr(args, "freq_khz", None) or 20.0) * 1000.0
    v_wg_nodes = np.full(n_nodes, 0.9922 * C_KMS, dtype=np.float64)
    if use_wg and f_wg_hz >= 5000.0:
        for k_w, nd_w in enumerate(nodes_raw):
            fc1_vals = []
            if isinstance(nd_w.get("vlf_tweek"), dict) and "fc1_hz" in nd_w["vlf_tweek"]:
                fc1_vals.append(float(nd_w["vlf_tweek"]["fc1_hz"]))
            for ep_w in (nd_w.get("ionosphere_epochs") or []):
                if isinstance(ep_w.get("vlf_tweek"), dict) and "fc1_hz" in ep_w["vlf_tweek"]:
                    fc1_vals.append(float(ep_w["vlf_tweek"]["fc1_hz"]))
            if fc1_vals:
                fc1_k = float(np.clip(np.median(fc1_vals), 1100.0, 3800.0))
                v_k = C_KMS * math.sqrt(max(0.95, 1.0 - (fc1_k / f_wg_hz) ** 2))
                v_wg_nodes[k_w] = float(np.clip(v_k, 0.975 * C_KMS, 0.997 * C_KMS))
    v_wg_kms = float(np.mean(v_wg_nodes))

    seed_nodes_ll = [anchor_ll if (k == anchor_idx and anchor_ll is not None) else sky_seeds[k] for k in range(n_nodes)]
    s_lats0 = np.array([la for la, _ in seed_nodes_ll], dtype=np.float64)
    s_lons0 = np.array([lo for _, lo in seed_nodes_ll], dtype=np.float64)
    r_seed = np.array([wgs84_ecef(la, lo) for la, lo in seed_nodes_ll], dtype=np.float64)
    lat_c0 = float(np.mean(s_lats0))
    lon_c0 = float(np.mean(s_lons0))
    g_lats = np.linspace(max(-78.0, lat_c0 - 44.0), min(78.0, lat_c0 + 44.0), 67)
    g_lons = np.linspace(lon_c0 - (95.0 if use_wg else 60.0), lon_c0 + (95.0 if use_wg else 60.0), (121 if use_wg else 97))
    if use_wg:
        gla_f, glo_f = np.repeat(g_lats, len(g_lons)), np.tile(g_lons, len(g_lats))
        d_grid_st = geodesic_distance_km(s_lats0[:, None], s_lons0[:, None], gla_f[None, :], glo_f[None, :]) / v_wg_kms
        geom_center = (geodesic_distance_km(s_lats0, s_lons0, lat_c0, lon_c0) - float(geodesic_distance_km(s_lats0[0], s_lons0[0], lat_c0, lon_c0))) / v_wg_kms
    else:
        gpts = wgs84_surface_grid_ecef(g_lats, g_lons)
        d_grid_st = np.linalg.norm(r_seed[:, None, :] - gpts[None, :, :], axis=2) / C_MPS
        r_center_surf = wgs84_ecef(lat_c0, lon_c0)
        geom_center = (np.linalg.norm(r_seed - r_center_surf[None, :], axis=1) - float(np.linalg.norm(r_seed[0] - r_center_surf))) / C_MPS
    _, c_v0, d_v0 = _project_clock_nuisance(dt_meas - geom_center[:, None], robust=True)
    clk_cur, drift_cur = c_v0[:, None], d_v0[:, None]
    ev_seeds: list[tuple[float, float]] = [(lat_c0, lon_c0)] * n_events
    for _ in range(8):
        dt_deb = dt_meas - clk_cur - drift_cur * t_ev_centered[None, :]
        ev_seeds = []
        for m in range(n_events):
            mm = obs_mask[:, m]
            dg_m = d_grid_st[mm] - np.mean(d_grid_st[mm], axis=0, keepdims=True)
            dt_m = dt_deb[mm, m : m + 1] - float(np.mean(dt_deb[mm, m]))
            ib = int(np.argmin(np.sum(np.abs(dg_m - dt_m), axis=0)))
            ev_seeds.append((float(g_lats[ib // len(g_lons)]), float(g_lons[ib % len(g_lons)])))
        if use_wg:
            e_la = np.array([la for la, _ in ev_seeds], dtype=np.float64)
            e_lo = np.array([lo for _, lo in ev_seeds], dtype=np.float64)
            d_c = geodesic_distance_km(s_lats0[:, None], s_lons0[:, None], e_la[None, :], e_lo[None, :]) / v_wg_kms
        else:
            r_ev_c = np.array([wgs84_ecef(la, lo) for la, lo in ev_seeds], dtype=np.float64)
            d_c = np.linalg.norm(r_seed[:, None, :] - r_ev_c[None, :, :], axis=2) / C_MPS
        _, c_v, d_v = _project_clock_nuisance(dt_meas - d_c, robust=True)
        clk_cur, drift_cur = c_v[:, None], d_v[:, None]

    ev_stride = 3 if allow_3d else 2
    lon_pad_e = 110.0 if use_wg else 75.0
    x0_slam, lo_slam, hi_slam = [], [], []
    for k_idx, (la_s, lo_s) in enumerate(seed_nodes_ll):
        x0_slam.extend([la_s, lo_s])
        if k_idx == anchor_idx and anchor_ll is not None:
            lo_slam.extend([anchor_ll[0] - 1e-4, anchor_ll[1] - 1e-4])
            hi_slam.extend([anchor_ll[0] + 1e-4, anchor_ll[1] + 1e-4])
        else:
            lo_slam.extend([max(-84.0, la_s - 12.0), lo_s - 18.0])
            hi_slam.extend([min(84.0, la_s + 12.0), lo_s + 18.0])
    for la_e, lo_e in ev_seeds:
        if allow_3d:
            x0_slam.extend([la_e, lo_e, 1.5])
            lo_slam.extend([-84.0, lon_c0 - lon_pad_e, -2.0])
            hi_slam.extend([84.0, lon_c0 + lon_pad_e, 4.6])
        else:
            x0_slam.extend([la_e, lo_e])
            lo_slam.extend([-84.0, lon_c0 - lon_pad_e])
            hi_slam.extend([84.0, lon_c0 + lon_pad_e])

    def _decode_emitters(x: np.ndarray) -> np.ndarray:
        base_e = 2 * n_nodes
        if allow_3d:
            return np.array([wgs84_ecef(float(x[base_e + 3 * m]), float(x[base_e + 3 * m + 1]), (10.0 ** float(x[base_e + 3 * m + 2])) * 1000.0) for m in range(n_events)], dtype=np.float64)
        return np.array([wgs84_ecef(float(x[base_e + 2 * m]), float(x[base_e + 2 * m + 1])) for m in range(n_events)], dtype=np.float64)

    tdoa_scale_s = 0.00018 if use_wg else 3.0e-6

    def _prop_matrix(x: np.ndarray) -> np.ndarray:
        if use_wg:
            n_la = np.array([float(x[2 * k]) for k in range(n_nodes)], dtype=np.float64)
            n_lo = np.array([float(x[2 * k + 1]) for k in range(n_nodes)], dtype=np.float64)
            base_e = 2 * n_nodes
            e_la = np.array([float(x[base_e + 2 * m]) for m in range(n_events)], dtype=np.float64)
            e_lo = np.array([float(x[base_e + 2 * m + 1]) for m in range(n_events)], dtype=np.float64)
            return geodesic_distance_km(n_la[:, None], n_lo[:, None], e_la[None, :], e_lo[None, :]) / v_wg_nodes[:, None]
        r_nodes = np.array([wgs84_ecef(float(x[2 * k]), float(x[2 * k + 1])) for k in range(n_nodes)], dtype=np.float64)
        r_evs = _decode_emitters(x)
        return np.linalg.norm(r_nodes[:, None, :] - r_evs[None, :, :], axis=2) / C_MPS

    def _slam_res(x: np.ndarray, robust_clk: bool = False) -> np.ndarray:
        d_km = _prop_matrix(x)
        resid_mat, _, _ = _project_clock_nuisance(dt_meas - d_km, robust=robust_clk)
        tdoa_res = (resid_mat[1:] if all_obs_node0 else resid_mat).ravel() / tdoa_scale_s
        sky_res = []
        for k, ((la_sk, lo_sk), (sig_la, sig_lo)) in enumerate(zip(sky_seeds, sky_sigs)):
            if k == anchor_idx and anchor_ll is not None:
                sky_res.extend([(float(x[2 * k]) - anchor_ll[0]) / 1e-4, (float(x[2 * k + 1]) - anchor_ll[1]) / 1e-4])
            else:
                sky_res.extend([(float(x[2 * k]) - la_sk) / max(2.5, 1.5 * sig_la), (float(x[2 * k + 1]) - lo_sk) / max(3.5, 1.5 * sig_lo)])
        return np.concatenate([tdoa_res, np.array(sky_res, dtype=np.float64)])

    sol_huber = solve_nls(lambda x: _slam_res(x, True), np.array(x0_slam), lo_slam, hi_slam, soft_scale=2.0, max_nfev=240)
    sol_sl = solve_nls(lambda x: _slam_res(x, False), sol_huber.x, lo_slam, hi_slam, soft_scale=(1.5 if use_wg else 0.0), max_nfev=250)
    xf = sol_sl.x
    d_km_f = _prop_matrix(xf)
    resid_f, clk_skews, clk_drifts = _project_clock_nuisance(dt_meas - d_km_f, robust=use_wg)
    obs_sub = obs_mask[1:] if all_obs_node0 else obs_mask
    res_sub = resid_f[1:] if all_obs_node0 else resid_f
    tdoa_rms_us = float(np.sqrt(np.mean(res_sub[obs_sub] ** 2))) * 1e6 if np.any(obs_sub) else 0.0

    n_tdoa_eq = int(np.sum(obs_sub))
    n_tdoa_len = (n_nodes - 1 if all_obs_node0 else n_nodes) * n_events
    s2_sl = max(0.25, float(np.sum(sol_sl.fun[:n_tdoa_len] ** 2)) / max(1, n_tdoa_eq - (2 * n_nodes + ev_stride * n_events - 3)))
    cov_sl = s2_sl * np.linalg.pinv(sol_sl.jac.T @ sol_sl.jac, rcond=1e-10)
    diag_var = np.maximum(0.0, np.diag(cov_sl))

    assimilated = []
    for k in range(n_nodes):
        lat_k = float(xf[2 * k])
        sig_lat_km = math.sqrt(float(diag_var[2 * k])) * 111.13
        sig_lon_km = math.sqrt(float(diag_var[2 * k + 1])) * 111.32 * abs(math.cos(math.radians(lat_k)))
        assimilated.append({
            "node_index": k,
            "sky_seed_lat_lon": [round(sky_seeds[k][0], 3), round(sky_seeds[k][1], 3)],
            "sky_seed_1sigma_deg": [round(sky_sigs[k][0], 2), round(sky_sigs[k][1], 2)],
            "slam_lat_deg": round(lat_k, 4),
            "slam_lon_deg": round(((float(xf[2 * k + 1]) + 180.0) % 360.0) - 180.0, 4),
            "position_1sigma_km": round(math.hypot(sig_lat_km, sig_lon_km), 2),
            "relative_clock_skew_ms": round(float(clk_skews[k]) * 1000.0, 4),
            "clock_drift_ppm": round(float(clk_drifts[k]) * 1.0e6, 4),
            **({"waveguide_velocity_kms": round(float(v_wg_nodes[k]), 2)} if use_wg else {}),
        })
    base_e = 2 * n_nodes
    emitters = []
    for m in range(n_events):
        em_obj = {
            "event_index": m,
            "lat_deg": round(float(xf[base_e + ev_stride * m]), 4),
            "lon_deg": round(((float(xf[base_e + ev_stride * m + 1]) + 180.0) % 360.0) - 180.0, 4),
        }
        if allow_3d:
            em_obj["alt_km"] = round(10.0 ** float(xf[base_e + 3 * m + 2]), 2)
        emitters.append(em_obj)
    return {
        "mode": "PARASITIC_ZERO_COORDINATE_RADIO_SLAM",
        "nodes_assimilated": n_nodes,
        "events_fused": n_events,
        "min_coincidence_sigma": round(float(min_snr_slam if min_snr_slam < 1e8 else 0.0), 2),
        "clock_drift_projected": solve_clk_drift,
        "post_slam_tdoa_rms_us": round(tdoa_rms_us, 2),
        "assimilated_stations": assimilated,
        "reconstructed_emitters": emitters,
    }


def extract_subband_iq(
    iq: np.ndarray,
    fs_hz: float,
    bandpass_hz: tuple[float, float] | None = None,
    notch_hz: tuple[float, float] | None = None,
    min_fs_sub: float = 2400.0,
) -> tuple[np.ndarray, float, float]:
    """Isolate, center, and decimate a passband sub-channel via alias-free FFT filtering."""
    z = np.asarray(iq, dtype=np.complex64)
    z = z - np.mean(z)
    n = len(z)
    if n < 32:
        return z.astype(np.complex64), float(fs_hz), 0.0
    if bandpass_hz is None:
        lo_hz, hi_hz = -0.45 * float(fs_hz), +0.45 * float(fs_hz)
    else:
        lo_hz, hi_hz = float(bandpass_hz[0]), float(bandpass_hz[1])
    bw_hz = max(40.0, hi_hz - lo_hz)
    f_mid = 0.5 * (lo_hz + hi_hz)
    fg = np.fft.fftfreq(n, 1.0 / float(fs_hz))
    X = np.fft.fft(z)
    sp = np.abs(X) ** 2
    in_m = (fg >= lo_hz) & (fg <= hi_hz)
    if notch_hz is not None:
        in_m &= ~((fg >= float(notch_hz[0])) & (fg <= float(notch_hz[1])))
    out_m = (np.abs(fg) >= min(120.0, 0.05 * float(fs_hz))) & (~((fg >= lo_hz) & (fg <= hi_hz)))
    fl_val = float(np.median(sp[out_m])) if np.any(out_m) else float(np.percentile(sp, 25))
    pk_val = float(np.percentile(sp[in_m], 99.2)) if np.any(in_m) else fl_val
    snr_db = 10.0 * math.log10((pk_val + 1e-12) / (fl_val + 1e-12))

    zb = np.fft.ifft(np.where(in_m, X, 0.0))
    if abs(f_mid) > 1e-3:
        zb = zb * np.exp((-2j * math.pi * f_mid / float(fs_hz)) * np.arange(n, dtype=np.float64))
    dec = max(1, int(math.floor(float(fs_hz) / max(float(min_fs_sub), 1.6 * bw_hz))))
    fs_sub = float(fs_hz) / float(dec)
    nd = n // dec
    if dec > 1 and nd >= 32:
        Xb = np.fft.fftshift(np.fft.fft(zb[: nd * dec]))
        c0 = (nd * dec) // 2 - nd // 2
        z_sub = np.fft.ifft(np.fft.ifftshift(Xb[c0 : c0 + nd])) * (1.0 / dec)
    else:
        z_sub = zb[:nd]
        fs_sub = float(fs_hz)
    std_z = float(np.std(z_sub))
    if std_z > 1e-12:
        z_sub = z_sub / std_z
    return z_sub.astype(np.complex64), fs_sub, snr_db


def inspect_passband(
    records: list[dict],
    f_center_hz: float = 0.0,
    min_snr_db: float = 6.0,
    merge_gap_hz: float = 200.0,
) -> dict:
    """Segment multi-station passband emissions and compute Gabor TDOA CRLBs, Spectral Kurtosis, and cyclostationary rates."""
    iq_recs = [r for r in records if "iq" in r and len(r["iq"]) >= 512]
    if not iq_recs:
        raise SystemExit("inspect requires at least one IQ stream or cohort")
    fs = float(iq_recs[0]["fs"])
    n_min = min(len(r["iq"]) for r in iq_recs)
    nfft = min(4096, max(256, 1 << int(math.floor(math.log2(max(256, n_min // 8))))))
    step = max(64, nfft // 2)
    f_grid = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))
    df_bin = fs / float(nfft)
    win = np.hanning(nfft).astype(np.float64)[None, :]

    ex_list: list[np.ndarray] = []
    sk_list: list[np.ndarray] = []
    psd_lin_list: list[np.ndarray] = []
    fl_lin_list: list[np.ndarray] = []
    n_blk_f = 16
    c0_fl = int(round(0.11 * nfft))
    c1_fl = nfft - c0_fl
    n_core_fl = ((c1_fl - c0_fl) // n_blk_f) * n_blk_f
    c1_fl = c0_fl + n_core_fl
    blk_w = n_core_fl // n_blk_f
    x_blk = np.linspace(-0.78, 0.78, n_blk_f)
    x_full = np.linspace(-1.0, 1.0, nfft)

    for r in iq_recs:
        z = np.asarray(r["iq"][:n_min], dtype=np.complex128)
        z -= np.mean(z)
        starts = list(range(0, len(z) - nfft + 1, step))
        frames = np.stack([z[s : s + nfft] for s in starts], axis=0) * win
        P = np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)) ** 2
        m_fr = float(len(starts))
        s_mean = np.mean(P, axis=0)
        mid = nfft // 2
        s_mean[mid - 1 : mid + 2] = np.median(s_mean[max(0, mid - 8) : min(nfft, mid + 9)])
        s_db = 10.0 * np.log10(s_mean + 1e-18)
        y_blk = np.percentile(s_db[c0_fl:c1_fl].reshape(n_blk_f, blk_w), 22, axis=1)
        fl_db = np.polyval(np.polyfit(x_blk, y_blk, 2), x_full)
        fl_lin = 10.0 ** (fl_db / 10.0)
        ex_db = s_db - fl_db
        sk_f = (m_fr / (m_fr + 1.0)) * (np.mean(P * P, axis=0) / (s_mean * s_mean + 1e-30) - 2.0) if m_fr >= 4 else np.zeros(nfft)
        ex_list.append(ex_db)
        sk_list.append(sk_f)
        psd_lin_list.append(s_mean)
        fl_lin_list.append(fl_lin)

    ex_mat = np.stack(ex_list, axis=0)
    sk_mat = np.stack(sk_list, axis=0)
    valid_edge = np.abs(f_grid) <= 0.39 * fs
    n_rx = len(iq_recs)
    min_rx_hit = 1 if n_rx < 3 else max(2, min(4, (len(records) + 2) // 3))
    rx_hits = np.sum(ex_mat >= float(min_snr_db), axis=0)
    net_ex = np.percentile(ex_mat, 75, axis=0) if n_rx >= 3 else np.max(ex_mat, axis=0)
    active_bins = np.where(valid_edge & (rx_hits >= min_rx_hit) & (net_ex >= float(min_snr_db)))[0]

    signals_out: list[dict] = []
    if len(active_bins) > 0:
        max_gap_bins = max(2, int(round(float(merge_gap_hz) / df_bin)))
        groups: list[tuple[int, int]] = []
        g0 = int(active_bins[0])
        gp = g0
        for bi in active_bins[1:]:
            b_int = int(bi)
            # Do not merge two narrow pure-CW carriers separated by >= 75 Hz
            prev_cw = (gp - g0 <= 4) and (float(np.median(sk_mat[:, g0 : gp + 1])) < -0.30)
            if (b_int - gp) <= (max(2, int(round(65.0 / df_bin))) if prev_cw else max_gap_bins):
                gp = b_int
            else:
                groups.append((g0, gp))
                g0 = gp = b_int
        groups.append((g0, gp))

        for b_lo, b_hi in groups:
            raw_lo, raw_hi = float(f_grid[b_lo]), float(f_grid[b_hi])
            raw_bw = max(df_bin, raw_hi - raw_lo + df_bin)
            pad_hz = min(400.0, max(55.0, 0.22 * raw_bw))
            lo_p = max(-0.405 * fs, raw_lo - pad_hz)
            hi_p = min(+0.405 * fs, raw_hi + pad_hz)
            seg_snrs = np.max(ex_mat[:, b_lo : b_hi + 1], axis=1)
            heard_idx = np.where(seg_snrs >= float(min_snr_db))[0]
            if len(heard_idx) < min_rx_hit:
                continue
            best_k = int(heard_idx[int(np.argmax(seg_snrs[heard_idx]))])
            w_sig = np.maximum(0.0, psd_lin_list[best_k][b_lo : b_hi + 1] - fl_lin_list[best_k][b_lo : b_hi + 1])
            w_sum = float(np.sum(w_sig)) + 1e-30
            f_seg = f_grid[b_lo : b_hi + 1]
            f_cent = float(np.sum(f_seg * w_sig) / w_sum)
            # Threshold at -20 dB of segment peak when computing Gabor RMS bandwidth so flat noise skirts never inflate beta_rms
            w_core = np.where(w_sig >= 0.01 * float(np.max(w_sig)), w_sig, 0.0)
            gabor_bw = math.sqrt(float(np.sum(((f_seg - f_cent) ** 2) * w_core) / (float(np.sum(w_core)) + 1e-30)))
            med_snr_db = float(np.median(seg_snrs[heard_idx]))
            snr_lin = min(1000.0, 10.0 ** (med_snr_db / 10.0))
            crlb_us = 1.0e6 / (2.0 * math.pi * max(0.25, gabor_bw) * math.sqrt(2.0 * max(1.0, snr_lin)))
            sk_med = float(np.median(sk_mat[heard_idx][:, int(np.argmax(w_sig)) + b_lo]))

            # Blind cyclostationary modulation / frame / radar-sweep rate on best station
            z_sub, fs_sub, _ = extract_subband_iq(iq_recs[best_k]["iq"][:n_min], fs, (lo_p, hi_p), min_fs_sub=max(800.0, 2.2 * (hi_p - lo_p)))
            cyc_hz, cyc_snr_db = None, 0.0
            if len(z_sub) >= 256:
                env_c = np.abs(z_sub).astype(np.float64) ** 2
                env_c -= np.mean(env_c)
                fm_c = np.angle(z_sub[1:] * np.conj(z_sub[:-1])).astype(np.float64)
                fm_c = (fm_c - np.mean(fm_c)) ** 2
                fm_c -= np.mean(fm_c)
                for feat in (env_c, fm_c):
                    nf_c = len(feat)
                    fc_grid = np.fft.rfftfreq(nf_c, 1.0 / fs_sub)
                    sp_c = np.abs(np.fft.rfft(feat * np.hanning(nf_c))) ** 2
                    m_cyc = (fc_grid >= max(0.8, 4.0 * fs_sub / nf_c)) & (fc_grid <= min(1200.0, 0.42 * fs_sub))
                    if np.sum(m_cyc) >= 8:
                        c_idx = np.where(m_cyc)[0]
                        ic_pk = int(c_idx[int(np.argmax(sp_c[c_idx]))])
                        loc_fl = float(np.median(sp_c[max(c_idx[0], ic_pk - 24) : min(c_idx[-1] + 1, ic_pk + 25)])) + 1e-30
                        snr_c = 10.0 * math.log10(float(sp_c[ic_pk]) / loc_fl + 1e-18)
                        if snr_c > cyc_snr_db:
                            cyc_snr_db = snr_c
                            cyc_hz = float(fc_grid[ic_pk]) + refined_subbin_delta(sp_c, ic_pk, log_domain=True) * (fs_sub / float(nf_c))
                if cyc_snr_db < 9.5:
                    cyc_hz = None

            if gabor_bw < 5.5 and raw_bw < 35.0:
                em_cls, rec_m = "UNMODULATED_CW", "fdoa_only"
            elif raw_bw >= 2200.0 and cyc_hz is not None and 5.0 <= cyc_hz <= 120.0:
                em_cls, rec_m = "SWEEP_OTHR_FMCW", "caf"
            elif sk_med >= 0.65:
                em_cls, rec_m = "PULSED_OR_BURST", "caf"
            elif sk_med <= -0.22 and raw_bw <= 1200.0:
                em_cls, rec_m = "FSK_OR_MSK", "fm"
            elif raw_bw <= 3600.0:
                em_cls, rec_m = "TONE_COMB_OR_SSB", "caf"
            else:
                em_cls, rec_m = "WIDEBAND_MOD", "caf"

            # Detect distinct burst epochs [t0_s, t1_s] when emission is pulsed/TDMA (sk_med >= 1.2)
            burst_wins: list[list[float]] = []
            if sk_med >= 1.2 and len(z_sub) >= int(0.8 * fs_sub):
                blk_e = max(16, int(round(0.08 * fs_sub)))
                nb_e = len(z_sub) // blk_e
                if nb_e >= 8:
                    p_tr = np.mean((np.abs(z_sub[: nb_e * blk_e]) ** 2).reshape(nb_e, blk_e), axis=1)
                    thr_b = float(np.percentile(p_tr, 35)) * 2.8 + 1e-12
                    act_b = p_tr >= thr_b
                    in_b, b_st = False, 0
                    for bi_t, flag_b in enumerate(act_b):
                        if flag_b and not in_b:
                            in_b, b_st = True, bi_t
                        elif (not flag_b) and in_b:
                            in_b = False
                            if (bi_t - b_st) * (blk_e / fs_sub) >= 0.35:
                                burst_wins.append([round(max(0.0, (b_st - 1) * blk_e / fs_sub), 2), round(min(n_min / fs, (bi_t + 1) * blk_e / fs_sub), 2)])
                    if in_b and (nb_e - b_st) * (blk_e / fs_sub) >= 0.35:
                        burst_wins.append([round(max(0.0, (b_st - 1) * blk_e / fs_sub), 2), round(n_min / fs, 2)])

            signals_out.append({
                "freq_khz": round((f_center_hz + f_cent) / 1000.0, 3) if f_center_hz > 0 else round(f_cent / 1000.0, 3),
                "offset_hz": round(f_cent, 1),
                "occupied_bw_hz": round(raw_bw, 1),
                "gabor_bw_hz": round(gabor_bw, 2),
                "tdoa_crlb_us": round(crlb_us, 1),
                "tdoa_viable": bool(gabor_bw >= 6.0 and len(heard_idx) >= min(4, n_rx)),
                "bandpass_hz": [round(lo_p, 1), round(hi_p, 1)],
                "stations_heard": int(len(heard_idx)),
                "median_snr_db": round(med_snr_db, 2),
                "max_snr_db": round(float(np.max(seg_snrs[heard_idx])), 2),
                "spectral_kurtosis": round(sk_med, 3),
                "cyclic_rate_hz": (round(cyc_hz, 3) if cyc_hz is not None else None),
                "cyclic_snr_db": round(cyc_snr_db, 2),
                "burst_windows_s": burst_wins,
                "emission_class": em_cls,
                "recommended_correlator": rec_m,
            })

    signals_out.sort(key=lambda s: (1 if s["tdoa_viable"] else 0, s["stations_heard"], s["median_snr_db"]), reverse=True)
    return {
        "mode": "PASSBAND_SIGNAL_INSPECTOR",
        "center_freq_hz": f_center_hz,
        "sample_rate_hz": fs,
        "duration_seconds": round(n_min / fs, 2),
        "stations_inspected": n_rx,
        "signals_detected": len(signals_out),
        "signals": signals_out,
    }


def solve_inspect(args: argparse.Namespace) -> dict:
    """Run CLI passband emission segmentation, Gabor CRLB scoring, and cyclostationary rate analysis."""
    src_in = getattr(args, "input_source", None)
    def_fs = float(getattr(args, "rate_hz", 48_000))
    if src_in and not getattr(args, "cohort", None):
        sp = pathlib.Path(str(src_in))
        if sp.is_dir() or sp.name in ("manifest.json", "meta.json"):
            args.cohort = str(sp)
            recs, f_hz = load_cohort_records(args, default_freq_hz=0.0, default_rate_hz=def_fs)
        else:
            iq, fs, t0, uri_mhz = load_iq_source(str(src_in), default_rate_hz=def_fs)
            f_hz = float(args.freq_mhz) * 1.0e6 if getattr(args, "freq_mhz", None) is not None else ((uri_mhz or 0.0) * 1.0e6)
            recs = [{"lat": 0.0, "lon": 0.0, "iq": iq, "fs": fs, "t0": t0}]
    else:
        recs, f_hz = load_cohort_records(args, default_freq_hz=0.0, default_rate_hz=def_fs)
    return inspect_passband(recs, f_center_hz=f_hz, min_snr_db=float(getattr(args, "min_snr_db", 6.0)), merge_gap_hz=float(getattr(args, "merge_gap_hz", 200.0)))


def closure_vet_baselines(
    n_stations: int,
    raw_pairs: list[dict],
    tol_s: float = 0.00080,
) -> tuple[list[dict], float, np.ndarray, list[int]]:
    """Filter baselines to the biconnected 2-core and project delays onto triangle cycle closure via Huber IRLS."""
    if len(raw_pairs) < 3 or n_stations < 3:
        return raw_pairs, 0.0, np.zeros(n_stations, dtype=np.float64), []

    # Strip degree-1 dangling leaf edges so every retained baseline participates in at least one closed cycle
    work = list(raw_pairs)
    if n_stations >= 4:
        changed = True
        while changed and len(work) >= 3:
            changed = False
            deg: dict[int, int] = {}
            for p in work:
                deg[int(p["i"])] = deg.get(int(p["i"]), 0) + 1
                deg[int(p["j"])] = deg.get(int(p["j"]), 0) + 1
            pruned = [p for p in work if deg.get(int(p["i"]), 0) >= 2 and deg.get(int(p["j"]), 0) >= 2]
            if len(pruned) < len(work) and len(pruned) >= 3:
                work = pruned
                changed = True

    def _irls_potentials(edges: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        m = len(edges)
        a_m = np.zeros((m, n_stations), dtype=np.float64)
        y_v = np.zeros(m, dtype=np.float64)
        w_b = np.zeros(m, dtype=np.float64)
        ref_node = int(edges[0]["i"])
        for r_k, p in enumerate(edges):
            a_m[r_k, int(p["i"])] = -1.0
            a_m[r_k, int(p["j"])] = +1.0
            y_v[r_k] = float(p["dt_s"])
            w_b[r_k] = min(5.0, math.sqrt(max(1.0, float(p["z_sigma"]) / 5.0)))
        free_cols = [k for k in range(n_stations) if k != ref_node]
        a_sub = a_m[:, free_cols]
        w = w_b.copy()
        reg_i = 1e-6 * np.eye(len(free_cols))
        t_sub = np.zeros(len(free_cols), dtype=np.float64)
        for _ in range(14):
            aw = a_sub * w[:, None]
            t_sub = np.linalg.lstsq(aw.T @ aw + reg_i, aw.T @ (y_v * w), rcond=None)[0]
            res = y_v - (a_sub @ t_sub)
            w = w_b / np.sqrt(1.0 + (res / tol_s) ** 2)
        t_all = np.zeros(n_stations, dtype=np.float64)
        for c_i, st_i in enumerate(free_cols):
            t_all[st_i] = float(t_sub[c_i])
        return t_all, y_v - (a_sub @ t_sub)

    t_pot, res_v = _irls_potentials(work)
    # Identify rogue stations with broken PPS / clock jumps whose median incident closure error exceeds 2.6 * tol_s
    dropped_sts: list[int] = []
    if n_stations >= 5 and len(work) >= 6:
        per_st_res: dict[int, list[float]] = {}
        for p, rv in zip(work, res_v):
            per_st_res.setdefault(int(p["i"]), []).append(abs(float(rv)))
            per_st_res.setdefault(int(p["j"]), []).append(abs(float(rv)))
        bad_cands = sorted([(float(np.median(v)), k) for k, v in per_st_res.items() if len(v) >= 2 and float(np.median(v)) > 2.6 * tol_s], reverse=True)
        for _, bad_k in bad_cands[: max(1, n_stations // 5)]:
            rem_edges = [p for p in work if int(p["i"]) != bad_k and int(p["j"]) != bad_k]
            if len(rem_edges) >= 3:
                work = rem_edges
                dropped_sts.append(bad_k)
        if dropped_sts:
            t_pot, res_v = _irls_potentials(work)

    vetted = []
    inl_r = []
    for p, rv in zip(work, res_v):
        if abs(float(rv)) <= 2.25 * tol_s:
            vetted.append({**p, "closure_err_ms": round(float(rv) * 1000.0, 4), "denoised_dt_s": round(float(t_pot[int(p['j'])] - t_pot[int(p['i'])]), 7)})
            inl_r.append(float(rv))
    active_vet = {int(p["i"]) for p in vetted} | {int(p["j"]) for p in vetted}
    if active_vet:
        dropped_sts = sorted(set(dropped_sts) | {k for k in range(n_stations) if k not in active_vet})
    clos_rms_ms = (math.sqrt(float(np.mean(np.square(inl_r)))) * 1000.0) if inl_r else 99.0
    return vetted, clos_rms_ms, t_pot, dropped_sts


def _off_causal_z_score(cc: np.ndarray, c_idx: np.ndarray, bg_mask: np.ndarray, fs_sub: float) -> tuple[int, float, float] | None:
    """Score the interior causal cross-correlation peak against off-causal background MAD."""
    if len(c_idx) < 3:
        return None
    pk_l = int(np.argmax(cc[c_idx]))
    if pk_l == 0 or pk_l == len(c_idx) - 1:
        return None
    pk = int(c_idx[pk_l])
    if np.sum(bg_mask) >= 16:
        bg_vals = cc[bg_mask]
    else:
        excl = max(6, int(round(0.004 * fs_sub)))
        idx_all = np.arange(len(cc))
        bg_vals = cc[np.abs(idx_all - pk) > excl]
    if len(bg_vals) < 8:
        return None
    med_bg = float(np.median(bg_vals))
    mad_bg = float(np.median(np.abs(bg_vals - med_bg))) * 1.4826 + 1e-12
    return pk, (float(cc[pk]) - med_bg) / mad_bg, refined_subbin_delta(cc, pk)


def correlate_cohort(
    records: list[dict],
    bandpass_hz: tuple[float, float] | None = None,
    notch_hz: tuple[float, float] | None = None,
    method: str = "auto",
    min_snr_db: float = 5.5,
    min_z: float = 5.0,
    env_lp_hz: float = 0.0,
    closure_tol_ms: float = 0.85,
) -> dict:
    """Estimate pairwise sub-band delays and LO offsets (caf, scot, fm, hbt, auto) with 2-core cycle-closure vetting."""
    iq_recs = [r for r in records if "iq" in r and len(r["iq"]) >= 256]
    if len(iq_recs) < 3:
        raise SystemExit("correlate requires at least 3 stations with IQ streams")

    fs_base = float(iq_recs[0]["fs"])
    sub_sts: list[dict] = []
    for r in iq_recs:
        z_s, fs_s, snr_s = extract_subband_iq(r["iq"], float(r["fs"]), bandpass_hz=bandpass_hz, notch_hz=notch_hz, min_fs_sub=min(fs_base, 2400.0))
        if snr_s >= float(min_snr_db):
            st_entry = {
                "host": str(r.get("host", f"rx_{len(sub_sts)}")),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "t0": float(r.get("t0", 0.0)),
                "hw_class": str(r.get("hw_class", "kiwi_66m")),
                "snr_db": snr_s,
                "fs_sub": fs_s,
                "z_d": z_s,
            }
            for opt_k in ("h_ion_km", "tweek_fc1_hz", "sky_audit_lat", "sky_audit_lon", "sky_audit_tol_km"):
                if r.get(opt_k) is not None:
                    st_entry[opt_k] = float(r[opt_k])
            sub_sts.append(st_entry)

    if len(sub_sts) < 3:
        return {
            "mode": "COHORT_BASELINE_CORRELATOR",
            "method_used": method,
            "stations_passing_snr": len(sub_sts),
            "raw_baselines": 0,
            "vetted_baselines": 0,
            "closure_rms_ms": None,
            "stations": [],
            "baselines": [],
        }

    fs_sub = float(sub_sts[0]["fs_sub"])
    nd = min(len(s["z_d"]) for s in sub_sts)
    bw_eff = (float(bandpass_hz[1]) - float(bandpass_hz[0])) if bandpass_hz is not None else 0.8 * fs_sub
    has_clones = any(s["hw_class"] == "kiwi_122m" for s in sub_sts) and any(s["hw_class"] != "kiwi_122m" for s in sub_sts)
    hw_pad_s = 0.0065 if has_clones else 0.0025

    def _run_estimator(est: str) -> list[dict]:
        pairs_e: list[dict] = []
        if est in ("caf", "scot"):
            tv_d = np.arange(nd, dtype=np.float64) / fs_sub
            blk_s = min(nd / fs_sub, 1.6 if bw_eff < 2500.0 else 0.8)
            blk = max(64, min(nd, int(round(blk_s * fs_sub))))
            step_b = max(1, blk // 2)
            starts = list(range(0, nd - blk + 1, step_b)) or [0]
            nfft_b = 1 << int(math.ceil(math.log2(max(128, 2 * blk))))
            lags_s = (np.arange(nfft_b) - nfft_b // 2) / fs_sub
            win_b = np.hanning(blk).astype(np.float32)[None, :]
            df_grid = np.linspace(-2.5, 2.5, 21) if est == "caf" else np.array([0.0])
            coarse_idx = list(range(0, len(df_grid), 3)) if est == "caf" else [0]

            z0_list = []
            z_bank = []
            for s in sub_sts:
                zd = s["z_d"][:nd]
                b0 = np.stack([zd[st : st + blk] for st in starts], axis=0) * win_b
                f0 = np.fft.fft(b0, n=nfft_b, axis=1).astype(np.complex64)
                z0_list.append(f0)
                if est == "scot":
                    z_bank.append([f0])
                else:
                    bk = []
                    for dfv in df_grid:
                        zds = zd * np.exp((-2j * math.pi * float(dfv)) * tv_d).astype(np.complex64)
                        bs = np.stack([zds[st : st + blk] for st in starts], axis=0) * win_b
                        bk.append(np.fft.fft(bs, n=nfft_b, axis=1).astype(np.complex64))
                    z_bank.append(bk)

            for i in range(len(sub_sts)):
                zi_c = np.conj(z0_list[i])
                for j in range(i + 1, len(sub_sts)):
                    d_ij = float(geodesic_distance_km(sub_sts[i]["lat"], sub_sts[i]["lon"], sub_sts[j]["lat"], sub_sts[j]["lon"]))
                    if d_ij < 25.0:
                        continue
                    t0_diff = float(sub_sts[j]["t0"] - sub_sts[i]["t0"])
                    max_dt = d_ij / C_KMS * 1.14 + hw_pad_s
                    c_idx = np.where(np.abs(lags_s + t0_diff) <= max_dt)[0]
                    bg_m = (np.abs(lags_s + t0_diff) >= max(0.045, max_dt + 0.015)) & (np.abs(lags_s + t0_diff) <= min(0.42 * blk_s, 0.360))

                    def _eval_df(k_df: int) -> np.ndarray:
                        prod = zi_c * z_bank[j][k_df]
                        ap = np.abs(prod)
                        reg = np.float32(0.18 * float(np.percentile(ap, 75)) + 1e-9)
                        return np.fft.fftshift(np.mean(np.abs(np.fft.ifft(prod / (np.sqrt(ap) + reg), axis=1)), axis=0))

                    best_k = coarse_idx[0]
                    best_cc = _eval_df(best_k)
                    best_v = float(np.max(best_cc[c_idx])) if len(c_idx) else -1.0
                    for kc in coarse_idx[1:]:
                        cc = _eval_df(kc)
                        pv = float(np.max(cc[c_idx])) if len(c_idx) else -1.0
                        if pv > best_v:
                            best_v, best_k, best_cc = pv, kc, cc
                    if est == "caf":
                        for kf in range(max(0, best_k - 2), min(len(df_grid), best_k + 3)):
                            if kf != best_k:
                                cc = _eval_df(kf)
                                pv = float(np.max(cc[c_idx])) if len(c_idx) else -1.0
                                if pv > best_v:
                                    best_v, best_k, best_cc = pv, kf, cc

                    hit = _off_causal_z_score(best_cc, c_idx, bg_m, fs_sub)
                    if hit is not None and hit[1] >= float(min_z):
                        pk, z_sc, dlt = hit
                        dt_ij = float(lags_s[pk]) + dlt / fs_sub + t0_diff
                        pairs_e.append({"i": i, "j": j, "dt_s": dt_ij, "z_sigma": round(z_sc, 2), "df_hz": round(float(df_grid[best_k]), 3), "baseline_km": round(d_ij, 1)})
            return pairs_e

        # 1D real-valued feature cross-correlation ('fm' instantaneous frequency discriminator or 'hbt' intensity envelope)
        feats: list[np.ndarray] = []
        for s in sub_sts:
            zd = s["z_d"][:nd]
            if est == "fm":
                fv = np.angle(zd[1:] * np.conj(zd[:-1])).astype(np.float64)
            else:
                fv = np.abs(zd).astype(np.float64) ** 2
                if env_lp_hz > 0.0 and env_lp_hz < 0.45 * fs_sub:
                    fg_e = np.fft.rfftfreq(len(fv), 1.0 / fs_sub)
                    fv = np.fft.irfft(np.where(fg_e <= float(env_lp_hz), np.fft.rfft(fv), 0.0), n=len(fv))
            fv = (fv - float(np.mean(fv))) / (float(np.std(fv)) + 1e-12)
            feats.append(fv)
        nf = len(feats[0])
        nfft_f = 1 << int(math.ceil(math.log2(2 * nf)))
        rffts = [np.fft.rfft(f, n=nfft_f) for f in feats]
        lags_f = (np.arange(nfft_f) - nfft_f // 2) / fs_sub
        for i in range(len(sub_sts)):
            for j in range(i + 1, len(sub_sts)):
                d_ij = float(geodesic_distance_km(sub_sts[i]["lat"], sub_sts[i]["lon"], sub_sts[j]["lat"], sub_sts[j]["lon"]))
                if d_ij < 25.0:
                    continue
                t0_diff = float(sub_sts[j]["t0"] - sub_sts[i]["t0"])
                max_dt = d_ij / C_KMS * 1.14 + hw_pad_s
                c_idx = np.where(np.abs(lags_f + t0_diff) <= max_dt)[0]
                bg_m = (np.abs(lags_f + t0_diff) >= max(0.055, max_dt + 0.020)) & (np.abs(lags_f + t0_diff) <= min(0.42 * (nf / fs_sub), 0.450))
                cc = np.fft.fftshift(np.fft.irfft(np.conj(rffts[i]) * rffts[j], n=nfft_f)) / float(nf)
                hit = _off_causal_z_score(cc, c_idx, bg_m, fs_sub)
                if hit is not None and hit[1] >= float(min_z):
                    pk, z_sc, dlt = hit
                    dt_ij = float(lags_f[pk]) + dlt / fs_sub + t0_diff
                    pairs_e.append({"i": i, "j": j, "dt_s": dt_ij, "z_sigma": round(z_sc, 2), "df_hz": 0.0, "baseline_km": round(d_ij, 1)})
        return pairs_e

    tol_s = float(closure_tol_ms) * 1.0e-3
    m_req = method.strip().lower()
    cands_m = ["caf", "fm", "hbt"] if m_req == "auto" else [m_req]
    best_bundle = None
    for mc in cands_m:
        raw_p = _run_estimator(mc)
        vet_p, clos_ms, t_pot, drop_s = closure_vet_baselines(len(sub_sts), raw_p, tol_s=tol_s)
        sc_m = (len(vet_p), -clos_ms, len(raw_p))
        if best_bundle is None or sc_m > best_bundle[0]:
            best_bundle = (sc_m, mc, raw_p, vet_p, clos_ms, t_pot, drop_s)

    _, win_m, raw_win, vet_win, clos_win, t_pot_win, drop_win = best_bundle
    t0_valid = [float(s["t0"]) for s in sub_sts if float(s.get("t0", 0.0)) > 1.0e8]
    return {
        "mode": "COHORT_BASELINE_CORRELATOR",
        "method_used": win_m,
        "bandpass_hz": (list(bandpass_hz) if bandpass_hz is not None else None),
        "epoch_utc": (round(float(np.median(t0_valid)), 3) if t0_valid else None),
        "subband_fs_hz": round(fs_sub, 2),
        "stations_passing_snr": len(sub_sts),
        "dropped_rogue_stations": drop_win,
        "raw_baselines": len(raw_win),
        "vetted_baselines": len(vet_win),
        "closure_rms_ms": (round(clos_win, 4) if vet_win else None),
        "stations": [
            {
                "index": k, "host": s["host"], "lat": s["lat"], "lon": s["lon"], "hw_class": s["hw_class"],
                "snr_db": round(s["snr_db"], 2), "potential_ms": round(float(t_pot_win[k]) * 1000.0, 4),
                **({ok: s[ok] for ok in ("h_ion_km", "tweek_fc1_hz", "sky_audit_lat", "sky_audit_lon", "sky_audit_tol_km") if ok in s}),
            }
            for k, s in enumerate(sub_sts)
        ],
        "baselines": vet_win,
    }


def solve_correlate(args: argparse.Namespace) -> dict:
    """Run CLI pairwise baseline correlation and 2-core triangle cycle-closure vetting."""
    recs, f_hz = load_cohort_records(args, default_rate_hz=float(getattr(args, "rate_hz", 48_000)))
    bp = tuple(float(x) for x in args.bandpass_hz) if getattr(args, "bandpass_hz", None) else None
    nt = tuple(float(x) for x in args.notch_hz) if getattr(args, "notch_hz", None) else None
    res = correlate_cohort(
        recs,
        bandpass_hz=bp,  # type: ignore[arg-type]
        notch_hz=nt,      # type: ignore[arg-type]
        method=str(getattr(args, "method", "auto")),
        min_snr_db=float(getattr(args, "min_snr_db", 5.5)),
        min_z=float(getattr(args, "min_z", 5.0)),
        env_lp_hz=float(getattr(args, "env_lp_hz", 0.0)),
        closure_tol_ms=float(getattr(args, "closure_tol_ms", 0.85)),
    )
    res["center_freq_hz"] = f_hz
    if getattr(args, "out", None):
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        res["saved"] = str(out_p)
    return res


def invert_tdoa_wavefront(
    corr_obj: dict,
    f_center_hz: float = 14_000_000.0,
    propagation: str = "auto",
) -> dict:
    """Invert vetted TDOA baselines across inhomogeneous spherical skywave, waveguide, or 3D line-of-sight geometry."""
    sts = corr_obj.get("stations") or []
    bls_raw = corr_obj.get("baselines") or []
    if len(sts) < 3 or len(bls_raw) < 3:
        raise SystemExit(f"Wavefront inversion requires at least 3 vetted baselines (got {len(bls_raw)})")

    # Pre-inversion passive sky-audit quarantine for stations conflicting with their claimed coordinates
    quarantined_stations: list[dict] = []
    banned_idx: set[int] = set()
    for k_s, st_d in enumerate(sts):
        if st_d.get("sky_audit_lat") is not None and st_d.get("sky_audit_lon") is not None:
            tol_km = float(st_d.get("sky_audit_tol_km", 650.0))
            d_aud = float(geodesic_distance_km(float(st_d["lat"]), float(st_d["lon"]), float(st_d["sky_audit_lat"]), float(st_d["sky_audit_lon"])))
            if d_aud > tol_km:
                banned_idx.add(k_s)
                quarantined_stations.append({
                    "index": k_s,
                    "host": str(st_d.get("host", f"rx_{k_s}")),
                    "claimed_lat_lon": [round(float(st_d["lat"]), 4), round(float(st_d["lon"]), 4)],
                    "sky_audit_discrepancy_km": round(d_aud, 1),
                    "reason": "BLIND_SKY_AUDIT_MISMATCH",
                })
    bls = [b for b in bls_raw if int(b["i"]) not in banned_idx and int(b["j"]) not in banned_idx]
    if len(bls) < 3:
        banned_idx.clear()
        quarantined_stations.clear()
        bls = list(bls_raw)

    st_lats = np.array([float(s["lat"]) for s in sts], dtype=np.float64)
    st_lons = np.array([float(s["lon"]) for s in sts], dtype=np.float64)
    is_clone = np.array([1.0 if s.get("hw_class") == "kiwi_122m" else 0.0 for s in sts], dtype=np.float64)
    epoch_utc = float(corr_obj["epoch_utc"]) if corr_obj.get("epoch_utc") is not None and float(corr_obj["epoch_utc"]) > 1.0e8 else None
    if epoch_utc is None:
        t0_s = [float(s["t0"]) for s in sts if s.get("t0") is not None and float(s["t0"]) > 1.0e8]
        epoch_utc = float(np.median(t0_s)) if t0_s else None

    # Per-station passive ionospheric heights (h_ion_km) and VLF natural lightning tweek cutoffs (tweek_fc1_hz)
    obs_h_vals = [float(s["h_ion_km"]) if s.get("h_ion_km") is not None else float("nan") for s in sts]
    has_obs_h = sum(1 for v in obs_h_vals if math.isfinite(v)) >= 2
    dh_obs_st = np.zeros(len(sts), dtype=np.float64)
    if has_obs_h:
        h_fin_v = [v for v in obs_h_vals if math.isfinite(v)]
        h_mean_obs = float(np.mean(h_fin_v))
        for k_s, v in enumerate(obs_h_vals):
            if math.isfinite(v):
                dh_obs_st[k_s] = float(np.clip(v - h_mean_obs, -110.0, +110.0))

    obs_tw_fc1 = [float(s["tweek_fc1_hz"]) if s.get("tweek_fc1_hz") is not None else float("nan") for s in sts]
    has_obs_tw = any(math.isfinite(v) for v in obs_tw_fc1)

    prop_m = propagation.strip().lower()
    if prop_m == "auto":
        if 0.0 < f_center_hz <= 90_000.0:
            prop_m = "waveguide"
        elif 90_000.0 < f_center_hz <= 32_000_000.0:
            prop_m = "skywave"
        else:
            prop_m = "space"

    if prop_m in ("skywave", "groundwave", "waveguide"):
        v_eff_base = (0.9922 * C_KMS) if prop_m == "waveguide" else ((0.9985 * C_KMS) if prop_m == "groundwave" else C_KMS)
        h_cands = (0.0,) if prop_m in ("groundwave", "waveguide") else (0.0, 105.0, 230.0, 310.0)
        g_la = np.linspace(-72.0, 75.0, 148)
        g_lo = np.linspace(-180.0, 178.75, 288)
        gla_f, glo_f = np.repeat(g_la, len(g_lo)), np.tile(g_lo, len(g_la))
        d_mat_all = geodesic_distance_km(st_lats[:, None], st_lons[:, None], gla_f[None, :], glo_f[None, :])

        def _wg_v_paths(la_e: float, lo_e: float) -> tuple[np.ndarray, bool]:
            if prop_m != "waveguide" or f_center_hz < 5000.0 or (not has_obs_tw and epoch_utc is None):
                return np.full(len(sts), v_eff_base, dtype=np.float64), False
            if epoch_utc is not None:
                _, w_n = _midpoint_twilight_state(la_e, lo_e, st_lats, st_lons, epoch_utc)
                h_mid = 70.0 + 20.0 * w_n
            else:
                h_mid = np.full(len(sts), 80.0, dtype=np.float64)
            if has_obs_tw:
                for k_s, fc_v in enumerate(obs_tw_fc1):
                    if math.isfinite(fc_v):
                        h_k_tw = float(np.clip(C_KMS / (2.0 * max(1100.0, fc_v)), 55.0, 105.0))
                        h_mid[k_s] = 0.5 * (h_mid[k_s] + h_k_tw) if epoch_utc is not None else h_k_tw
            fc1_mid = C_KMS / (2.0 * np.clip(h_mid, 55.0, 105.0))
            v_k = C_KMS * np.sqrt(np.maximum(0.95, 1.0 - (fc1_mid / float(f_center_hz)) ** 2))
            v_k = np.clip(v_k, 0.975 * C_KMS, 0.997 * C_KMS)
            return v_k, bool(float(np.ptp(v_k)) >= 0.0004 * C_KMS)

        def _solve_cohort_pass(bls_cur: list[dict]) -> dict:
            i_idx = np.array([int(b["i"]) for b in bls_cur], dtype=np.int32)
            j_idx = np.array([int(b["j"]) for b in bls_cur], dtype=np.int32)
            dt_obs = np.array([float(b["dt_s"]) for b in bls_cur], dtype=np.float64)
            w_bl = np.array([min(4.5, math.sqrt(max(1.0, float(b["z_sigma"]) / 5.0))) for b in bls_cur], dtype=np.float64)
            used_st_c = sorted(set(int(x) for x in i_idx) | set(int(x) for x in j_idx))
            is_cl_used = is_clone[used_st_c]
            fit_clone_bias = bool(0 < int(np.sum(is_cl_used)) < len(used_st_c)) and len(bls_cur) >= 6
            clone_diff = is_clone[j_idx] - is_clone[i_idx]

            seeds_top: list[tuple[float, float, float, float]] = []
            for h_c in h_cands:
                p_mat = skywave_slant_path_km(d_mat_all, h_c) if h_c > 0.0 else d_mat_all
                pred_dt = (p_mat[j_idx] - p_mat[i_idx]) / v_eff_base
                r_g = (pred_dt - dt_obs[:, None]) / 0.00030
                cost_g = np.sum(w_bl[:, None] * (np.sqrt(1.0 + r_g * r_g) - 1.0), axis=0)
                ib = int(np.argmin(cost_g))
                seeds_top.append((float(cost_g[ib]), float(gla_f[ib]), float(glo_f[ib]), h_c))
            seeds_top.sort(key=lambda x: x[0])

            # Enable 3D twilight height tilt when skywave spans a real solar terminator across >=8 baselines
            use_twilight_tilt = False
            if prop_m == "skywave" and epoch_utc is not None and len(bls_cur) >= 8 and len(used_st_c) >= 5:
                _, w_seed = _midpoint_twilight_state(seeds_top[0][1], seeds_top[0][2], st_lats[used_st_c], st_lons[used_st_c], epoch_utc)
                if float(np.std(w_seed)) >= 0.14:
                    use_twilight_tilt = True

            h_hi = 1.0 if prop_m in ("groundwave", "waveguide") else 380.0
            sig_s = 0.00022

            def _pred_dt_vec(la_x: float, lo_x: float, h_x: float, dh_tilt: float, b_cl: float) -> tuple[np.ndarray, bool]:
                d_k = geodesic_distance_km(la_x, lo_x, st_lats, st_lons)
                if prop_m == "waveguide":
                    v_k, inh_wg = _wg_v_paths(la_x, lo_x)
                    t_k = d_k / v_k
                    return (t_k[j_idx] - t_k[i_idx]) + b_cl * clone_diff, inh_wg
                if prop_m == "groundwave" or h_x <= 0.0:
                    return (d_k[j_idx] - d_k[i_idx]) / v_eff_base + b_cl * clone_diff, False
                h_vec = np.full(len(sts), h_x, dtype=np.float64) + dh_obs_st
                inh_sw = bool(has_obs_h)
                if use_twilight_tilt and epoch_utc is not None:
                    _, w_n = _midpoint_twilight_state(la_x, lo_x, st_lats, st_lons, epoch_utc)
                    h_vec = h_vec + dh_tilt * w_n
                    inh_sw = True
                h_vec = np.clip(h_vec, 0.0, 420.0)
                p_k = skywave_slant_path_km(d_k, h_vec)
                return (p_k[j_idx] - p_k[i_idx]) / v_eff_base + b_cl * clone_diff, inh_sw

            def _sw_res(x: np.ndarray) -> np.ndarray:
                la_x, lo_x = float(x[0]), float(x[1])
                h_x = 0.0 if prop_m in ("groundwave", "waveguide") else float(x[2])
                idx_p = 3
                dh_t = float(x[idx_p]) if use_twilight_tilt else 0.0
                if use_twilight_tilt:
                    idx_p += 1
                b_cl = float(x[idx_p]) if fit_clone_bias else 0.0
                pred, _ = _pred_dt_vec(la_x, lo_x, h_x, dh_t, b_cl)
                res_v = w_bl * (pred - dt_obs) / sig_s
                if use_twilight_tilt:
                    # Light physical regularization toward modest +40 km night rise to prevent collinear blowup
                    return np.append(res_v, (dh_t - 40.0) / 140.0)
                return res_v

            best_sol = None
            for _, la_s, lo_s, h_s in seeds_top[:3]:
                x0_l = [la_s, lo_s, (0.0 if h_hi <= 1.0 else max(90.0, h_s))]
                lo_l = [-82.0, -360.0, 0.0]
                hi_l = [82.0, 360.0, h_hi]
                if use_twilight_tilt:
                    x0_l.append(45.0)
                    lo_l.append(-25.0)
                    hi_l.append(115.0)
                if fit_clone_bias:
                    x0_l.append(0.0)
                    lo_l.append(-0.008)
                    hi_l.append(0.008)
                s_hub = solve_nls(_sw_res, np.array(x0_l, dtype=np.float64), lo_l, hi_l, soft_scale=1.2, max_nfev=200)
                c_hub = float(np.sum(np.sqrt(1.0 + (s_hub.fun[: len(bls_cur)] / 1.2) ** 2) - 1.0))
                if best_sol is None or c_hub < best_sol[0]:
                    best_sol = (c_hub, s_hub)

            _, win_s = best_sol
            la_f = float(win_s.x[0])
            lo_f = ((float(win_s.x[1]) + 180.0) % 360.0) - 180.0
            h_f = 0.0 if prop_m in ("groundwave", "waveguide") else float(win_s.x[2])
            idx_p = 3
            dh_tilt_f = float(win_s.x[idx_p]) if use_twilight_tilt else 0.0
            if use_twilight_tilt:
                idx_p += 1
            b_cl_f = float(win_s.x[idx_p]) if fit_clone_bias else 0.0

            pred_f, inh_act = _pred_dt_vec(la_f, lo_f, h_f, dh_tilt_f, b_cl_f)
            raw_err_s = pred_f - dt_obs
            med_abs_ms = float(np.median(np.abs(raw_err_s))) * 1000.0
            inl_m = np.abs(raw_err_s) <= max(0.00060, 2.5 * float(np.median(np.abs(raw_err_s))))
            return {
                "win_s": win_s, "la_f": la_f, "lo_f": lo_f, "h_f": h_f, "dh_tilt_f": dh_tilt_f,
                "b_cl_f": b_cl_f, "fit_clone_bias": fit_clone_bias, "raw_err_s": raw_err_s,
                "med_abs_ms": med_abs_ms, "inl_m": inl_m, "i_idx": i_idx, "j_idx": j_idx,
                "used_st": used_st_c, "bls": bls_cur, "inh_act": inh_act, "use_twilight_tilt": use_twilight_tilt,
            }

        fit_res = _solve_cohort_pass(bls)

        # Leave-one-out geometric residual quarantine for spoofed or clock-offset stations
        for _ in range(2):
            used_c = fit_res["used_st"]
            if len(used_c) < 5:
                break
            ii_c, jj_c, err_ms_c = fit_res["i_idx"], fit_res["j_idx"], np.abs(fit_res["raw_err_s"]) * 1000.0
            st_meds: list[tuple[float, int, int]] = []
            for k_u in used_c:
                inc_m = (ii_c == k_u) | (jj_c == k_u)
                deg_k = int(np.sum(inc_m))
                if deg_k >= 2:
                    st_meds.append((float(np.median(err_ms_c[inc_m])), k_u, deg_k))
            if len(st_meds) < 5:
                break
            st_meds.sort(reverse=True)
            cur_med = float(fit_res["med_abs_ms"])
            cur_rms = float(np.sqrt(np.mean(err_ms_c ** 2)))
            if st_meds[0][0] <= 0.35 and cur_med <= 0.14 and cur_rms <= 0.25:
                break
            best_drop = None
            for w_k, k_cand, _ in st_meds[: min(6, len(st_meds))]:
                bls_cand = [b for b in fit_res["bls"] if int(b["i"]) != k_cand and int(b["j"]) != k_cand]
                st_cand = sorted(set(int(b["i"]) for b in bls_cand) | set(int(b["j"]) for b in bls_cand))
                if len(st_cand) < 4 or len(bls_cand) < 4:
                    continue
                cand_fit = _solve_cohort_pass(bls_cand)
                cand_rms = float(np.sqrt(np.mean((np.abs(cand_fit["raw_err_s"]) * 1000.0) ** 2)))
                oth_med = float(np.median([x[0] for x in st_meds if x[1] != k_cand]))
                is_dense_out = (w_k > max(0.45, 3.5 * oth_med)) and (cand_fit["med_abs_ms"] <= 0.65 * cur_med)
                is_loo_collapse = (
                    (cur_rms > 0.28 or cur_med > 0.16)
                    and ((cand_fit["med_abs_ms"] <= 0.55 * cur_med) or (cand_rms <= 0.52 * cur_rms))
                    and (w_k >= max(0.32, 2.5 * cand_fit["med_abs_ms"]))
                )
                if is_dense_out or is_loo_collapse:
                    if best_drop is None or cand_rms < best_drop[0]:
                        best_drop = (cand_rms, w_k, k_cand, cand_fit)
            if best_drop is not None:
                _, worst_ms, k_bad, cand_fit = best_drop
                quarantined_stations.append({
                    "index": k_bad,
                    "host": str(sts[k_bad].get("host", f"rx_{k_bad}")),
                    "claimed_lat_lon": [round(float(st_lats[k_bad]), 4), round(float(st_lons[k_bad]), 4)],
                    "incident_median_err_ms": round(worst_ms, 3),
                    "reason": "GEOMETRIC_TDOA_OUTLIER_SPOOF_OR_CLOCK",
                })
                fit_res = cand_fit
            else:
                break

        win_s, la_f, lo_f, h_f, dh_tilt_f, b_cl_f = fit_res["win_s"], fit_res["la_f"], fit_res["lo_f"], fit_res["h_f"], fit_res["dh_tilt_f"], fit_res["b_cl_f"]
        inl_m, med_abs_ms, used_st, bls = fit_res["inl_m"], fit_res["med_abs_ms"], fit_res["used_st"], fit_res["bls"]

        # Fisher covariance 1-sigma uncertainty ellipse in local (East, North) km
        j_ll = win_s.jac[: len(bls), :2].copy()
        fun_bl = win_s.fun[: len(bls)]
        if np.any(inl_m) and int(np.sum(inl_m)) >= 3:
            j_ll = j_ll[inl_m]
            s2_emp = max(0.25, float(np.mean((fun_bl[inl_m]) ** 2)))
        else:
            s2_emp = max(0.25, float(np.mean(fun_bl ** 2)))
        cov_deg = s2_emp * np.linalg.pinv(j_ll.T @ j_ll, rcond=1e-9)
        scale_lat_km = 111.132
        scale_lon_km = max(10.0, 111.320 * abs(math.cos(math.radians(la_f))))
        m_sc = np.diag([scale_lat_km, scale_lon_km])
        cov_ne_km2 = m_sc @ cov_deg @ m_sc
        eig_v, eig_vec = np.linalg.eigh(cov_ne_km2)
        maj_km = min(2500.0, math.sqrt(max(0.01, float(eig_v[1]))))
        min_km = min(2500.0, math.sqrt(max(0.01, float(eig_v[0]))))
        az_ell = (math.degrees(math.atan2(float(eig_vec[1, 1]), float(eig_vec[0, 1]))) + 360.0) % 180.0

        azs_rx = sorted(float(great_circle_azimuth_deg(la_f, lo_f, st_lats[k], st_lons[k])) for k in used_st)
        gaps = [azs_rx[k + 1] - azs_rx[k] for k in range(len(azs_rx) - 1)] + ([360.0 - azs_rx[-1] + azs_rx[0]] if azs_rx else [360.0])
        az_span_deg = 360.0 - max(gaps)

        reg_name = "VLF_WAVEGUIDE_EMITTER" if prop_m == "waveguide" else ("SKYWAVE_TERRESTRIAL_EMITTER" if h_f >= 45.0 else "SURFACE_TERRESTRIAL_EMITTER")
        out_inv: dict = {
            "mode": "COHERENT_WAVEFRONT_GEOLOCATOR",
            "propagation_model": prop_m,
            "wavefront_regime": reg_name,
            "method_used": corr_obj.get("method_used"),
            "bandpass_hz": corr_obj.get("bandpass_hz"),
            "stations_used": len(used_st),
            "vetted_baselines": len(bls),
            "inlier_baselines": int(np.sum(inl_m)),
            "closure_rms_ms": corr_obj.get("closure_rms_ms"),
            "origin_lat_deg": round(la_f, 4),
            "origin_lon_deg": round(lo_f, 4),
            "ionosphere_virtual_height_km": round(h_f, 1),
            "inhomogeneous_ionosphere_active": bool(fit_res["inh_act"]),
            "ionosphere_night_tilt_km": (round(dh_tilt_f, 1) if fit_res["use_twilight_tilt"] else 0.0),
            "clone_delay_bias_ms": (round(b_cl_f * 1000.0, 3) if fit_res["fit_clone_bias"] else 0.0),
            "median_abs_residual_ms": round(med_abs_ms, 3),
            "azimuth_span_deg": round(az_span_deg, 1),
            "quarantined_stations": quarantined_stations,
            "uncertainty_ellipse_1sigma_km": {
                "semi_major_km": round(maj_km, 1),
                "semi_minor_km": round(min_km, 1),
                "azimuth_deg": round(az_ell, 1),
            },
        }
        if prop_m == "waveguide":
            v_fin, _ = _wg_v_paths(la_f, lo_f)
            v_u = v_fin[used_st] / C_KMS
            out_inv["waveguide_v_eff_range_c"] = [round(float(np.min(v_u)), 5), round(float(np.max(v_u)), 5)]
        return out_inv

    i_idx = np.array([int(b["i"]) for b in bls], dtype=np.int32)
    j_idx = np.array([int(b["j"]) for b in bls], dtype=np.int32)
    dt_obs = np.array([float(b["dt_s"]) for b in bls], dtype=np.float64)

    # 3D line-of-sight / space / plane-wave ECEF solver
    r_st = np.array([wgs84_ecef(float(la), float(lo)) for la, lo in zip(st_lats, st_lons)], dtype=np.float64)
    b_vecs = r_st[j_idx] - r_st[i_idx]
    s_lst = np.linalg.lstsq(-b_vecs / C_MPS, dt_obs, rcond=None)[0]
    s_init = s_lst / max(1e-9, float(np.linalg.norm(s_lst)))
    dec_0, lon_0_s = math.asin(float(np.clip(s_init[2], -1.0, 1.0))), math.atan2(float(s_init[1]), float(s_init[0]))
    sol_pw = solve_nls(lambda ang: (-(b_vecs @ unit_sphere_vec(math.degrees(float(ang[0])), math.degrees(float(ang[1])))) / C_MPS) - dt_obs, np.array([dec_0, lon_0_s]), [-0.5 * math.pi, -2.0 * math.pi], [0.5 * math.pi, 2.0 * math.pi])
    rms_pw_us = float(np.sqrt(np.mean(sol_pw.fun ** 2))) * 1e6
    lats_g, lons_g = np.linspace(-78.0, 78.0, 53), np.linspace(-180.0, 177.0, 120)
    dists_k = np.linalg.norm(r_st[:, None, :] - wgs84_surface_grid_ecef(lats_g, lons_g)[None, :, :], axis=2)
    ss_surf = np.sum((((dists_k[j_idx] - dists_k[i_idx]) / C_MPS) - dt_obs[:, None]) ** 2, axis=0)
    bg_i = int(np.argmin(ss_surf))
    la_0, lo_0 = float(lats_g[bg_i // len(lons_g)]), float(lons_g[bg_i % len(lons_g)])
    sol_s = solve_nls(lambda x: ((np.linalg.norm(r_st - wgs84_ecef(float(x[0]), float(x[1]), 0.0)[None, :], axis=1)[j_idx] - np.linalg.norm(r_st - wgs84_ecef(float(x[0]), float(x[1]), 0.0)[None, :], axis=1)[i_idx]) / C_MPS) - dt_obs, np.array([la_0, lo_0]), [-85.0, -360.0], [85.0, 360.0])
    rms_s_us = float(np.sqrt(np.mean(sol_s.fun ** 2))) * 1e6
    return {
        "mode": "COHERENT_WAVEFRONT_GEOLOCATOR",
        "propagation_model": "space",
        "wavefront_regime": ("EXTRASOLAR_PLANE_WAVE" if rms_pw_us < 0.85 * rms_s_us else "TERRESTRIAL_EMITTER"),
        "origin_lat_deg": round(float(sol_s.x[0]), 4),
        "origin_lon_deg": round(((float(sol_s.x[1]) + 180.0) % 360.0) - 180.0, 4),
        "curved_wave_rms_us": round(rms_s_us, 2),
        "plane_wave_rms_us": round(rms_pw_us, 2),
    }


def solve_array(args: argparse.Namespace) -> dict:
    """Invert multi-station skywave or 3D TDOA wavefronts, HBT parallax, 6-DOF FDOA maneuvers, or zero-anchor Radio SLAM."""
    if getattr(args, "nodes", None):
        return solve_zero_anchor_slam(args)

    if getattr(args, "delays", None):
        corr_in = json.loads(pathlib.Path(args.delays).read_text(encoding="utf-8-sig"))
        f_in = float(args.freq_mhz) * 1.0e6 if getattr(args, "freq_mhz", None) else float(corr_in.get("center_freq_hz", 14_074_000.0))
        return invert_tdoa_wavefront(corr_in, f_center_hz=f_in, propagation=str(getattr(args, "propagation", "auto")))

    f_def_hz = (float(args.freq_mhz) * 1.0e6) if getattr(args, "freq_mhz", None) else 14_074_000.0
    if getattr(args, "satnogs_obs", None) and not (getattr(args, "cohort", None) or getattr(args, "stations", None) or getattr(args, "stations_file", None) or getattr(args, "auto_global", False)):
        return {"satnogs_observations": fetch_satnogs_observations([int(x) for x in args.satnogs_obs])}

    def_fs = float(getattr(args, "rate_hz", 48_000))
    stations, f_eff_hz = load_cohort_records(args, default_freq_hz=f_def_hz, default_rate_hz=def_fs)
    if len(stations) < 3:
        raise SystemExit("array requires at least 3 stations for wavefront parallax or 6-DOF state inversion (or 4 --nodes for SLAM)")

    prop_arg = str(getattr(args, "propagation", "auto"))
    bp_arg = tuple(float(x) for x in args.bandpass_hz) if getattr(args, "bandpass_hz", None) else None
    nt_arg = tuple(float(x) for x in args.notch_hz) if getattr(args, "notch_hz", None) else None
    meth_arg = str(getattr(args, "method", "auto"))

    if all("iq" in st for st in stations) and (
        getattr(args, "all_signals", False)
        or bp_arg is not None
        or getattr(args, "cohort", None) is not None
        or prop_arg != "auto"
        or meth_arg != "auto"
        or (0.0 < f_eff_hz <= 32_000_000.0)
    ):
        if getattr(args, "all_signals", False):
            insp = inspect_passband(stations, f_center_hz=f_eff_hz, min_snr_db=float(getattr(args, "min_snr_db", 6.0)))
            solved_sigs = []
            for sig in insp["signals"]:
                if not sig["tdoa_viable"]:
                    continue
                bp_s = (float(sig["bandpass_hz"][0]), float(sig["bandpass_hz"][1]))
                c_obj = correlate_cohort(stations, bandpass_hz=bp_s, method=meth_arg, min_snr_db=float(getattr(args, "min_snr_db", 5.5)), min_z=float(getattr(args, "min_z", 5.0)))
                if int(c_obj["vetted_baselines"]) >= 4:
                    inv_s = invert_tdoa_wavefront(c_obj, f_center_hz=float(sig["freq_khz"]) * 1000.0, propagation=prop_arg)
                    solved_sigs.append({**sig, "geolocation": inv_s})
            return {
                "mode": "MULTI_SIGNAL_PASSBAND_GEOLOCATOR",
                "center_freq_hz": f_eff_hz,
                "signals_detected": insp["signals_detected"],
                "signals_geolocated": len(solved_sigs),
                "results": solved_sigs,
            }
        c_single = correlate_cohort(
            stations,
            bandpass_hz=bp_arg,  # type: ignore[arg-type]
            notch_hz=nt_arg,     # type: ignore[arg-type]
            method=meth_arg,
            min_snr_db=float(getattr(args, "min_snr_db", 5.5)),
            min_z=float(getattr(args, "min_z", 5.0)),
            env_lp_hz=float(getattr(args, "env_lp_hz", 0.0)),
        )
        return invert_tdoa_wavefront(c_single, f_center_hz=f_eff_hz, propagation=prop_arg)

    r_st = np.array([wgs84_ecef(st["lat"], st["lon"]) for st in stations], dtype=np.float64)

    if all("t_track" in st for st in stations):
        t0_c = max(float(st["t_track"][0]) for st in stations)
        t1_c = min(float(st["t_track"][-1]) for st in stations)
        t_mid = 0.5 * (t0_c + t1_c)
        f_nom_a = float(args.freq_mhz) * 1e6 if getattr(args, "freq_mhz", None) else float(stations[0]["f_nom"])

        st_eci = []
        for k, st in enumerate(stations):
            tau = st["t_track"] - t_mid
            th = OMEGA_EARTH * tau
            ct, st_a = np.cos(th), np.sin(th)
            rk0 = r_st[k]
            rx, ry = rk0[0] * ct - rk0[1] * st_a, rk0[0] * st_a + rk0[1] * ct
            st_eci.append((tau, st["f_track"], np.stack([rx, ry, np.full_like(tau, rk0[2])], axis=1), np.stack([-OMEGA_EARTH * ry, OMEGA_EARTH * rx, np.zeros_like(tau)], axis=1)))

        lat_mean, lon_mean = float(np.mean([st["lat"] for st in stations])), float(np.mean([st["lon"] for st in stations]))
        u_up = wgs84_ecef(lat_mean, lon_mean)
        u_up /= np.linalg.norm(u_up)
        u_east = np.array([-math.sin(math.radians(lon_mean)), math.cos(math.radians(lon_mean)), 0.0])
        u_north = np.cross(u_up, u_east)

        def _fdoa_res(x: np.ndarray, with_burn: bool) -> np.ndarray:
            r0, v0 = x[0:3] * 1000.0, x[3:6] * 1000.0
            dv_burn = x[6:9] if with_burn else np.zeros(3)
            rmag = max(float(np.linalg.norm(r0)), WGS84_A + 100e3)
            z2_r2 = (r0[2] / rmag) ** 2
            j2_fac = 1.5 * WGS84_J2 * ((WGS84_A / rmag) ** 2)
            g_grav = -(GM_EARTH / (rmag ** 3)) * np.array([r0[0] * (1.0 + j2_fac * (1.0 - 5.0 * z2_r2)), r0[1] * (1.0 + j2_fac * (1.0 - 5.0 * z2_r2)), r0[2] * (1.0 + j2_fac * (3.0 - 5.0 * z2_r2))])
            j_grav = -(GM_EARTH / (rmag ** 3)) * (v0 - 3.0 * (float(np.dot(r0, v0)) / (rmag * rmag)) * r0)
            chunks = []
            for tau, fk, r_obs, v_obs in st_eci:
                t_col = tau[:, None]
                r_sat = r0[None, :] + v0[None, :] * t_col + 0.5 * g_grav[None, :] * (t_col ** 2) + (1.0 / 6.0) * j_grav[None, :] * (t_col ** 3)
                v_sat = v0[None, :] + g_grav[None, :] * t_col + 0.5 * j_grav[None, :] * (t_col ** 2)
                if with_burn:
                    w_v = 0.5 * (1.0 + np.tanh(t_col / 4.0))
                    w_r = 0.5 * (t_col + 4.0 * np.log(np.cosh(np.clip(t_col / 4.0, -20.0, 20.0))))
                    r_sat = r_sat + w_r * dv_burn[None, :]
                    v_sat = v_sat + w_v * dv_burn[None, :]
                dr, dv = r_sat - r_obs, v_sat - v_obs
                rdot = np.sum(dr * dv, axis=1) / (np.linalg.norm(dr, axis=1) + 1e-6)
                d = f_nom_a * (1.0 - rdot / C_MPS) - fk
                chunks.append(d - np.mean(d))
            return np.concatenate(chunks)

        best_bal = None
        for h_s in (550.0, 800.0):
            r_seed_km = ((WGS84_A + h_s * 1000.0) * u_up) / 1000.0
            v_mag_kms = math.sqrt(GM_EARTH / (WGS84_A + h_s * 1000.0)) / 1000.0
            for az_v in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                v_seed_kms = v_mag_kms * (math.cos(az_v) * u_north + math.sin(az_v) * u_east)
                sol_b = solve_nls(lambda p: _fdoa_res(p, False), np.concatenate([r_seed_km, v_seed_kms]), [-45000.0] * 3 + [-12.0] * 3, [45000.0] * 3 + [12.0] * 3, max_nfev=120)
                rms_b = float(np.sqrt(np.mean(sol_b.fun ** 2)))
                if best_bal is None or rms_b < best_bal[0]:
                    best_bal = (rms_b, sol_b.x)

        rms_bal, x_bal = best_bal
        sol_th = solve_nls(lambda p: _fdoa_res(p, True), np.concatenate([x_bal, np.zeros(3)]), [-45000.0] * 3 + [-12.0] * 3 + [-250.0] * 3, [45000.0] * 3 + [12.0] * 3 + [250.0] * 3, max_nfev=140)
        rms_th = float(np.sqrt(np.mean(sol_th.fun ** 2)))
        dv_mag = float(np.linalg.norm(sol_th.x[6:9]))
        maneuver = bool((rms_th < 0.60 * rms_bal) and (dv_mag >= 0.4))
        x_win = sol_th.x if maneuver else x_bal
        r_fit_m, v_fit_kms = x_win[0:3] * 1000.0, x_win[3:6]
        sub_lon = math.degrees(math.atan2(float(r_fit_m[1]), float(r_fit_m[0])))
        sub_lat = math.degrees(math.atan2(float(r_fit_m[2]), (1.0 - WGS84_E2) * math.hypot(float(r_fit_m[0]), float(r_fit_m[1]))))
        alt_km = (float(np.linalg.norm(r_fit_m)) - local_earth_radius_m(sub_lat)) / 1000.0
        return {
            "mode": "MULTI_STATION_6DOF_FDOA",
            "stations_used": len(stations),
            "epoch_mid_utc": round(t_mid, 3),
            "position_ecef_km": [round(float(v), 3) for v in x_win[0:3]],
            "velocity_kms": [round(float(v), 4) for v in v_fit_kms],
            "subsat_lat_deg": round(sub_lat, 3),
            "subsat_lon_deg": round(sub_lon, 3),
            "altitude_km": round(alt_km, 2),
            "speed_kms": round(float(np.linalg.norm(v_fit_kms)), 4),
            "ballistic_rms_hz": round(rms_bal, 2),
            "thrust_model_rms_hz": round(rms_th, 2),
            "maneuver_detected": maneuver,
            "estimated_delta_v_mps": (round(dv_mag, 3) if maneuver else 0.0),
        }

    fs_common = min(float(st["rate_hz"]) for st in stations)
    t0_ref = float(stations[0].get("t0", 1_704_320_000.0))
    envs = []
    for st in stations:
        if "env" in st:
            ev = st["env"].astype(np.float64)
            ev = (ev - float(np.mean(ev))) / (float(np.std(ev)) + 1e-12)
        else:
            ev, _ = decimate_power_envelope(st["iq"], float(st["rate_hz"]), fs_common)
        envs.append(ev)
    n_min = min(len(e) for e in envs)
    envs = [e[:n_min] for e in envs]
    n_fft_c = 1 << int(math.ceil(math.log2(2 * n_min)))
    f_envs = [np.fft.rfft(e, n=n_fft_c) for e in envs]

    max_base_m = max(float(np.linalg.norm(r_st[i] - r_st[j])) for i in range(len(stations)) for j in range(i + 1, len(stations)))
    max_lag_samp = min(n_min // 2 - 2, int(math.ceil((max_base_m / C_MPS + 0.008) * fs_common)) + 4)
    pairs = [(i, j, *hbt_cross_correlate_delay(f_envs[i], f_envs[j], n_min, n_fft_c, max_lag_samp, fs_common)) for i in range(len(stations)) for j in range(i + 1, len(stations))]
    dt_obs = np.array([p[2] for p in pairs], dtype=np.float64)
    b_vecs = np.array([r_st[j] - r_st[i] for i, j, _, _ in pairs], dtype=np.float64)
    min_snr_z = min(p[3] for p in pairs)

    s_lst = np.linalg.lstsq(-b_vecs / C_MPS, dt_obs, rcond=None)[0]
    s_init = s_lst / max(1e-9, float(np.linalg.norm(s_lst)))
    dec_0, lon_0_s = math.asin(float(np.clip(s_init[2], -1.0, 1.0))), math.atan2(float(s_init[1]), float(s_init[0]))

    def _pw_res(ang: np.ndarray) -> np.ndarray:
        dc, ln = float(ang[0]), float(ang[1])
        sh = np.array([math.cos(dc) * math.cos(ln), math.cos(dc) * math.sin(ln), math.sin(dc)])
        return (-(b_vecs @ sh) / C_MPS) - dt_obs

    sol_pw = solve_nls(_pw_res, np.array([dec_0, lon_0_s]), [-0.5 * math.pi, -2.0 * math.pi], [0.5 * math.pi, 2.0 * math.pi])
    rms_plane_us = float(np.sqrt(np.mean(sol_pw.fun ** 2))) * 1e6
    dec_ece, lon_ece = float(sol_pw.x[0]), float(sol_pw.x[1])
    gmst_deg_a = math.degrees(float(j2000_solar_gmst(t0_ref)[0])) % 360.0
    ra_j2000, dec_j2000 = (gmst_deg_a + math.degrees(lon_ece)) % 360.0, math.degrees(dec_ece)

    lats_g, lons_g = np.linspace(-78.0, 78.0, 53), np.linspace(-180.0, 177.0, 120)
    pts_surf = wgs84_surface_grid_ecef(lats_g, lons_g)
    dists_k = np.linalg.norm(r_st[:, None, :] - pts_surf[None, :, :], axis=2)
    ss_surf = sum((((dists_k[j] - dists_k[i]) / C_MPS) - dt_ij) ** 2 for i, j, dt_ij, _ in pairs)
    best_g = int(np.argmin(ss_surf))
    lat_s0, lon_s0 = float(lats_g[best_g // len(lons_g)]), float(lons_g[best_g % len(lons_g)])

    def _curv_res(lat_d: float, lon_d: float, alt_m: float) -> np.ndarray:
        dk = np.linalg.norm(r_st - wgs84_ecef(lat_d, lon_d, alt_m)[None, :], axis=1)
        return np.array([(dk[j] - dk[i]) / C_MPS - dt_ij for i, j, dt_ij, _ in pairs])

    sol_surf = solve_nls(lambda x: _curv_res(float(x[0]), float(x[1]), 0.0), np.array([lat_s0, lon_s0]), [-85.0, -360.0], [85.0, 360.0], max_nfev=90)
    rms_surf_us = float(np.sqrt(np.mean(sol_surf.fun ** 2))) * 1e6
    best_3d = (rms_surf_us, float(sol_surf.x[0]), ((float(sol_surf.x[1]) + 180.0) % 360.0) - 180.0, 0.0)
    for log10_h in (2.8, 4.55, 5.58):
        s3 = solve_nls(
            lambda x: _curv_res(float(x[0]), float(x[1]), (10.0 ** float(x[2])) * 1000.0),
            np.array([dec_j2000 if abs(dec_j2000) < 80 else 0.0, math.degrees(lon_ece), log10_h]),
            [-85.0, -360.0, 0.5], [85.0, 360.0, 6.2], max_nfev=90,
        )
        r3_us = float(np.sqrt(np.mean(s3.fun ** 2))) * 1e6
        if r3_us < best_3d[0]:
            best_3d = (r3_us, float(s3.x[0]), ((float(s3.x[1]) + 180.0) % 360.0) - 180.0, 10.0 ** float(s3.x[2]))

    rms_curv_us, lat_c, lon_c, alt_c_km = best_3d
    if rms_plane_us <= max(1.25 * rms_curv_us, 0.45e6 / fs_common) or alt_c_km > 800_000.0:
        return {
            "mode": "HBT_INTENSITY_INTERFEROMETER",
            "wavefront_regime": "EXTRASOLAR_PLANE_WAVE",
            "stations_used": len(stations),
            "min_coincidence_sigma": round(min_snr_z, 2),
            "ra_j2000_deg": round(ra_j2000, 3),
            "dec_j2000_deg": round(dec_j2000, 3),
            "plane_wave_rms_us": round(rms_plane_us, 2),
            "curved_wave_rms_us": round(rms_curv_us, 2),
        }

    if rms_surf_us <= max(1.20 * rms_curv_us, 0.45e6 / fs_common) or alt_c_km <= 25.0:
        reg_lbl = "TERRESTRIAL_EMITTER"
        lat_c, lon_c, alt_c_km, rms_curv_us = float(sol_surf.x[0]), ((float(sol_surf.x[1]) + 180.0) % 360.0) - 180.0, 0.0, rms_surf_us
    elif alt_c_km <= 25_000.0:
        reg_lbl = "LEO_OR_MEO_SPACECRAFT"
    elif alt_c_km <= 50_000.0:
        reg_lbl = "GEOSTATIONARY_BELT"
    else:
        reg_lbl = "CISLUNAR_SPACE"
    return {
        "mode": "HBT_INTENSITY_INTERFEROMETER",
        "wavefront_regime": reg_lbl,
        "stations_used": len(stations),
        "min_coincidence_sigma": round(min_snr_z, 2),
        "origin_lat_deg": round(lat_c, 3),
        "origin_lon_deg": round(lon_c, 3),
        "origin_alt_km": round(alt_c_km, 2),
        "curved_wave_rms_us": round(rms_curv_us, 2),
        "plane_wave_rms_us": round(rms_plane_us, 2),
    }


def solve_sense(args: argparse.Namespace) -> dict:
    """Run passive Earth-system and power-grid sensing across Bragg ocean, solar flare, shock, tectonic, sprite, and AC grid modes."""
    mode = str(getattr(args, "mode", "auto") or "auto").strip().lower()
    def_fs = float(getattr(args, "rate_hz", 48_000))
    max_par = int(getattr(args, "max_parallel", 28))

    if mode == "auto":
        if getattr(args, "paths", None):
            mode = "sprites"
        elif getattr(args, "iq_file", None):
            mode = "bragg"
        elif getattr(args, "flare_stations", None):
            mode = "flare"
        elif getattr(args, "shock_stations", None):
            mode = "shock"
        elif getattr(args, "auto_global", False):
            mode = "grid"
        else:
            raise SystemExit("sense requires --mode {bragg,flare,shock,tectonic,sprites,grid} (or unambiguous --iq-file / --paths)")

    if mode == "flare":
        f_specs = list(getattr(args, "flare_stations", None) or []) or resolve_station_specs(args, default_freq_hz=(float(args.freq_mhz) * 1e6 if getattr(args, "freq_mhz", None) else 14.0e6), default_seconds=60.0)
        if len(f_specs) < 4:
            raise SystemExit("sense --mode flare requires at least 4 station shortwave power series or IQ/URI streams")
        default_fm = float(args.freq_mhz) if getattr(args, "freq_mhz", None) else 14.0

        def _load_fl(sp: str) -> dict:
            parts = sp.split(",")
            sla, slo = float(parts[0]), float(parts[1])
            if len(parts) >= 4 and not parts[2].strip().endswith((".json", ".wav", ".iq", ".cf32")):
                fm_in, src_fl = float(parts[2]), ",".join(parts[3:]).strip()
            else:
                fm_in, src_fl = default_fm, ",".join(parts[2:]).strip()
            if (not src_fl.startswith(("kiwi://", "spyserver://", "http://", "https://"))) and pathlib.Path(src_fl).suffix.lower() == ".json":
                d_fl = json.loads(pathlib.Path(src_fl).read_text(encoding="utf-8-sig"))
                return {"lat": sla, "lon": slo, "fm": float(d_fl.get("f_mhz", fm_in)), "ts": np.array([float(x["t"]) for x in d_fl["samples"]], dtype=np.float64), "pwr": np.array([float(x["floor_db"]) for x in d_fl["samples"]], dtype=np.float64)}
            iq_fl, fs_fl, t0_fl, uri_mhz = load_iq_source(src_fl, default_rate_hz=def_fs)
            fm = float(uri_mhz) if uri_mhz is not None else fm_in
            blk = max(64, int(round(fs_fl)))
            n_b = len(iq_fl) // blk
            if n_b < 8:
                blk = max(16, len(iq_fl) // 16)
                n_b = len(iq_fl) // blk
            pwr = 10.0 * np.log10(np.mean((np.abs(iq_fl[: n_b * blk]) ** 2).reshape(n_b, blk), axis=1) + 1e-18)
            ts = t0_fl + (np.arange(n_b, dtype=np.float64) + 0.5) * (blk / fs_fl)
            return {"lat": sla, "lon": slo, "fm": fm, "ts": ts, "pwr": pwr}

        loaded_fl = load_station_cohort(f_specs, _load_fl, max_parallel=max_par)
        if len(loaded_fl) < 4:
            raise SystemExit("sense --mode flare requires at least 4 reachable stations")
        fl_obs, t_drops = [], []
        for item in loaded_fl:
            sla, slo, fm, ts, pwr = item["lat"], item["lon"], item["fm"], item["ts"], item["pwr"]
            w_h = max(2, min(8, len(pwr) // 8))
            cs = np.pad(np.cumsum(pwr), (1, 0))
            drops = (cs[w_h : len(cs) - w_h] - cs[: len(cs) - 2 * w_h] - (cs[2 * w_h :] - cs[w_h : len(cs) - w_h])) / float(w_h)
            i_pk = int(np.argmax(drops))
            drop_db = max(0.0, float(drops[i_pk]))
            if drop_db >= 1.5:
                dt_step = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
                t_drops.append(float(ts[w_h + i_pk]) + refined_subbin_delta(drops, i_pk) * dt_step)
            fl_obs.append((sla, slo, fm, ts, pwr))

        t_onset = float(np.median(t_drops)) if t_drops else float(fl_obs[0][3][len(fl_obs[0][3]) // 2])
        d10_meas, u_sts, decay_taus = [], [], []
        for sla, slo, fm, ts, pwr in fl_obs:
            dt_med = float(np.median(np.diff(ts))) if len(ts) > 1 else 10.0
            pre_m = (ts >= t_onset - max(60.0, 40.0 * dt_med)) & (ts < t_onset - 1.5 * dt_med)
            post_m = (ts >= t_onset) & (ts <= t_onset + max(30.0, 25.0 * dt_med))
            base_fl = float(np.median(pwr[pre_m])) if np.any(pre_m) else float(np.percentile(pwr, 85))
            drop_k = max(0.0, base_fl - float(np.min(pwr[post_m]))) if np.any(post_m) else 0.0
            d10_meas.append(drop_k * ((fm / 10.0) ** 2))
            if drop_k >= 2.0:
                tail_m = ts >= t_onset
                t_tl, y_tl = ts[tail_m] - t_onset, np.maximum(0.0, base_fl - pwr[tail_m])
                if len(t_tl) >= 5:
                    i_pk_t = int(np.argmax(y_tl))
                    t_fit, y_fit = t_tl[i_pk_t:] - t_tl[i_pk_t], y_tl[i_pk_t:]
                    if len(t_fit) >= 4 and float(y_fit[0]) >= 1.5:
                        s_dc = solve_nls(lambda q: q[0] * np.exp(-t_fit / q[1]) - y_fit, np.array([float(y_fit[0]), max(10.0, 0.5 * float(t_fit[-1]))]), [0.1, 1.0], [200.0, 7200.0], max_nfev=60)
                        decay_taus.append(float(s_dc.x[1]))
            u_sts.append(unit_sphere_vec(sla, slo))
        d10_arr, u_mat = np.array(d10_meas, dtype=np.float64), np.array(u_sts, dtype=np.float64)

        decs_g = np.radians(np.linspace(-24.0, 24.0, 37))[:, None]
        lons_g = np.radians(np.linspace(-180.0, 175.0, 72))[None, :]
        s_grid = np.stack([(np.cos(decs_g) * np.cos(lons_g)).ravel(), (np.cos(decs_g) * np.sin(lons_g)).ravel(), np.broadcast_to(np.sin(decs_g), (37, 72)).ravel()], axis=0)
        cz_mat = np.maximum(0.0, u_mat @ s_grid) ** 0.75
        cz_norm2 = np.sum(cz_mat * cz_mat, axis=0)
        a10_grid = np.where(cz_norm2 > 1e-6, np.maximum(0.0, (d10_arr @ cz_mat) / np.maximum(1e-9, cz_norm2)), 0.0)
        ss_grid = np.where(cz_norm2 > 1e-6, np.sum((d10_arr[:, None] - a10_grid[None, :] * cz_mat) ** 2, axis=0), 1e18)
        ib_fl = int(np.argmin(ss_grid))
        dec_init = float(np.linspace(-24.0, 24.0, 37)[ib_fl // 72])
        lon_init_f = float(np.linspace(-180.0, 175.0, 72)[ib_fl % 72])

        def _fl_res(p: np.ndarray) -> np.ndarray:
            dr, lnr, a10 = math.radians(float(p[0])), math.radians(float(p[1])), float(p[2])
            sv = np.array([math.cos(dr) * math.cos(lnr), math.cos(dr) * math.sin(lnr), math.sin(dr)])
            return a10 * (np.maximum(0.0, u_mat @ sv) ** 0.75) - d10_arr

        sol_fl = solve_nls(_fl_res, np.array([dec_init, lon_init_f, float(a10_grid[ib_fl])]), [-30.0, -360.0, 0.0], [30.0, 360.0, 150.0])
        sub_lat_f = float(sol_fl.x[0])
        sub_lon_f = ((float(sol_fl.x[1]) + 180.0) % 360.0) - 180.0
        a10_peak = float(sol_fl.x[2])
        goes_wm2 = (a10_peak / 11500.0) ** 2
        g_cls = f"X{goes_wm2 / 1e-4:.1f}" if goes_wm2 >= 1e-4 else (f"M{goes_wm2 / 1e-5:.1f}" if goes_wm2 >= 1e-5 else f"C{max(0.1, goes_wm2 / 1e-6):.1f}")
        gmst_f, ra_sf, s_decf, *_ = j2000_solar_gmst(t_onset)
        eph_lat = math.degrees(math.asin(float(np.clip(s_decf, -1.0, 1.0))))
        eph_lon = ((math.degrees(float(ra_sf) - float(gmst_f)) + 180.0) % 360.0) - 180.0
        return {
            "mode": "SOLAR_XRAY_FLARE_SWF",
            "stations_used": len(fl_obs),
            "flare_onset_utc": round(t_onset, 2),
            "subsolar_lat_deg": round(sub_lat_f, 2),
            "subsolar_lon_deg": round(sub_lon_f, 2),
            "ephemeris_sun_offset_km": round(geodesic_distance_km(sub_lat_f, sub_lon_f, eph_lat, eph_lon), 1),
            "peak_10mhz_absorption_db": round(a10_peak, 2),
            "flare_decay_tau_seconds": round(float(np.median(decay_taus)) if decay_taus else 0.0, 1),
            "estimated_goes_flux_wm2": float(f"{goes_wm2:.3e}"),
            "estimated_goes_class": g_cls,
        }

    if mode == "shock":
        specs = list(getattr(args, "shock_stations", None) or []) or resolve_station_specs(args, default_freq_hz=15.0e6, default_seconds=120.0)
        if len(specs) < 3:
            raise SystemExit("sense --mode shock requires at least 3 station carrier tracks or IQ/URI streams")
        sts_sh = load_station_cohort(specs, lambda s: _load_uncontrolled_station(s, default_rate_hz=def_fs), max_parallel=max_par)
        if len(sts_sh) < 3:
            raise SystemExit("sense --mode shock requires at least 3 reachable stations")
        obs_arr: list[tuple[float, float, float]] = []
        for st in sts_sh:
            if "t_track" in st:
                tk, fk = st["t_track"], st["f_track"]
            else:
                fs_sh = float(st["rate_hz"])
                blk_s = max(256, int(round(fs_sh)))
                tk, fk = extract_iq_carrier_track(st["iq"], fs_sh, float(st.get("t0", 0.0)), step_s=blk_s / fs_sh, nfft=blk_s, min_snr_db=-100.0, zero_dc_halfwidth=0)
            dt_s = float(np.median(np.diff(tk))) if len(tk) > 1 else 1.0
            df_det = fk - np.polyval(np.polyfit(tk - tk[0], fk, 1), tk - tk[0])
            hw = max(3, int(round(35.0 / max(0.1, dt_s))))
            u_k = np.linspace(-2.5, 2.5, 2 * hw + 1)
            kern = -u_k * np.exp(-0.5 * u_k * u_k)
            kern /= np.linalg.norm(kern)
            mf = np.abs(np.convolve(df_det, kern[::-1], mode="same"))
            i_pk = int(np.argmax(mf))
            obs_arr.append((st["lat"], st["lon"], float(tk[i_pk]) + refined_subbin_delta(mf, i_pk) * dt_s))

        ep_la, ep_lo, orig_utc, v_kms, rms_agw = triangulate_spherical_wavefront(
            obs_arr, h_km=250.0, v_bounds_kms=(0.22, 1.15), v_seed_kms=0.55, dt_seed_s=-900.0, dt_bounds_s=(-14400.0, 0.0), soft_scale=5.0, lat_bound_deg=85.0
        )
        return {
            "mode": "IONOSPHERIC_NWAVE_SHOCKWAVE",
            "stations_used": len(obs_arr),
            "epicenter_lat_deg": round(ep_la, 3),
            "epicenter_lon_deg": round(ep_lo, 3),
            "origin_utc": round(orig_utc, 2),
            "propagation_speed_mps": round(v_kms * 1000.0, 1),
            "arrival_rms_seconds": round(rms_agw, 3),
        }

    if mode == "tectonic":
        st_specs = resolve_station_specs(args, default_freq_hz=15.0e6)
        if len(st_specs) < 6:
            raise SystemExit("sense --mode tectonic requires at least 6 stations to separate localized crustal anomalies from global solar storms")
        st_meta = []
        epoch_map: dict[int, list[tuple[int, float]]] = {}
        for idx_k, sp in enumerate(st_specs):
            parts = sp.split(",", 2)
            sla, slo, p_js = float(parts[0]), float(parts[1]), pathlib.Path(parts[2].strip())
            st_meta.append((sla, slo))
            d_j = json.loads(p_js.read_text(encoding="utf-8-sig"))
            for ep in d_j.get("epochs", d_j.get("ionosphere_epochs", [])):
                tu = int(round(float(ep["utc"]) / 300.0) * 300)
                if "muf_mhz" in ep:
                    m_obs = float(ep["muf_mhz"])
                else:
                    bs = clean_monotone_hf_bands(ep)
                    ops = [f for f, ex in bs if ex >= 2.2]
                    cls = [f for f, ex in bs if ex < 2.2 and (not ops or f > max(ops))]
                    if not (ops and cls):
                        continue
                    m_obs = 0.5 * (max(ops) + min(cls))
                epoch_map.setdefault(tu, []).append((idx_k, m_obs))

        n_st = len(st_meta)
        lats_st = np.array([x[0] for x in st_meta], dtype=np.float64)
        lons_st = np.array([x[1] for x in st_meta], dtype=np.float64)
        d_st_km = geodesic_distance_km(lats_st[:, None], lons_st[:, None], lats_st[None, :], lons_st[None, :])

        res_per_st: list[list[tuple[float, float]]] = [[] for _ in range(n_st)]
        s_globals = []
        for tu in sorted(epoch_map):
            obs_t = epoch_map[tu]
            if len(obs_t) < 5:
                continue
            k_idx = np.array([k for k, _ in obs_t], dtype=np.int32)
            m_chap = chapman_muf_points(float(tu), lats_st[k_idx], lons_st[k_idx])
            m_meas = np.array([v for _, v in obs_t], dtype=np.float64)
            denom = m_chap - 9.5
            valid_s = np.abs(denom) >= 2.0
            s_est = float(np.clip(float(np.median((m_meas[valid_s] - 9.5) / denom[valid_s])) if np.any(valid_s) else 1.0, 0.5, 2.2))
            s_globals.append(s_est)
            r_vec = m_meas - (9.5 + s_est * denom)
            idx_map = {int(k): pos for pos, (k, _) in enumerate(obs_t)}
            for pos, (k, _) in enumerate(obs_t):
                rv = float(r_vec[pos])
                nbrs = [float(r_vec[idx_map[j]]) for j in range(n_st) if j != k and j in idx_map and d_st_km[k, j] <= 900.0]
                if abs(rv) > 2.0 and nbrs and max(abs(x) for x in nbrs) < 0.6:
                    continue
                res_per_st[k].append((float(tu), rv))

        mean_res = np.array([float(np.mean([rv for _, rv in v])) if v else 0.0 for v in res_per_st], dtype=np.float64)
        intra_sems = [float(np.std([rv for _, rv in v])) / math.sqrt(len(v)) for v in res_per_st if len(v) >= 2]
        sem_floor = max(0.08, float(np.median(intra_sems)) if intra_sems else 0.18)

        g_lats = np.linspace(float(np.min(lats_st)) - 3.0, float(np.max(lats_st)) + 3.0, 49)
        g_lons = np.linspace(float(np.min(lons_st)) - 4.0, float(np.max(lons_st)) + 4.0, 61)
        gla_f, glo_f = np.repeat(g_lats, len(g_lons)), np.tile(g_lons, len(g_lats))
        d_grid = geodesic_distance_km(lats_st[:, None], lons_st[:, None], gla_f[None, :], glo_f[None, :])

        best_anom = (0.0, 0.0, 0.0, 350.0, 0.0, 0)
        for r_scale in (200.0, 300.0, 450.0, 650.0):
            near_mask = d_grid <= 1.8 * r_scale
            far_mask = d_grid > 2.2 * r_scale
            far_cnt = np.sum(far_mask, axis=0)
            w_mat = np.exp(-0.5 * ((d_grid / r_scale) ** 2))
            w_norm2 = np.sum(w_mat * w_mat, axis=0)
            amp_vec = (mean_res @ w_mat) / np.maximum(1e-9, w_norm2)
            for g_i in np.where((np.sum(near_mask, axis=0) >= 3) & (w_norm2 >= 1e-6))[0]:
                fm = far_mask[:, g_i]
                bg_sig = max(sem_floor, float(np.std(mean_res[fm])) if int(far_cnt[g_i]) >= 3 else sem_floor)
                amp_muf = float(amp_vec[g_i])
                z_sig = abs(float(mean_res @ w_mat[:, g_i])) / (bg_sig * math.sqrt(float(w_norm2[g_i])))
                same_sgn = int(np.sum(near_mask[:, g_i] & (np.sign(mean_res) == np.sign(amp_muf)) & (np.abs(mean_res) >= 2.0 * bg_sig)))
                if same_sgn >= 3 and z_sig > best_anom[0]:
                    best_anom = (z_sig, float(gla_f[g_i]), float(glo_f[g_i]), r_scale, amp_muf, same_sgn)

        z_best, la_b, lo_b, sc_b, amp_b, n_coinc = best_anom
        trend_mhz_hr = 0.0
        if z_best >= 4.0 and n_coinc >= 3:
            sol_an = solve_nls(
                lambda p: float(p[3]) * np.exp(-0.5 * ((geodesic_distance_km(float(p[0]), float(p[1]), lats_st, lons_st) / float(p[2])) ** 2)) - mean_res,
                np.array([la_b, lo_b, sc_b, amp_b]),
                [la_b - 2.5, lo_b - 3.5, 120.0, -25.0], [la_b + 2.5, lo_b + 3.5, 950.0, +25.0], max_nfev=80,
            )
            la_b, lo_b, sc_b, amp_b = float(sol_an.x[0]), float(sol_an.x[1]), float(sol_an.x[2]), float(sol_an.x[3])
            d_fin = geodesic_distance_km(la_b, lo_b, lats_st, lons_st)
            slopes_st = []
            for k in np.where(d_fin <= 1.8 * sc_b)[0]:
                pts_k = res_per_st[int(k)]
                if len(pts_k) >= 3 and (pts_k[-1][0] - pts_k[0][0]) >= 1800.0:
                    tx = np.array([(t - pts_k[0][0]) / 3600.0 for t, _ in pts_k], dtype=np.float64)
                    yx = np.array([rv for _, rv in pts_k], dtype=np.float64)
                    slopes_st.append(float(np.polyfit(tx, yx, 1)[0]))
            if slopes_st:
                trend_mhz_hr = float(np.median(slopes_st))

        return {
            "mode": "CHAPMAN_STRIPPED_TECTONIC_ANOMALY_SCAN",
            "stations_used": n_st,
            "median_global_solar_scale": round(float(np.median(s_globals)) if s_globals else 1.0, 4),
            "localized_anomaly_detected": bool(z_best >= 4.0 and n_coinc >= 3),
            "anomaly_lat_deg": round(la_b, 3),
            "anomaly_lon_deg": round(((lo_b + 180.0) % 360.0) - 180.0, 3),
            "spatial_scale_km": round(sc_b, 1),
            "peak_delta_muf_mhz": round(amp_b, 3),
            "precursor_trend_mhz_per_hr": round(trend_mhz_hr, 4),
            "coincident_stations": int(n_coinc),
            "multi_station_z_sigma": round(z_best, 2),
        }

    if mode == "sprites":
        p_specs = list(getattr(args, "paths", None) or [])
        if len(p_specs) < 3:
            raise SystemExit("sense --mode sprites requires at least 3 transoceanic path specs 'tx_lat,tx_lon,rx_lat,rx_lon,path_or_uri'")
        path_obs, recomb_taus, peak_steps, arc_vecs = [], [], [], []
        for sp in p_specs:
            parts = sp.lstrip("\ufeff").split(",", 4)
            tla, tlo, rla, rlo, src_sp = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), parts[4].strip()
            if (not src_sp.startswith(("kiwi://", "spyserver://", "http://", "https://"))) and pathlib.Path(src_sp).suffix.lower() == ".json":
                d_s = json.loads(pathlib.Path(src_sp).read_text(encoding="utf-8-sig"))
                t0, fs = float(d_s["t0_utc"]), float(d_s["rate_hz"])
                sferic_env = np.asarray(d_s["sferic_envelope"], dtype=np.float64)
                sky_amp_db = np.asarray(d_s["skywave_db"], dtype=np.float64)
                fs_sk = float(d_s.get("skywave_rate_hz", 20.0))
            else:
                iq_sp, fs, t0, _ = load_iq_source(src_sp, default_rate_hz=def_fs)
                n_tot = len(iq_sp)
                fg_sp = np.fft.fftfreq(n_tot, 1.0 / fs)
                x_sp = np.fft.fft(iq_sp.astype(np.complex128))
                f_car_s = float(fg_sp[int(np.argmax(np.abs(x_sp) ** 2))])
                bb_s = iq_sp * np.exp(-2j * math.pi * f_car_s * (np.arange(n_tot, dtype=np.float64) / fs))
                dec_sk = max(1, int(round(fs / 20.0)))
                fs_sk = fs / float(dec_sk)
                n_sk_b = n_tot // dec_sk
                sky_amp_db = 10.0 * np.log10(np.abs(bb_s[: n_sk_b * dec_sk].reshape(n_sk_b, dec_sk).mean(axis=1)) ** 2 + 1e-18)
                x_notch = x_sp.copy()
                x_notch[np.abs(fg_sp - f_car_s) <= 180.0] = 0.0
                sferic_env = np.abs(np.fft.ifft(x_notch)) ** 2

            pk_sf = int(np.argmax(sferic_env))
            t_sf = t0 + (pk_sf + refined_subbin_delta(sferic_env, pk_sf)) / fs
            n_sk = len(sky_amp_db)
            dev_db = sky_amp_db[max(4, n_sk // 5) :] - float(np.median(sky_amp_db[: max(4, n_sk // 5)]))
            step_pk = float(np.max(np.abs(dev_db)))
            hit_ef = step_pk >= 1.2
            if hit_ef:
                peak_steps.append(step_pk)
                tail = np.abs(dev_db[int(np.argmax(np.abs(dev_db))) :])
                if len(tail) >= 6:
                    t_tail = np.arange(len(tail), dtype=np.float64) / fs_sk
                    s_rec = solve_nls(lambda q: q[0] * np.exp(-t_tail / q[1]) - tail, np.array([step_pk, 12.0]), [0.2, 0.5], [40.0, 300.0], max_nfev=60)
                    recomb_taus.append(float(s_rec.x[1]))
            path_obs.append((rla, rlo, t_sf))
            arc_vecs.append((unit_sphere_vec(tla, tlo), unit_sphere_vec(rla, rlo), hit_ef))

        fl_la, fl_lo, fl_utc, _, _ = triangulate_spherical_wavefront(path_obs, v_kms_fixed=0.992 * C_KMS, lat_bound_deg=80.0, corridor_arcs=arc_vecs)
        return {
            "mode": "OCEANIC_SPRITE_GIGANTIC_JET_HUNTER",
            "paths_monitored": len(path_obs),
            "early_fast_perturbed_paths": sum(1 for _, _, h in arc_vecs if h),
            "flash_lat_deg": round(fl_la, 3),
            "flash_lon_deg": round(fl_lo, 3),
            "flash_onset_utc": round(fl_utc, 5),
            "peak_early_fast_step_db": round(max(peak_steps) if peak_steps else 0.0, 2),
            "recombination_tau_seconds": round(float(np.median(recomb_taus)) if recomb_taus else 0.0, 2),
        }

    if mode == "grid":
        f_grid_rf = float(getattr(args, "freq_khz", 3.0)) * 1000.0
        if getattr(args, "cohort", None):
            coh_recs, f_coh_hz = load_cohort_records(args, default_freq_hz=f_grid_rf, default_rate_hz=def_fs)
            raw_grid = [{"lat": r["lat"], "lon": r["lon"], "iq": np.asarray(r["iq"], dtype=np.complex128), "fs": float(r["fs"]), "t0_g": float(r["t0"]), "f_rf_hz": f_coh_hz} for r in coh_recs]
        else:
            st_specs = resolve_station_specs(args, default_freq_hz=f_grid_rf, default_seconds=24.0)
            if len(st_specs) < 4:
                raise SystemExit("sense --mode grid requires at least 4 receiver streams to resolve interconnections and electromechanical waves")

            def _load_one_grid(sp: str) -> dict:
                parts = sp.split(",", 2)
                sla, slo, src_str = float(parts[0]), float(parts[1]), parts[2].strip()
                if (not src_str.startswith(("kiwi://", "spyserver://", "http://", "https://"))) and pathlib.Path(src_str).suffix.lower() == ".json":
                    d_g = json.loads(pathlib.Path(src_str).read_text(encoding="utf-8-sig"))
                    return {"lat": sla, "lon": slo, "t": np.asarray(d_g["t"], dtype=np.float64), "df": np.asarray(d_g["df_hz"], dtype=np.float64), "f_nom": float(d_g.get("f_nom_hz", 60.0))}
                iq_g, fs, t0_g, uri_mhz = load_iq_source(src_str, default_rate_hz=def_fs)
                return {"lat": sla, "lon": slo, "iq": iq_g.astype(np.complex128), "fs": float(fs), "t0_g": float(t0_g), "f_rf_hz": ((uri_mhz or 0.0) * 1.0e6)}

            raw_grid = load_station_cohort(st_specs, _load_one_grid, max_parallel=max_par)
        if len(raw_grid) < 4:
            raise SystemExit(f"sense --mode grid requires at least 4 reachable streams (got {len(raw_grid)})")

        grid_nodes = []
        for rg in raw_grid:
            sla, slo = rg["lat"], rg["lon"]
            if "df" in rg:
                ts, df, f_nom, max_needle = rg["t"], rg["df"], rg["f_nom"], 100.0
            else:
                iq, fs, t0_g = rg["iq"], rg["fs"], rg["t0_g"]
                f_rf_c = float(rg.get("f_rf_hz") or 0.0)
                env_sig = np.abs(iq) - float(np.mean(np.abs(iq)))
                cand_sigs: list[tuple[np.ndarray, float]] = [(env_sig, 0.0), (np.real(iq), 0.0)] if fs >= 2000.0 else [(np.real(iq), 0.0), (env_sig, 0.0)]
                if 250.0 <= f_rf_c <= 0.44 * fs:
                    cand_sigs.insert(0, (iq, f_rf_c))
                n_pr = min(len(iq), int(16 * fs))
                best_chan = (0.0, 60.0, cand_sigs[0][0], 0.0, [1.0, 1.0, 1.0])

                for c_sig, f_off_rf in cand_sigs:
                    if float(np.std(c_sig)) < 1e-12:
                        continue
                    is_cplx = np.iscomplexobj(c_sig)
                    fg_p = np.fft.fftshift(np.fft.fftfreq(n_pr, 1.0 / fs)) if is_cplx else np.fft.rfftfreq(n_pr, 1.0 / fs)
                    sp_p = np.abs(np.fft.fftshift(np.fft.fft(c_sig[:n_pr] * np.hanning(n_pr)))) ** 2 if is_cplx else np.abs(np.fft.rfft(c_sig[:n_pr] * np.hanning(n_pr))) ** 2

                    def _needle_snr(h_hz: float) -> float:
                        f_tgt = h_hz - f_off_rf
                        if abs(f_tgt) >= 0.48 * fs:
                            return 0.0
                        pk_m = np.abs(fg_p - f_tgt) <= 0.45
                        bg_m = (np.abs(fg_p - f_tgt) >= 2.5) & (np.abs(fg_p - f_tgt) <= 14.0)
                        pk_v = float(np.max(sp_p[pk_m])) if np.any(pk_m) else float(np.interp(f_tgt, fg_p, sp_p))
                        fl_v = float(np.median(sp_p[bg_m])) + 1e-18 if np.any(bg_m) else (float(np.median(sp_p)) + 1e-18)
                        return pk_v / fl_v

                    for fn_cand, harms in ((50.0, (50.0, 100.0, 150.0)), (60.0, (60.0, 120.0, 180.0))):
                        h_snrs = [_needle_snr(h) for h in harms]
                        snr_c = sum(max(0.0, s - 2.0) for s in h_snrs)
                        if snr_c > best_chan[0]:
                            best_chan = (snr_c, fn_cand, c_sig, f_off_rf, h_snrs)
                _, f_nom, sig, f_off_win, h_snrs_win = best_chan
                n_sig = len(sig)
                fs_g = min(20.0, fs)
                n_dec = max(32, int(round((n_sig / fs) * fs_g)))
                fs_g = (float(n_dec) * fs) / float(n_sig)
                is_cplx_s = np.iscomplexobj(sig)
                x_s = np.fft.fft(sig) if is_cplx_s else np.fft.rfft(sig)
                fg_s = np.fft.fftfreq(n_sig, 1.0 / fs) if is_cplx_s else np.fft.rfftfreq(n_sig, 1.0 / fs)
                df_bin_s = fs / float(n_sig)
                bw_grid = 1.25
                trim_e = min(max(4, int(round(1.5 * fs_g))), max(4, n_dec // 6))

                def _demod_grid_harm(f_bb_tgt: float, k_harm: int) -> np.ndarray:
                    z_fd = np.zeros(n_dec, dtype=np.complex128)
                    k0_b = int(round(f_bb_tgt / df_bin_s))
                    f_rem_b = f_bb_tgt - float(k0_b) * df_bin_s
                    m_b = np.abs(fg_s - f_bb_tgt) <= bw_grid
                    if np.any(m_b):
                        idxs_b = np.where(m_b)[0]
                        f_rel_b = fg_s[idxs_b] - f_bb_tgt
                        taper_b = 0.5 * (1.0 + np.cos(math.pi * f_rel_b / bw_grid))
                        k_src_b = np.round(fg_s[idxs_b] / df_bin_s).astype(np.int64)
                        dst_b = (k_src_b - k0_b) % n_dec
                        z_fd[dst_b] = x_s[idxs_b] * taper_b
                    z_lp_b = np.fft.ifft(z_fd)
                    z_c = z_lp_b[trim_e : n_dec - trim_e]
                    return (np.angle(z_c[1:] * np.conj(z_c[:-1])) * (fs_g / (2.0 * math.pi)) - f_rem_b) / float(k_harm)

                df_acc, w_acc = None, 0.0
                for idx_h, k_h in enumerate((1, 2, 3)):
                    f_bb_h = k_h * f_nom - f_off_win
                    if abs(f_bb_h) >= 0.46 * fs or h_snrs_win[idx_h] < 3.5:
                        continue
                    df_k = _demod_grid_harm(f_bb_h, k_h)
                    w_h = float(h_snrs_win[idx_h]) ** 2
                    df_acc = (w_h * df_k) if df_acc is None else (df_acc + w_h * df_k)
                    w_acc += w_h
                if df_acc is None:
                    df_acc, w_acc = _demod_grid_harm(f_nom - f_off_win, 1), 1.0
                df = df_acc / max(1e-18, w_acc)
                ts = (t0_g if t0_g > 1e8 else 0.0) + (np.arange(len(df), dtype=np.float64) + float(trim_e) + 0.5) / fs_g
                max_needle = max(h_snrs_win)
            grid_nodes.append({"lat": sla, "lon": slo, "t": ts, "df": df, "f_nom": f_nom, "snr_pk": max_needle})

        strong_g = [g for g in grid_nodes if float(g.get("snr_pk", 100.0)) >= 12.0]
        if len(strong_g) >= 3:
            grid_nodes = strong_g

        n_k = len(grid_nodes)
        if all(float(g["t"][0]) > 1e8 for g in grid_nodes):
            t_lo = max(float(g["t"][0]) for g in grid_nodes)
            t_hi = min(float(g["t"][-1]) for g in grid_nodes)
            dt_med0 = float(np.median(np.diff(grid_nodes[0]["t"]))) if len(grid_nodes[0]["t"]) > 1 else 0.05
            if t_hi - t_lo >= 5.0:
                t_vec = np.arange(t_lo, t_hi, dt_med0)
                df_mat = np.stack([np.interp(t_vec, g["t"], g["df"]) for g in grid_nodes], axis=0)
                n_len = len(t_vec)
            else:
                n_len = min(len(g["df"]) for g in grid_nodes)
                df_mat = np.stack([g["df"][:n_len] for g in grid_nodes], axis=0)
                t_vec = grid_nodes[0]["t"][:n_len]
        else:
            n_len = min(len(g["df"]) for g in grid_nodes)
            df_mat = np.stack([g["df"][:n_len] for g in grid_nodes], axis=0)
            t_vec = grid_nodes[0]["t"][:n_len]
        dt_cad = float(np.median(np.diff(t_vec))) if len(t_vec) > 1 else 0.05
        fs_cad = 1.0 / max(1e-4, dt_cad)

        mean_dfs = np.mean(df_mat, axis=1)
        df_c = df_mat - mean_dfs[:, None]
        norms = np.sqrt(np.sum(df_c * df_c, axis=1)) + 1e-12
        corr = (df_c @ df_c.T) / (norms[:, None] * norms[None, :])
        has_utc_grid = all(float(g["t"][0]) > 1e8 for g in grid_nodes)
        visited = [False] * n_k
        clusters: list[list[int]] = []
        for i in range(n_k):
            if visited[i]:
                continue
            comp, queue = [], [i]
            visited[i] = True
            while queue:
                u_i = queue.pop(0)
                comp.append(u_i)
                for j in range(n_k):
                    if not visited[j] and abs(grid_nodes[u_i]["f_nom"] - grid_nodes[j]["f_nom"]) < 1.0:
                        sync_ok = corr[u_i, j] >= 0.60 or (has_utc_grid and abs(float(mean_dfs[u_i] - mean_dfs[j])) <= 0.0020 and corr[u_i, j] >= 0.25)
                        if sync_ok:
                            visited[j] = True
                            queue.append(j)
            clusters.append(sorted(comp))
        clusters.sort(key=len, reverse=True)
        main_cl = clusters[0]

        sub_df = df_c[main_cl] - np.array([np.polyval(np.polyfit(t_vec - t_vec[0], r, 1), t_vec - t_vec[0]) for r in df_c[main_cl]])
        spec_m = np.fft.rfft(sub_df * np.hanning(n_len)[None, :], axis=1)
        f_modes = np.fft.rfftfreq(n_len, dt_cad)
        all_pwr = np.sum(np.abs(spec_m) ** 2, axis=0)
        band_idx = np.where((f_modes >= 0.12) & (f_modes <= 0.85))[0]
        i_mode = int(band_idx[int(np.argmax(all_pwr[band_idx]))])
        mode_hz = float(f_modes[i_mode]) + refined_subbin_delta(all_pwr, i_mode, log_domain=True) * float(f_modes[1] - f_modes[0])
        v_mode = spec_m[:, i_mode]
        ph_ref = math.atan2(float(v_mode[0].imag), float(v_mode[0].real))
        twist_deg = [round(((math.degrees(math.atan2(float(v.imag), float(v.real)) - ph_ref) + 180.0) % 360.0) - 180.0, 2) for v in v_mode]

        trip_info = None
        if len(main_cl) >= 3:
            rocofs, drops = [], []
            w_sm = max(3, int(round((1.0 / max(0.15, mode_hz)) * fs_cad)))
            for idx_m in main_cl:
                sm = np.convolve(df_mat[idx_m], np.ones(w_sm) / float(w_sm), mode="same")
                drops.append(float(np.median(sm[: max(5, n_len // 5)]) - np.min(sm)))
                rocofs.append(np.minimum(0.0, np.gradient(sm, dt_cad))[w_sm : n_len - w_sm])
            if float(np.median(drops)) >= 0.015:
                r0_tr = rocofs[0]
                t_ref_0 = float(t_vec[int(np.argmin(r0_tr)) + w_sm])
                dt_trip_obs = [0.0]
                for m_i in range(1, len(main_cl)):
                    cc = np.correlate(rocofs[m_i], r0_tr, mode="full")
                    lags = np.arange(-(len(r0_tr) - 1), len(r0_tr), dtype=np.float64)
                    pk = int(np.argmax(cc))
                    dt_trip_obs.append(float(lags[pk] + refined_subbin_delta(cc, pk)) * dt_cad)
                knees = [(grid_nodes[idx_m]["lat"], grid_nodes[idx_m]["lon"], t_ref_0 + dt_v) for idx_m, dt_v in zip(main_cl, dt_trip_obs)]
                tr_la, tr_lo, tr_utc, v_em, _ = triangulate_spherical_wavefront(
                    knees, h_km=0.0, v_bounds_kms=(250.0, 3000.0), v_seed_kms=850.0, dt_seed_s=-0.8, dt_bounds_s=(-10.0, 0.1), soft_scale=0.15, lat_bound_deg=80.0
                )
                trip_info = {
                    "trip_detected": True,
                    "trip_lat_deg": round(tr_la, 3),
                    "trip_lon_deg": round(tr_lo, 3),
                    "trip_onset_utc": round(tr_utc, 3),
                    "electromechanical_wave_kms": round(v_em, 1),
                }

        return {
            "mode": "CONTINENTAL_GRID_ELECTROMECHANICAL_SYNCHROPHASOR",
            "stations_used": n_k,
            "detected_nominal_hz": [g["f_nom"] for g in grid_nodes],
            "measured_grid_freq_hz": [round(float(g["f_nom"] + mean_dfs[k]), 5) for k, g in enumerate(grid_nodes)],
            "synchronous_interconnections": clusters,
            "inter_area_torque_mode_hz": round(mode_hz, 4),
            "main_island_twist_phase_deg": twist_deg,
            "generator_trip": trip_info,
        }

    if mode != "bragg" or not getattr(args, "iq_file", None):
        raise SystemExit("sense --mode bragg requires --iq-file <path_or_uri> and --freq-mhz <MHz>")

    iq_raw, fs, _, uri_f_mhz = load_iq_source(str(args.iq_file), default_rate_hz=def_fs)
    f_mhz_eff = float(args.freq_mhz) if getattr(args, "freq_mhz", None) else (uri_f_mhz or 0.0)
    if f_mhz_eff <= 0.0:
        raise SystemExit("sense --mode bragg requires --freq-mhz <MHz> when carrier frequency is not encoded in URI")
    f_hz = f_mhz_eff * 1e6
    iq = iq_raw.astype(np.complex128)
    iq -= np.mean(iq)

    n_tot = len(iq)
    f_grid0 = np.fft.fftshift(np.fft.fftfreq(min(n_tot, 65536), 1.0 / fs))
    sp0 = np.abs(np.fft.fftshift(np.fft.fft(iq[: len(f_grid0)]))) ** 2
    f_car = float(f_grid0[int(np.argmax(sp0))])
    bb = iq * np.exp(-2j * math.pi * f_car * (np.arange(n_tot, dtype=np.float64) / fs))
    dec_b = max(1, int(fs // 20.0))
    fs_b = fs / float(dec_b)
    nb = len(bb) // dec_b
    bb_low = bb[: nb * dec_b].reshape(nb, dec_b).mean(axis=1)
    n_pad = max(4096, 1 << int(math.ceil(math.log2(4 * len(bb_low)))))
    sp_b = np.abs(np.fft.fftshift(np.fft.fft(bb_low * np.hanning(len(bb_low)), n=n_pad))) ** 2
    fg_b = np.fft.fftshift(np.fft.fftfreq(n_pad, 1.0 / fs_b))
    c_idx = np.where(np.abs(fg_b) <= 0.12)[0]
    ic_pk = int(c_idx[int(np.argmax(sp_b[c_idx]))])
    fg_rel = fg_b - (float(fg_b[ic_pk]) + refined_subbin_delta(sp_b, ic_pk, log_domain=True) * (fs_b / float(n_pad)))

    f_bragg = math.sqrt(9.80665 * f_hz / (math.pi * C_MPS))
    max_curr_df = 0.42 * f_bragg
    df_cands = np.linspace(-max_curr_df, max_curr_df, 241)
    score_d = np.log(np.interp(f_bragg + df_cands, fg_rel, sp_b) + 1e-18) + np.log(np.interp(-f_bragg + df_cands, fg_rel, sp_b) + 1e-18)
    i_best = int(np.argmax(score_d))
    df_curr = float(df_cands[i_best]) + refined_subbin_delta(score_d, i_best) * float(df_cands[1] - df_cands[0])
    v_curr_mps = (C_MPS * df_curr) / (2.0 * f_hz)
    pk_p, pk_m = float(np.interp(f_bragg + df_curr, fg_rel, sp_b)), float(np.interp(-f_bragg + df_curr, fg_rel, sp_b))
    wind_ratio_db = 10.0 * math.log10((pk_p + 1e-18) / (pk_m + 1e-18))

    m_2nd = (np.abs(fg_rel - df_curr) >= 1.25 * f_bragg) & (np.abs(fg_rel - df_curr) <= 1.75 * f_bragg)
    r_21 = (float(np.mean(sp_b[m_2nd])) if np.any(m_2nd) else 0.0) / max(1e-18, 0.5 * (pk_p + pk_m))
    hs_m = min(15.0, math.sqrt(max(0.0, r_21)) / max(1e-6, 0.45 * (2.0 * math.pi * f_hz / C_MPS)))
    return {
        "mode": "HF_BRAGG_OCEAN_SCATTER",
        "carrier_mhz": round(f_hz / 1e6, 4),
        "theoretical_bragg_hz": round(f_bragg, 4),
        "measured_current_shift_hz": round(df_curr, 4),
        "radial_ocean_current_mps": round(v_curr_mps, 3),
        "approaching_to_receding_db": round(wind_ratio_db, 2),
        "estimated_wave_height_m": round(hs_m, 2),
    }


def solve_cosmography(args: argparse.Namespace) -> dict:
    """Reconstruct an unknown planet's rotation, radius, mass, gravity, J2/J3 oblateness, and host-star orbit from (c, nu_HI)."""
    c_light = C_MPS
    nu_hi = HI_REST_HZ
    archive = json.loads(pathlib.Path(args.archive_json).read_text(encoding="utf-8-sig"))

    def _fit_fundamental_period(ts_v: np.ndarray, ys_v: np.ndarray, p_lo: float, p_hi: float) -> float:
        t0_v = ts_v - ts_v[0]
        yc_v = ys_v - float(np.mean(ys_v))
        yy_tot = float(np.sum(yc_v * yc_v))
        om_grid = np.linspace(2.0 * math.pi / p_hi, 2.0 * math.pi / p_lo, 8000)
        best_ss, best_om = 1e30, float(om_grid[0])
        eye4 = 1e-8 * np.eye(4, dtype=np.float64)[None, :, :]
        for i0 in range(0, len(om_grid), 400):
            oms = om_grid[i0 : i0 + 400]
            ph = t0_v[:, None] * oms[None, :]
            xm = np.stack([np.cos(ph), np.sin(ph), np.cos(2.0 * ph), np.sin(2.0 * ph)], axis=2)
            xtx = np.einsum("nbi,nbj->bij", xm, xm) + eye4
            xty = np.einsum("nbi,n->bi", xm, yc_v)
            b_batch = np.linalg.solve(xtx, xty[:, :, None])[:, :, 0]
            ss_batch = yy_tot - np.sum(b_batch * xty, axis=1)
            jb = int(np.argmin(ss_batch))
            if float(ss_batch[jb]) < best_ss:
                best_ss, best_om = float(ss_batch[jb]), float(oms[jb])
        xm0 = np.column_stack([np.cos(best_om * t0_v), np.sin(best_om * t0_v), np.cos(2.0 * best_om * t0_v), np.sin(2.0 * best_om * t0_v), np.ones_like(t0_v)])
        b0 = np.linalg.lstsq(xm0, ys_v, rcond=None)[0]
        sol_w = solve_nls(
            lambda p: (p[1] * np.cos(float(p[0]) * t0_v) + p[2] * np.sin(float(p[0]) * t0_v) + p[3] * np.cos(2.0 * float(p[0]) * t0_v) + p[4] * np.sin(2.0 * float(p[0]) * t0_v) + p[5]) - ys_v,
            np.array([best_om, *b0]),
            [best_om * 0.96, *([-1e6] * 5)], [best_om * 1.04, *([+1e6] * 5)], max_nfev=150,
        )
        return 2.0 * math.pi / float(sol_w.x[0])

    gal_s, sol_s = archive["galactic_series"], archive["solar_series"]
    p_sid_s = _fit_fundamental_period(np.array([float(x["t"]) for x in gal_s], dtype=np.float64), np.array([float(x["flux"]) for x in gal_s], dtype=np.float64), 7200.0, 360000.0)
    p_sol_s = _fit_fundamental_period(np.array([float(x["t"]) for x in sol_s], dtype=np.float64), np.array([float(x["val"]) for x in sol_s], dtype=np.float64), 7200.0, 360000.0)
    omega_planet = 2.0 * math.pi / p_sid_s
    spin_sign = +1.0 if p_sol_s >= p_sid_s else -1.0
    p_orbit_s = (p_sol_s * p_sid_s) / max(1e-6, abs(p_sol_s - p_sid_s))
    omega_orbit = spin_sign * (2.0 * math.pi / p_orbit_s)

    passes_c = archive["orbital_passes"]
    t0_orb = float(passes_c[0]["t"][0])
    f_nom_p = round(float(np.median(passes_c[0]["f_hz"])), -3)
    parsed_p = []
    for p in passes_c:
        tk_a = np.array(p["t"], dtype=np.float64) - t0_orb
        fk_a = np.array(p["f_hz"], dtype=np.float64)
        tm_k = float(np.median(tk_a))
        vm_k = 0.5 * c_light * float(np.max(fk_a) - np.min(fk_a)) / f_nom_p
        s_tca = solve_nls(
            lambda q: (f_nom_p + q[3] - f_nom_p * ((q[1] * (tk_a - q[0])) / np.sqrt(q[2] ** 2 + (tk_a - q[0]) ** 2)) / c_light) - fk_a,
            np.array([tm_k, max(500.0, vm_k), 65.0, float(np.median(fk_a) - f_nom_p)]),
            [float(tk_a[0]) - 60.0, 100.0, 5.0, -200000.0], [float(tk_a[-1]) + 60.0, 25000.0, 600.0, 200000.0], max_nfev=80,
        )
        parsed_p.append((tk_a, fk_a, float(s_tca.x[0])))

    dt_01 = max(600.0, parsed_p[1][2] - parsed_p[0][2]) if len(parsed_p) >= 2 else 5400.0
    vmax_mps = 0.55 * c_light * max(float(np.max(fk) - np.min(fk)) for _, fk, _ in parsed_p) / f_nom_p
    t_tca_0 = parsed_p[0][2]
    dt_span_orb = max(1000.0, parsed_p[-1][2] - parsed_p[0][2])
    best_planet = None
    lat_s0 = 35.0
    for inc_s0 in (78.0, 102.0):
        for br0 in (0, 1):
            rc0, u_leg = orbital_tangent_seed(lat_s0, inc_s0, br0, clamp=0.94)
            du_opp = (math.pi - 2.0 * u_leg) % (2.0 * math.pi)
            om_set: set[float] = set()
            for m_rev in range(0, 28):
                for ph_cand in (2.0 * math.pi * max(1, m_rev), 2.0 * math.pi * m_rev + du_opp):
                    om_c = ph_cand / dt_01
                    if not (3.5e-4 <= om_c <= 2.6e-3):
                        continue
                    if len(parsed_p) >= 3:
                        u_end = (u_leg + om_c * dt_span_orb) % (2.0 * math.pi)
                        u_opp = (math.pi - u_leg) % (2.0 * math.pi)
                        if min(abs(u_end - u_leg), 2.0 * math.pi - abs(u_end - u_leg), abs(u_end - u_opp), 2.0 * math.pi - abs(u_end - u_opp)) > 0.42:
                            continue
                    om_set.add(round(om_c, 7))

            for om_l in sorted(om_set) or [0.0011]:
                rp_Mm0 = float(np.clip((vmax_mps / om_l) / 1.0e6, 1.2, 22.0))
                us_i = u_leg - om_l * t_tca_0

                def _full_orb_res(p: np.ndarray) -> np.ndarray:
                    om_v = om_l + float(p[0]) / dt_span_orb
                    rp_m, eta = float(p[1]) * 1.0e6, float(p[2])
                    inc_d, lat_d = float(p[3]) * 50.0, float(p[4]) * 50.0
                    j2_v, j3_v = float(p[5]) * 1.0e-3, float(p[6]) * 1.0e-6
                    ci, si = math.cos(math.radians(inc_d)), math.sin(math.radians(inc_d))
                    gam = 0.5 * j2_v * (eta * eta)
                    n_m = om_v / max(0.5, 1.0 + 3.0 * gam * (4.0 * ci * ci - 1.0))
                    ef = float(np.clip(-(j3_v / (2.0 * max(1e-5, j2_v))) * eta * si, -0.02, 0.02)) if j2_v > 1e-5 else 0.0
                    q_rot = ((omega_planet / max(1e-6, n_m)) ** 2) * (eta ** 3)
                    f_hyd = float(np.clip(1.5 * j2_v + 0.5 * q_rot, 0.0, 0.20))
                    e2_hyd = f_hyd * (2.0 - f_hyd)
                    out_f = []
                    for tk, fk, _ in parsed_p:
                        fp = oblate_rotating_doppler(tk, float(p[8]), float(p[7]), rp_m, rp_m / eta, f_nom_p, lat_d, inc_d, omega_planet, j2_v, e2_hyd, om_u_override=om_v, ecc_frozen=ef)[0]
                        d = fp - fk
                        out_f.append(d - np.mean(d))
                    return np.concatenate(out_f)

                sol_f = solve_nls(
                    _full_orb_res,
                    np.array([0.0, rp_Mm0, 0.88, inc_s0 / 50.0, lat_s0 / 50.0, 1.5, 0.0, rc0, us_i]),
                    [-0.55, 1.0, 0.45, 0.40, 0.02, 0.01, -60.0, -2.0 * np.pi, -6.0 * np.pi],
                    [+0.55, 25.0, 0.98, 3.20, 1.64, 15.0, +60.0, +2.0 * np.pi, +6.0 * np.pi],
                    max_nfev=160,
                )
                rms_f = float(np.sqrt(np.mean(sol_f.fun ** 2)))
                if best_planet is None or rms_f < best_planet[0]:
                    best_planet = (rms_f, om_l, sol_f.x)

    rms_orb_p, om_base_win, xp = best_planet
    om_u_fit = om_base_win + float(xp[0]) / dt_span_orb
    rp_fit_km, eta_fit = float(xp[1]) * 1000.0, float(xp[2])
    inc_fit_deg, lat_fit_deg = float(xp[3]) * 50.0, float(xp[4]) * 50.0
    j2_fit, j3_fit = float(xp[5]) * 1.0e-3, float(xp[6]) * 1.0e-6
    rp_m_fit = rp_fit_km * 1000.0
    a_m_fit = rp_m_fit / eta_fit
    ci_fit = math.cos(math.radians(inc_fit_deg))
    gam_fit = 0.5 * j2_fit * (eta_fit ** 2)
    n_m_fit = om_u_fit / (1.0 + 3.0 * gam_fit * (4.0 * ci_fit * ci_fit - 1.0))
    gm_planet = (n_m_fit ** 2) * (a_m_fit ** 3)
    g_surf = gm_planet / (rp_m_fit ** 2)

    q_rot_fit = ((omega_planet ** 2) * (rp_m_fit ** 3)) / max(1.0, gm_planet)
    f_hyd_fit = 1.5 * j2_fit + 0.5 * q_rot_fit
    love_k2 = (3.0 * j2_fit) / max(1e-9, q_rot_fit)
    c_mr2 = (2.0 / 3.0) * (1.0 - 0.4 * math.sqrt(max(0.0, (2.5 * q_rot_fit) / max(1e-9, f_hyd_fit) - 1.0)))

    hi_eps = archive["hi_21cm_epochs"]
    t_hi = np.array([float(e["t"]) for e in hi_eps], dtype=np.float64)
    f_hi = np.array([float(e["f_hi_hz"]) for e in hi_eps], dtype=np.float64)
    v_los = -c_light * (f_hi - nu_hi) / nu_hi
    lr_f = math.radians(lat_fit_deg)
    th_sid = (omega_planet * (t_hi - t0_orb)) % (2.0 * math.pi)
    ux, uy, uz = math.cos(lr_f) * np.cos(th_sid), math.cos(lr_f) * np.sin(th_sid), np.full_like(th_sid, math.sin(lr_f))
    ph_orb = omega_orbit * (t_hi - t0_orb)
    co_o, si_o = np.cos(ph_orb), np.sin(ph_orb)

    sid_cols = [np.ones_like(th_sid), *[fn(k_h * th_sid) for k_h in range(1, 5) for fn in (np.cos, np.sin)]]
    orb_cols_1 = [-ux * co_o, -uy * co_o, -uz * co_o, -ux * si_o, -uy * si_o, -uz * si_o]
    sol_hi_1 = np.linalg.lstsq(np.column_stack([*orb_cols_1, *sid_cols]), v_los, rcond=None)[0]
    c_vec, s_vec = sol_hi_1[0:3], sol_hi_1[3:6]
    if len(t_hi) >= 36:
        co_2, si_2 = np.cos(2.0 * ph_orb), np.sin(2.0 * ph_orb)
        u_mat = np.column_stack([ux, uy, uz])
        col_h = -(u_mat @ c_vec) * co_2 - (u_mat @ s_vec) * si_2
        col_k = (u_mat @ s_vec) * co_2 - (u_mat @ c_vec) * si_2
        sol_hi_f = np.linalg.lstsq(np.column_stack([*orb_cols_1, col_h, col_k, *sid_cols]), v_los, rcond=None)[0]
        c_vec, s_vec = sol_hi_f[0:3], sol_hi_f[3:6]
        ecc_orb = min(0.85, math.hypot(float(sol_hi_f[6]), float(sol_hi_f[7])))
    else:
        ecc_orb = 0.0
    v_orb_mps = math.sqrt(0.5 * (float(np.sum(c_vec ** 2)) + float(np.sum(s_vec ** 2))))
    a_star_m = (v_orb_mps * p_orbit_s) / (2.0 * math.pi)
    gm_star = (v_orb_mps ** 2) * a_star_m
    n_ecl = np.cross(c_vec, s_vec)
    obliquity_deg = math.degrees(math.acos(min(1.0, abs(float(n_ecl[2])) / max(1e-9, float(np.linalg.norm(n_ecl))))))

    return {
        "constants_used": ["C_MPS", "HI_REST_HZ"],
        "spin_sense": ("prograde" if spin_sign > 0 else "retrograde"),
        "sidereal_day_seconds": round(p_sid_s, 3),
        "solar_day_seconds": round(p_sol_s, 3),
        "orbital_year_days": round(p_orbit_s / p_sol_s, 4),
        "planet_spin_rate_rad_s": float(f"{omega_planet:.7e}"),
        "planet_radius_km": round(rp_fit_km, 2),
        "planet_gm_m3_s2": float(f"{gm_planet:.5e}"),
        "planet_surface_gravity_mps2": round(g_surf, 4),
        "planet_j2": float(f"{j2_fit:.6e}"),
        "planet_j3": float(f"{j3_fit:.6e}"),
        "hydrostatic_flattening": round(f_hyd_fit, 6),
        "fluid_love_k2": round(love_k2, 4),
        "polar_moi_c_mr2": round(c_mr2, 4),
        "planet_obliquity_deg": round(obliquity_deg, 3),
        "observer_abs_lat_deg": round(abs(lat_fit_deg), 3),
        "observer_lat_deg": round(lat_fit_deg, 3),
        "orbital_speed_kms": round(v_orb_mps / 1000.0, 4),
        "orbital_eccentricity": round(ecc_orb, 4),
        "star_distance_m": float(f"{a_star_m:.5e}"),
        "star_gm_m3_s2": float(f"{gm_star:.5e}"),
        "doppler_rms_hz": round(rms_orb_p, 3),
    }


def _restart_rtl_usb_device() -> str:
    """Restart a wedged local RTL2832U USB device via pnputil on Windows when no custom BLINDFIX_IQ_CMD is active."""
    if os.environ.get("BLINDFIX_IQ_CMD", "").strip():
        return "skipped (custom BLINDFIX_IQ_CMD active)"
    if os.name != "nt":
        return "skipped (non-Windows host)"
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    q = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'USB\\VID_0BDA&PID_2838\\*' } | ForEach-Object { $_.InstanceId }"],
        capture_output=True, text=True, creationflags=no_win, timeout=60,
    )
    ids = [ln.strip() for ln in q.stdout.splitlines() if ln.strip()]
    if not ids:
        return "no RTL2832U device present"
    results = []
    for dev_id in ids:
        r = subprocess.run(["pnputil", "/restart-device", dev_id], capture_output=True, text=True, creationflags=no_win, timeout=120)
        results.append(f"{dev_id} rc={r.returncode}")
    time.sleep(5.0)
    return "; ".join(results)


def _atomic_write_json(path: pathlib.Path, obj: dict) -> None:
    """Write a JSON file atomically via an fsynced temporary file while maintaining a rolling .bak copy."""
    payload_bytes = json.dumps(obj, indent=2).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(payload_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    bak = path.with_suffix(path.suffix + ".bak")
    if path.is_file():
        with contextlib.suppress(Exception):
            st_p = path.stat()
            need_bak = (not bak.is_file()) or ((time.time() - bak.stat().st_mtime) >= 600.0)
            if need_bak and st_p.st_size >= 64:
                with open(path, "rb") as fr:
                    head_b = fr.read(16).lstrip()
                if head_b.startswith(b"{"):
                    bak_tmp = path.with_suffix(path.suffix + ".bak_tmp")
                    shutil.copyfile(path, bak_tmp)
                    with open(bak_tmp, "r+b") as fb:
                        os.fsync(fb.fileno())
                    os.replace(bak_tmp, bak)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def _load_json_with_bak(path: pathlib.Path, log_fn=None) -> dict | None:
    """Load a JSON file, quarantining unreadable files and falling back to the rolling .bak copy."""
    bak = path.with_suffix(path.suffix + ".bak")
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc_p:
            corrupt_p = path.with_suffix(f"{path.suffix}.corrupt_{int(time.time())}")
            with contextlib.suppress(Exception):
                os.replace(path, corrupt_p)
            if log_fn is not None:
                log_fn(f"Quarantined unreadable {path.name} -> {corrupt_p.name} ({exc_p}); checking .bak")
    if bak.is_file():
        try:
            data_b = json.loads(bak.read_text(encoding="utf-8"))
            _atomic_write_json(path, data_b)
            if log_fn is not None:
                log_fn(f"Restored {path.name} from {bak.name}")
            return data_b
        except Exception as exc_b:
            if log_fn is not None:
                log_fn(f"Backup {bak.name} also unreadable: {exc_b}")
    return None


def capture_fast_natural_survey(duration_s: float = 600.0, gain_db: float = 49.6, with_hi: bool = True) -> dict:
    """Acquire a 10-minute continuous pure-natural wideband Dicke, cosmic riometer, and folded 21 cm HI survey."""
    t_start = time.time()
    hi_budget_s = (64.0 if duration_s >= 480.0 else (36.0 if duration_s >= 240.0 else 28.0)) if (with_hi and duration_s >= 90.0) else 0.0
    hi_cycles = 14 if duration_s >= 480.0 else (8 if duration_s >= 240.0 else 6)
    dicke_budget_s = max(25.0, float(duration_s) - hi_budget_s)
    ladder_hz = [26_500_000, 28_400_000, 31_300_000, 35_500_000, 49_000_000, 73_800_000, 151_500_000, 408_000_000, 446_500_000]
    cycles: list[dict] = []
    while (time.time() - t_start) < dicke_budget_s or len(cycles) < 2:
        tc = time.time()
        iq_r0, _ = capture_iq(446_500_000, 2_048_000, 40.2, 1.1, "fn446a")
        fl_r0, gb_r0 = gaussian_kurtosis_floor_db(iq_r0, nfft=1024, sk_max=0.20)
        del iq_r0
        lad: list[dict] = []
        by_m: dict[float, float] = {}
        for f_hz in ladder_hz[:-1]:
            iq_b, _ = capture_iq(f_hz, 2_048_000, (gain_db if f_hz < 40_000_000 else 40.2), 1.1, f"fn{f_hz // 1_000_000}")
            fl_b, gb_b = gaussian_kurtosis_floor_db(iq_b, nfft=1024, sk_max=0.20)
            del iq_b
            fm = round(f_hz / 1e6, 3)
            by_m[fm] = fl_b
            lad.append({"f_mhz": fm, "gauss_floor_db": round(fl_b, 4), "gauss_bins": int(gb_b)})
        iq_r1, _ = capture_iq(446_500_000, 2_048_000, 40.2, 1.1, "fn446b")
        fl_r1, gb_r1 = gaussian_kurtosis_floor_db(iq_r1, nfft=1024, sk_max=0.20)
        del iq_r1
        ref446 = 0.5 * (fl_r0 + fl_r1)
        lad.append({"f_mhz": 446.5, "gauss_floor_db": round(ref446, 4), "gauss_bins": int(round(0.5 * (gb_r0 + gb_r1)))})
        cyc_rec: dict = {
            "utc": round(tc, 3),
            "gal_ladder": lad,
            "riometer_cna_db": round(by_m[31.3] - by_m[28.4], 4),
            "galactic_dicke": {
                "fl_49_db": round(by_m[49.0], 4),
                "fl_74_db": round(by_m[73.8], 4),
                "fl_151_db": round(by_m[151.5], 4),
                "fl_408_db": round(by_m[408.0], 4),
                "fl_446_db": round(ref446, 4),
                "diff_db": round(by_m[49.0] - ref446, 4),
                "diff_74_db": round(by_m[73.8] - ref446, 4),
                "diff_151_db": round(by_m[151.5] - ref446, 4),
                "diff_408_db": round(by_m[408.0] - ref446, 4),
            },
        }
        cycles.append(cyc_rec)
        if (time.time() - t_start) >= dicke_budget_s and len(cycles) >= 2:
            break
    if hi_budget_s > 0.0:
        with contextlib.suppress(Exception):
            idx_hi, fold_hi, _, _, df_hi = capture_folded_hi_spectrum(int(round(HI_REST_HZ)), hi_cycles, 2.0, 1150.0, gain_db, 1024, 125_000.0, "fnhi")
            v_hi = C_KMS * (-idx_hi * df_hi) / HI_REST_HZ
            wing = np.abs(v_hi) >= 95.0
            if int(np.sum(wing)) >= 8:
                fold_hi = fold_hi - np.polyval(np.polyfit(v_hi[wing], fold_hi[wing], 1), v_hi)
            cycles[-1]["hi_21cm_fast"] = {
                "v_kms": [round(float(v), 2) for v in v_hi[::2]],
                "ratio": [round(float(x), 6) for x in fold_hi[::2]],
            }
    return {"fast_natural_cycles": cycles, "duration_s": round(time.time() - t_start, 2)}


def run_survey(args: argparse.Namespace) -> dict:
    """Acquire a single sky snapshot (--out), a fast 10-minute pure-natural burst (--fast-natural), a LEO arc (--leo-only), or a campaign (--out-dir)."""
    f_leo = int(round(float(getattr(args, "freq_mhz", 1626.25)) * 1e6))
    gain_db = float(getattr(args, "gain", 49.6))
    no_sats = bool(getattr(args, "no_satellites", False))
    nat_only = bool(getattr(args, "natural_only", False))
    allow_tx = bool(getattr(args, "allow_tx", False))
    port = getattr(args, "port", None)
    ppm_arg = getattr(args, "ppm", None)
    pw_arg = getattr(args, "prewarm_seconds", None)

    if getattr(args, "fast_natural", False):
        if not getattr(args, "out", None):
            raise SystemExit("survey --fast-natural requires --out <file.json>")
        dur_fn = float(getattr(args, "duration_s", 600.0))
        payload_fn = capture_fast_natural_survey(duration_s=dur_fn, gain_db=gain_db, with_hi=bool(getattr(args, "with_hi", True)))
        out_fn = pathlib.Path(args.out)
        out_fn.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_fn, payload_fn)
        return {
            "mode": "FAST_NATURAL_10MIN_SURVEY",
            "saved": str(out_fn),
            "cycles": len(payload_fn["fast_natural_cycles"]),
            "duration_s": payload_fn["duration_s"],
            "has_hi_21cm": ("hi_21cm_fast" in payload_fn["fast_natural_cycles"][-1]),
        }

    if getattr(args, "leo_only", False):
        pilots, bursts = capture_leo_pass_segments(
            f_leo, int(args.segments), float(args.seg_seconds), gain_db=gain_db, allow_tx=allow_tx, fixed_ppm=ppm_arg, port=port, prewarm_seconds=pw_arg, tag_prefix="leo"
        )
        fit = fit_tracks_and_invert_orbit(bursts, float(args.lat), pilots=pilots) if getattr(args, "lat", None) is not None else {"tracks": []}
        res = {"pilots": pilots, "total_bursts": len(bursts), "orbit_inversion": fit, "bursts": bursts}
        if getattr(args, "out", None):
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return {"mode": "LEO_DOPPLER_ARC", "pilots": pilots, "total_bursts": len(bursts), "tracks": fit["tracks"]}

    if not getattr(args, "out_dir", None):
        if not getattr(args, "out", None):
            raise SystemExit("survey requires --out <file.json> for a single snapshot or --out-dir <dir> --hours <H> for a campaign")
        iono_start = _measure_hf_skywave_epoch(include_satellites=(not no_sats), natural_only=nat_only)
        pilots, bursts = ([], [])
        if not no_sats:
            pilots, bursts = capture_leo_pass_segments(
                f_leo, int(args.segments), float(args.seg_seconds), gain_db=49.6, allow_tx=allow_tx, fixed_ppm=ppm_arg, port=port, prewarm_seconds=pw_arg, tag_prefix="cs"
            )
        iono_end = _measure_hf_skywave_epoch(include_satellites=(not no_sats), natural_only=nat_only)
        payload: dict = {"ionosphere_epochs": [iono_start, iono_end]}
        if not no_sats:
            payload["leo_arc"] = {"pilots": pilots, "bursts": bursts}
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"mode": "SINGLE_SKY_SURVEY", "saved": str(out_p), "bursts": len(bursts), "iono_epochs": 2, "no_satellites": no_sats}

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_file = out_dir / "hf_diurnal.json"
    epochs_jl_file = out_dir / "epochs.jsonl"
    hi_jl_file = out_dir / "hi_21cm_stack.jsonl"
    status_file = out_dir / "campaign_status.json"
    sol_file = out_dir / "live_solution.json"
    log_file = out_dir / "campaign.log"
    stop_file = out_dir / "STOP"

    def _append_jsonl_fsync(jl_path: pathlib.Path, rec: dict) -> None:
        line_b = (json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
        with open(jl_path, "ab") as f_jl:
            f_jl.write(line_b)
            f_jl.flush()
            os.fsync(f_jl.fileno())

    def _log(msg: str) -> None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"[{stamp}] {msg}\n")

    if sys.stderr is None or sys.stdout is None:
        err_fh = open(out_dir / "campaign_stderr.log", "a", encoding="utf-8", buffering=1)
        sys.stderr = err_fh
        if sys.stdout is None:
            sys.stdout = err_fh
    import atexit
    import faulthandler
    import traceback
    with contextlib.suppress(Exception):
        faulthandler.enable(file=sys.stderr, all_threads=True)
    atexit.register(lambda: _log(f"Interpreter exit (pid={os.getpid()})"))

    iono_epochs: list[dict] = []
    hi_epochs_surv: list[dict] = []
    hf_prev = _load_json_with_bak(hf_file, _log)
    if isinstance(hf_prev, dict):
        iono_epochs = list(hf_prev.get("ionosphere_epochs", []))
        hi_epochs_surv = list(hf_prev.get("hi_21cm_epochs", []))
    if epochs_jl_file.is_file():
        by_u_jl = {round(float(e.get("utc", 0.0)), 1): e for e in iono_epochs if "utc" in e}
        with open(epochs_jl_file, "rb") as f_jr:
            for raw_ln in f_jr:
                with contextlib.suppress(Exception):
                    obj_ln = json.loads(raw_ln.decode("utf-8"))
                    if isinstance(obj_ln, dict) and "utc" in obj_ln:
                        by_u_jl[round(float(obj_ln["utc"]), 1)] = obj_ln
        if len(by_u_jl) > len(iono_epochs):
            _log(f"Recovered {len(by_u_jl) - len(iono_epochs)} additional epochs from append-only epochs.jsonl")
            iono_epochs = [by_u_jl[k] for k in sorted(by_u_jl)]
    elif iono_epochs:
        with contextlib.suppress(Exception):
            with open(epochs_jl_file, "wb") as f_jb:
                for ep_old in iono_epochs:
                    f_jb.write((json.dumps(ep_old, separators=(",", ":")) + "\n").encode("utf-8"))
                f_jb.flush()
                os.fsync(f_jb.fileno())

    conv_history: list[dict] = []
    st_prev = _load_json_with_bak(status_file, _log)
    if isinstance(st_prev, dict):
        conv_history = list(st_prev.get("convergence_history", []))

    use_spinup = not bool(getattr(args, "no_spinup", False))
    with_hi = bool(getattr(args, "with_hi", False))
    hi_stack_file = out_dir / "hi_21cm_stack.npz"
    t_start = time.time()
    indefinite = float(args.hours) <= 0.0
    t_end = float("inf") if indefinite else (t_start + float(args.hours) * 3600.0)
    hf_int_s = max(120.0, float(args.hf_interval_min) * 60.0)
    cl_int_s = max(2700.0, float(args.cluster_interval_hr) * 3600.0)
    cl_win_s = 2520.0
    last_ppm = float(ppm_arg) if ppm_arg is not None else 0.0

    def _archive_span_hr() -> float:
        if len(iono_epochs) < 2:
            return 0.0
        return max(0.0, (float(iono_epochs[-1].get("utc", 0.0)) - float(iono_epochs[0].get("utc", 0.0))) / 3600.0)

    def _current_hf_interval_s() -> float:
        if not use_spinup:
            return hf_int_s
        sp_hr = _archive_span_hr()
        if sp_hr < 1.0:
            return min(hf_int_s, 180.0)
        if sp_hr < 3.0:
            return min(hf_int_s, 360.0)
        return hf_int_s

    next_hf_t = t_start
    surv_session_id = int(round(t_start))
    cluster_idx = len({p.name.split("_")[1] for p in out_dir.glob("pass_c*_p*.json") if "_" in p.name})
    next_cl_start = t_start
    cl_passes_done = 0
    cooldown_until = 0.0
    last_solve_t = 0.0

    _log(f"Started survey campaign hours={'INDEFINITE' if indefinite else args.hours} hf_min={args.hf_interval_min} cl_hr={args.cluster_interval_hr} no_sats={no_sats} spinup={use_spinup} with_hi={with_hi}")
    if use_spinup and not iono_epochs:
        with contextlib.suppress(Exception):
            _log("Pre-warming receiver silicon for 30s before initial spin-up burst...")
            prewarm_receiver(408_000_000, 2_048_000, 40.2, 30.0)

    def _update_solution_and_status(force_solve: bool = False) -> dict:
        nonlocal last_solve_t
        pass_paths = [] if no_sats else sorted(out_dir.glob("pass_c*_p*.json"))
        now_s = time.time()
        sp_hr = _archive_span_hr()
        solve_cad_s = 180.0 if (use_spinup and sp_hr < 1.0) else (600.0 if (use_spinup and sp_hr < 3.0) else 1800.0)
        ready_to_solve = hf_file.is_file() and ((len(iono_epochs) >= 3) if no_sats else (len(pass_paths) >= 2 or len(iono_epochs) >= 4))
        if ready_to_solve and (force_solve or (now_s - last_solve_t) >= solve_cad_s):
            try:
                sol_obj = solve_coldstart_nav(
                    str(hf_file), [str(p) for p in pass_paths], no_satellites=no_sats, no_pilot=bool(getattr(args, "no_pilot", False)), natural_only=nat_only
                )
                _atomic_write_json(sol_file, sol_obj)
                last_solve_t = now_s
                conv_history.append({
                    "utc": round(now_s, 1),
                    "archive_hours": round(sp_hr, 3),
                    "epochs": len(iono_epochs),
                    "passes": len(pass_paths),
                    "map_lat_deg": sol_obj.get("map_lat_deg"),
                    "map_lon_deg": sol_obj.get("map_lon_deg"),
                    "uncertainty_1sigma_km": sol_obj.get("uncertainty_1sigma_km"),
                    "hemisphere_probability": sol_obj.get("hemisphere_probability"),
                    "stacked_layers": sol_obj.get("stacked_layers", []),
                })
                del conv_history[:-96]
                _log(f"Updated live_solution.json: passes={len(pass_paths)} hf={len(iono_epochs)} span={sp_hr:.2f}h map=({sol_obj.get('map_lat_deg')}, {sol_obj.get('map_lon_deg')}) unc_km={sol_obj.get('uncertainty_1sigma_km')} hemi_p={sol_obj.get('hemisphere_probability')}")
            except Exception as exc:
                _log(f"Solver update error: {exc}")
        st_obj = {
            "started_utc": round(t_start, 3),
            "target_end_utc": (None if indefinite else round(t_end, 3)),
            "indefinite": indefinite,
            "elapsed_hours": round((time.time() - t_start) / 3600.0, 3),
            "archive_span_hours": round(sp_hr, 3),
            "current_hf_interval_min": round(_current_hf_interval_s() / 60.0, 2),
            "remaining_hours": (None if indefinite else round(max(0.0, t_end - time.time()) / 3600.0, 3)),
            "hf_epochs_recorded": len(iono_epochs),
            "hi_21cm_epochs_recorded": len(hi_epochs_surv),
            "leo_passes_recorded": len(pass_paths),
            "clusters_completed": cluster_idx,
            "last_ppm": round(last_ppm, 5),
            "has_live_solution": sol_file.is_file(),
            "convergence_history": conv_history,
        }
        try:
            _atomic_write_json(status_file, st_obj)
        except Exception:
            _log("Status write error: " + traceback.format_exc().replace("\n", " | "))
        return st_obj

    sdr_fail_streak = 0
    last_usb_reset = 0.0

    while indefinite or time.time() < t_end:
        if stop_file.exists():
            _log("STOP file detected; exiting campaign cleanly.")
            break
        now = time.time()

        if now >= next_hf_t:
            try:
                ep = _measure_hf_skywave_epoch(include_satellites=(not no_sats), natural_only=nat_only)
                ep["session_id"] = surv_session_id
                iono_epochs.append(ep)
                # End-of-epoch passive 1,420.4058 MHz folded 21 cm spectral accumulation
                if with_hi and _archive_span_hr() >= 1.0:
                    try:
                        t_hi_u = time.time()
                        idx_hi, fold_hi, r_flat_hi, clean_hi, df_hi = capture_folded_hi_spectrum(
                            int(round(HI_REST_HZ)), 3, 2.0, 560.0, 49.6, 1024, 145_000.0, "shi"
                        )
                        f_off_hi = idx_hi * df_hi
                        # Bin folded spectrum into 128 channels across +/-150 kHz for sidereal co-addition
                        edges_hi = np.linspace(-150_000.0, 150_000.0, 129)
                        prof_128 = np.zeros(128, dtype=np.float32)
                        for b_hi in range(128):
                            m_b = (f_off_hi >= edges_hi[b_hi]) & (f_off_hi < edges_hi[b_hi + 1])
                            if np.any(m_b):
                                prof_128[b_hi] = float(np.mean(fold_hi[m_b]))
                        sm_hi = np.convolve(fold_hi, np.ones(8) / 8.0, mode="same")
                        wing_fl_hi = np.convolve(r_flat_hi, np.ones(8) / 8.0, mode="same")
                        sig_hi = float(np.std(wing_fl_hi[clean_hi])) + 1e-12
                        core_m = np.abs(f_off_hi) <= 130_000.0
                        raw_snr_hi = float(np.max(sm_hi[core_m]) / sig_hi) if np.any(core_m) else 0.0
                        gmst_hi = float(j2000_solar_gmst(t_hi_u)[0]) % (2.0 * math.pi)
                        # Append 128-bin spectrum row to hi_21cm_stack.npz and hi_21cm_stack.jsonl
                        hi_bak_file = out_dir / "hi_21cm_stack.npz.bak"
                        utcs_s = gmsts_s = profs_s = None
                        if hi_stack_file.is_file():
                            try:
                                with np.load(hi_stack_file, allow_pickle=False) as prev_np:
                                    utcs_s = np.append(prev_np["utc"], t_hi_u)
                                    gmsts_s = np.append(prev_np["gmst_rad"], gmst_hi)
                                    profs_s = np.vstack([prev_np["profiles"], prof_128[None, :]])
                            except Exception as npz_exc:
                                bad_npz = out_dir / f"hi_21cm_stack.npz.corrupt_{int(time.time())}"
                                with contextlib.suppress(Exception):
                                    os.replace(hi_stack_file, bad_npz)
                                _log(f"Quarantined corrupt hi_21cm_stack.npz -> {bad_npz.name} ({npz_exc})")
                        if utcs_s is None and hi_bak_file.is_file():
                            with contextlib.suppress(Exception):
                                with np.load(hi_bak_file, allow_pickle=False) as prev_b:
                                    utcs_s = np.append(prev_b["utc"], t_hi_u)
                                    gmsts_s = np.append(prev_b["gmst_rad"], gmst_hi)
                                    profs_s = np.vstack([prev_b["profiles"], prof_128[None, :]])
                                _log("Restored 21 cm HI stack from hi_21cm_stack.npz.bak")
                        if utcs_s is None and hi_jl_file.is_file():
                            jl_u, jl_g, jl_p = [], [], []
                            with open(hi_jl_file, "rb") as f_hj:
                                for raw_hl in f_hj:
                                    with contextlib.suppress(Exception):
                                        ho = json.loads(raw_hl.decode("utf-8"))
                                        if len(ho.get("prof_128", [])) == 128:
                                            jl_u.append(float(ho["utc"]))
                                            jl_g.append(float(ho["gmst_rad"]))
                                            jl_p.append(np.asarray(ho["prof_128"], dtype=np.float32))
                            if jl_u:
                                utcs_s = np.array([*jl_u, t_hi_u], dtype=np.float64)
                                gmsts_s = np.array([*jl_g, gmst_hi], dtype=np.float64)
                                profs_s = np.vstack([*jl_p, prof_128[None, :]])
                                _log(f"Rebuilt 21 cm HI stack ({len(jl_u)} rows) from append-only hi_21cm_stack.jsonl")
                        if utcs_s is None:
                            utcs_s = np.array([t_hi_u], dtype=np.float64)
                            gmsts_s = np.array([gmst_hi], dtype=np.float64)
                            profs_s = prof_128[None, :]
                        _append_jsonl_fsync(hi_jl_file, {"utc": round(t_hi_u, 3), "gmst_rad": round(gmst_hi, 6), "prof_128": [round(float(v), 6) for v in prof_128]})
                        if hi_stack_file.is_file():
                            with contextlib.suppress(Exception):
                                if (not hi_bak_file.is_file()) or ((time.time() - hi_bak_file.stat().st_mtime) >= 600.0):
                                    with open(hi_stack_file, "rb") as fr_z:
                                        hdr_z = fr_z.read(4)
                                    if hdr_z == b"PK\x03\x04":
                                        bak_z_tmp = out_dir / "hi_21cm_stack.npz.bak_tmp"
                                        shutil.copyfile(hi_stack_file, bak_z_tmp)
                                        with open(bak_z_tmp, "r+b") as fbz:
                                            os.fsync(fbz.fileno())
                                        os.replace(bak_z_tmp, hi_bak_file)
                        tmp_npz = out_dir / "hi_21cm_stack.tmp.npz"
                        with open(tmp_npz, "wb") as fh_npz:
                            np.savez_compressed(fh_npz, utc=utcs_s, gmst_rad=gmsts_s, profiles=profs_s, f_edges_hz=edges_hi)
                            fh_npz.flush()
                            os.fsync(fh_npz.fileno())
                        os.replace(str(tmp_npz), str(hi_stack_file))
                        clean_snr_hi = 0.0
                        if profs_s.shape[0] >= 12:
                            res_s, bad_s, _ = _hi_excise_rf_spurs(profs_s.astype(np.float64))
                            good_s = ~bad_s
                            good_fs = good_s.astype(np.float64)
                            ker_s = np.ones(15, dtype=np.float64)
                            ng_s = np.convolve(good_fs, ker_s, mode="same")
                            fc_128 = 0.5 * (edges_hi[:-1] + edges_hi[1:])
                            c128_m = (np.abs(fc_128) <= 105_000.0) & (ng_s >= 8.0)
                            if np.any(c128_m):
                                cur_r = res_s[-1]
                                b_med_s = float(np.median(cur_r[good_s]))
                                b_sig_s = 1.4826 * float(np.median(np.abs(cur_r[good_s] - b_med_s))) + 1e-12
                                sm_cur = np.convolve((cur_r - b_med_s) * good_fs, ker_s, mode="same") / np.maximum(ng_s, 1.0)
                                snr_s_arr = sm_cur / np.maximum(b_sig_s / np.sqrt(np.maximum(ng_s, 1.0)), 1e-12)
                                pk_f_idx = int(np.where(c128_m)[0][int(np.argmax(snr_s_arr[c128_m]))])
                                clean_snr_hi = float(snr_s_arr[pk_f_idx])
                                pk_val_128 = float(sm_cur[pk_f_idx])
                                loc_ms = good_s & (np.abs(fc_128 - fc_128[pk_f_idx]) <= 20_000.0)
                                raw_pk_128 = float(np.max(cur_r[loc_ms] - b_med_s)) if np.any(loc_ms) else 0.0
                                if clean_snr_hi >= 5.0 and pk_val_128 > 0.0 and raw_pk_128 / max(pk_val_128, 1e-12) <= 2.8:
                                    cent_128 = (np.abs(fc_128 - fc_128[pk_f_idx]) <= 30_000.0) & (sm_cur > 0.35 * pk_val_128) & (ng_s >= 8.0)
                                    if int(np.sum(cent_128)) >= 4:
                                        w_128 = np.maximum(0.0, sm_cur[cent_128])
                                        f_cent_hi = float(HI_REST_HZ + np.sum(w_128 * fc_128[cent_128]) / max(float(np.sum(w_128)), 1e-12))
                                        hi_epochs_surv.append({"t": round(t_hi_u, 2), "f_hi_hz": round(f_cent_hi, 2), "snr_sigma": round(clean_snr_hi, 2)})
                        ep["hi_21cm_summary"] = {"utc": round(t_hi_u, 2), "snr_sigma": round(clean_snr_hi, 2), "raw_snr_sigma": round(raw_snr_hi, 2), "wing_rms": round(sig_hi, 6)}
                    except Exception as hi_exc:
                        _log(f"21cm HI epoch skip: {hi_exc}")
                _append_jsonl_fsync(epochs_jl_file, ep)
                hf_payload: dict = {"ionosphere_epochs": iono_epochs}
                if hi_epochs_surv:
                    hf_payload["hi_21cm_epochs"] = hi_epochs_surv
                _atomic_write_json(hf_file, hf_payload)
                next_hf_t = max(now + 45.0, next_hf_t + _current_hf_interval_s())
                summary = [(b["f_mhz"], b["p95_excess_db"], b.get("p99_excess_db"), b.get("bins_above_6db")) for b in ep["bands"] if b["pll_locked"] and (b["p95_excess_db"] >= 2.0 or b.get("bins_above_6db", 0) >= 6)]
                _log(
                    f"Recorded epoch #{len(iono_epochs)}: hf_active={summary} "
                    f"m50={ep.get('vhf_meteor_50m', {}).get('ping_frames_6db', 0)} "
                    f"sso137={ep.get('vhf_sso_137m', {}).get('moving_tracks', 0)} "
                    f"sso436={ep.get('uhf_sso_436m', {}).get('moving_tracks', 0)} "
                    f"p1090={ep.get('lband_1090m', {}).get('frames_8s', 0)}"
                )
                sdr_fail_streak = 0
                _update_solution_and_status(force_solve=False)
            except Exception as exc:
                _log(f"HF sweep error: {exc}")
                next_hf_t = now + 120.0
                sdr_fail_streak += 1
                if sdr_fail_streak >= 3 and (time.time() - last_usb_reset) >= 1800.0:
                    last_usb_reset = time.time()
                    _log(f"SDR failed {sdr_fail_streak} consecutive sweeps; restarting USB device: {_restart_rtl_usb_device()}")
                    surv_session_id = int(round(time.time()))
            continue

        if no_sats:
            time.sleep(max(1.0, min(30.0, min(t_end, next_hf_t) - time.time())))
            continue

        leo_bands_str = str(getattr(args, "leo_bands", "") or "").strip()
        if leo_bands_str:
            sentry_bands = [int(round(float(x.strip()) * 1e6)) for x in leo_bands_str.split(",") if x.strip()]
        elif f_leo < 900_000_000:
            sentry_bands = [f_leo, (436_700_000 if f_leo < 250_000_000 else 137_500_000)]
        elif cluster_idx >= 1 and len(list(out_dir.glob("pass_c*_p*.json"))) == 0:
            sentry_bands = [f_leo, 137_500_000, 436_700_000]
        else:
            sentry_bands = [f_leo]

        reacq_list: list[tuple[float, float, int]] = getattr(args, "_reacq_windows", None)
        if reacq_list is None:
            reacq_list = []
            for p_prev in sorted(out_dir.glob("pass_c*_p*.json")):
                with contextlib.suppress(Exception):
                    arc_p = (json.loads(p_prev.read_text(encoding="utf-8")).get("leo_arc") or {})
                    bs_p = arc_p.get("bursts") or []
                    if bs_p:
                        tp0 = float(bs_p[0]["t"])
                        fp_b = int(arc_p.get("band_hz") or round(float(bs_p[0]["f_raw_hz"]), -5))
                        if fp_b < 900_000_000 and (tp0 + 6660.0) > now and len(reacq_list) < 6:
                            reacq_list.append((tp0 + 5280.0, tp0 + 6660.0, fp_b))
            if reacq_list:
                _log(f"Restored {len(reacq_list)} pending consecutive-orbit re-acquisition window(s) from saved passes")
            setattr(args, "_reacq_windows", reacq_list)
        reacq_list[:] = [w for w in reacq_list if w[1] > now]
        active_reacq = next((w for w in reacq_list if w[0] <= now < w[1]), None)

        if active_reacq is None and (now >= next_cl_start + cl_win_s or cl_passes_done >= 3):
            if cl_passes_done > 0:
                cluster_idx += 1
                _update_solution_and_status(force_solve=True)
            cl_passes_done = 0
            while next_cl_start + cl_win_s <= now or next_cl_start <= now:
                next_cl_start += cl_int_s
            _log(f"Next LEO plane window #{cluster_idx} in {(next_cl_start - now) / 60.0:.1f} min")

        in_leo_win = (active_reacq is not None) or (next_cl_start <= now < (next_cl_start + cl_win_s))
        if in_leo_win and now >= cooldown_until:
            sb_rot = int(getattr(args, "_sb_rot", 0))
            setattr(args, "_sb_rot", sb_rot + 1)
            f_probe = int(active_reacq[2]) if active_reacq is not None else sentry_bands[sb_rot % len(sentry_bands)]
            is_vhf_uhf_p = f_probe < 900_000_000
            dwell_p = 8.0 if is_vhf_uhf_p else 4.0
            gain_p = 32.8 if is_vhf_uhf_p else 49.6
            try:
                iq_p, ts_p = capture_iq(f_probe, 2_048_000, gain_p, dwell_p, "sentry")
                sdr_fail_streak = 0
                probe_b = extract_leo_bursts_anyband(iq_p, ts_p, f_probe, 2_048_000)
                del iq_p
                best_snr = max((float(b["cw_snr_db"]) for b in probe_b), default=0.0)
                min_n_trig = 5 if is_vhf_uhf_p else 3
                min_snr_trig = 13.5 if is_vhf_uhf_p else 16.0
                if len(probe_b) >= min_n_trig and best_snr >= min_snr_trig:
                    p_idx_use = len(list(out_dir.glob(f"pass_c{cluster_idx:02d}_p*.json")))
                    _log(f"Sentry triggered on {f_probe / 1e6:.3f}MHz (n={len(probe_b)}, max_cw={best_snr:.1f}dB) -> capturing pass c{cluster_idx:02d}_p{p_idx_use:02d}")
                    lock_path: pathlib.Path | None = None
                    try:
                        if allow_tx and not is_vhf_uhf_p:
                            p_dev = find_flipper_port(port)
                            if getattr(args, "serial_lock_dir", None):
                                ld = pathlib.Path(args.serial_lock_dir)
                                ld.mkdir(parents=True, exist_ok=True)
                                lock_path = ld / f"lock_{p_dev}.lock"
                                lock_path.write_text(str(time.time()), encoding="utf-8")
                            pilots, bursts = capture_leo_pass_segments(
                                f_probe, int(args.segments), float(args.seg_seconds), gain_db=gain_p, allow_tx=True, port=p_dev, initial_bursts=probe_b, tag_prefix="cp"
                            )
                            last_ppm = float(pilots[-1]["ppm"])
                        else:
                            raise RuntimeError("passive_ppm_mode")
                    except Exception as fz_exc:
                        if str(fz_exc) != "passive_ppm_mode":
                            _log(f"Pilot fallback to ppm={last_ppm:.4f} ({fz_exc})")
                        pw_camp = float(pw_arg) if pw_arg is not None else (0.0 if is_vhf_uhf_p else 35.0)
                        pilots, bursts = capture_leo_pass_segments(
                            f_probe, int(args.segments), float(args.seg_seconds), gain_db=gain_p, allow_tx=False, fixed_ppm=last_ppm, prewarm_seconds=pw_camp, initial_bursts=probe_b, tag_prefix="cp"
                        )
                    finally:
                        if lock_path is not None:
                            with contextlib.suppress(Exception):
                                lock_path.unlink()

                    pass_out = out_dir / f"pass_c{cluster_idx:02d}_p{p_idx_use:02d}.json"
                    _atomic_write_json(pass_out, {"leo_arc": {"band_hz": f_probe, "pilots": pilots, "bursts": bursts}})
                    if active_reacq is not None:
                        with contextlib.suppress(ValueError):
                            reacq_list.remove(active_reacq)
                    else:
                        cl_passes_done += 1
                    if is_vhf_uhf_p and len(reacq_list) < 6:
                        reacq_list.append((ts_p + 5280.0, ts_p + 6660.0, f_probe))
                        _log(f"Scheduled consecutive-orbit re-acquisition on {f_probe / 1e6:.3f}MHz in 88-111 min")
                    cooldown_until = time.time() + 195.0
                    _log(f"Saved {pass_out.name}: bursts={len(bursts)} pilots={len(pilots)}")
                    _update_solution_and_status(force_solve=(len(list(out_dir.glob("pass_c*_p*.json"))) >= 2))
                    continue
            except Exception as exc:
                _log(f"Sentry/capture error: {exc}")
                sdr_fail_streak += 1
                if sdr_fail_streak >= 3 and (time.time() - last_usb_reset) >= 1800.0:
                    last_usb_reset = time.time()
                    _log(f"SDR failed {sdr_fail_streak} consecutive captures; restarting USB device: {_restart_rtl_usb_device()}")
                    surv_session_id = int(round(time.time()))

        next_wake = min(t_end, next_hf_t)
        if in_leo_win:
            next_wake = min(next_wake, max(now + 22.0, cooldown_until))
        else:
            nxt_r = min((w[0] for w in reacq_list if w[0] > now), default=next_cl_start)
            next_wake = min(next_wake, next_cl_start, nxt_r)
        time.sleep(max(1.0, min(30.0, next_wake - time.time())))

    st_final = _update_solution_and_status(force_solve=True)
    _log("Completed survey campaign.")
    return st_final


def solve_selftest(_args: argparse.Namespace) -> dict:
    """Verify source invariants and closed-loop forward-model algebraic recovery across synthetic test cases."""
    src_tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    bad_docs: list[str] = []
    n_top_defs = 0
    top_body_set = set(src_tree.body)
    for node_s in ast.walk(src_tree):
        if isinstance(node_s, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc_s = ast.get_docstring(node_s, clean=False)
            if isinstance(node_s, ast.Module) or node_s in top_body_set:
                if node_s in top_body_set:
                    n_top_defs += 1
                if doc_s is None or not doc_s.strip():
                    bad_docs.append(f"missing:{getattr(node_s, 'name', 'module')}")
            if doc_s is not None and "\n" in doc_s.strip():
                bad_docs.append(f"multiline:{getattr(node_s, 'name', 'module')}")
    seen_bind: dict[str, int] = {}
    dup_bind: list[str] = []
    for node_b in src_tree.body:
        if isinstance(node_b, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b_names = [node_b.name]
        elif isinstance(node_b, ast.Assign):
            b_names = [x.id for t in node_b.targets for x in ast.walk(t) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)]
        elif isinstance(node_b, ast.AnnAssign) and isinstance(node_b.target, ast.Name):
            b_names = [node_b.target.id]
        else:
            continue
        for nm_b in b_names:
            if nm_b in seen_bind:
                dup_bind.append(f"{nm_b}:{seen_bind[nm_b]}:{node_b.lineno}")
            seen_bind[nm_b] = node_b.lineno
    ok_docstrings = not bad_docs
    ok_bindings = not dup_bind

    rng = np.random.default_rng(42)
    f_ref = 1_626_416_666.67

    # Single-pass multi-channel Keplerian gravimetry unit check
    lat_g = 34.08
    t_arc = np.linspace(-95.0, 105.0, 54)
    f_syn, _ = eci_rotating_doppler(t_arc, math.radians(lat_g), 0.04, 780.0, -1850.0, f_ref, lat_g, inc_deg=86.4)
    ch_mult = [1.0, (f_ref - 166_666.67) / f_ref, (f_ref - 333_333.33) / f_ref]
    bursts = [
        {"t": float(1_704_330_600.0 + tv), "f_raw_hz": float(fv * ch_mult[i % 3] + rng.normal(0.0, 7.5)), "cw_snr_db": 24.0}
        for i, (tv, fv) in enumerate(zip(t_arc, f_syn))
    ]
    tr = fit_tracks_and_invert_orbit(bursts, lat_g)["tracks"][0]
    ok_grav = (tr["n_bursts"] >= 50) and (abs(tr["gm_ratio"] - 1.0) < 0.02) and (abs(tr["spherical_free_altitude_km"] - 780.0) < 35.0)

    # Closed-loop synthetic cold-start unit checks across orbital and sky-only configurations
    band_grid = [24.8, 25.9, 26.5, 27.185, 28.4, 29.6, 31.3, 35.5]

    def _synth_chapman_epoch(ts_ep: float, lat_s: float, lon_s: float) -> dict:
        m_val, _, _ = chapman_muf_grid(ts_ep, np.array([lat_s]), np.array([lon_s]))
        muf_true = float(m_val[0, 0])
        return {
            "utc": ts_ep,
            "bands": [
                {"f_mhz": fm, "floor_db": 54.0, "pll_locked": True, "p95_excess_db": round(5.5 / (1.0 + math.exp((fm - muf_true) / 0.45)) + 0.8, 2)}
                for fm in band_grid
            ],
        }

    cases = [
        {"site": "synth_unit_01_asc_dusk_780km_11p", "lat": 34.08, "lon": -107.62, "t1": 1_704_329_400.0, "t2": 1_704_331_200.0, "t_aux": 1_704_288_000.0, "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_02_desc_dusk_780km_11p", "lat": 48.14, "lon": 11.58, "t1": 1_700_063_400.0, "t2": 1_700_065_200.0, "t_aux": 1_700_024_400.0, "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": True},
        {"site": "synth_unit_03_south_1050km_12p", "lat": -41.29, "lon": 174.78, "t1": 1_704_359_400.0, "t2": 1_704_361_500.0, "t_aux": 1_704_316_200.0, "n_pearls": 12, "h_km": 1050.0, "inc_deg": 87.9, "descending": False},
        {"site": "synth_unit_04_midinc_550km_53deg_11p", "lat": 35.68, "lon": 139.69, "t1": 1_704_327_600.0, "t2": 1_704_329_400.0, "t_aux": 1_704_360_000.0, "n_pearls": 11, "h_km": 550.0, "inc_deg": 53.0, "descending": False},
        {"site": "synth_unit_05_two_plane_south_780km_11p", "lat": -33.45, "lon": -70.67, "t1": 1_704_325_800.0, "t2": 1_704_327_600.0, "t_aux": 1_704_293_400.0, "t_plane2": 1_704_340_200.0, "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_06_hf_muted_multiband_780km_11p", "lat": 39.74, "lon": -104.99, "t1": 1_704_315_000.0, "t2": 1_704_316_800.0, "t_aux": 1_704_358_200.0, "hf_deaf_multiband": True, "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_07_equinox_nosat_galactic", "lat": 40.01, "lon": -105.27, "t1": 1_710_921_600.0, "t2": 1_710_923_400.0, "t_aux": 1_710_964_800.0, "no_satellites": True, "natural_only": True, "hf_active_24h": True, "n_pearls": 0, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_08_south_nosat_galactic", "lat": -42.88, "lon": 147.33, "t1": 1_704_315_000.0, "t2": 1_704_316_800.0, "t_aux": 1_704_358_200.0, "no_satellites": True, "natural_only": True, "hf_active_24h": False, "n_pearls": 0, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_09_nosat_natural_stack", "lat": 52.10, "lon": -21.90, "t1": 1_704_300_000.0, "t2": 1_704_301_800.0, "t_aux": 1_704_343_200.0, "no_satellites": True, "natural_only": True, "strict_natural_stack": True, "n_pearls": 0, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_10_nosat_nopilot_stack", "lat": 30.27, "lon": -97.74, "t1": 1_704_300_000.0, "t2": 1_704_301_800.0, "t_aux": 1_704_343_200.0, "no_satellites": True, "no_pilot": True, "stacked_nosat_sdr": True, "n_pearls": 0, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
        {"site": "synth_unit_11_nopilot_thermal_ramp_11p", "lat": 38.72, "lon": -9.14, "t1": 1_704_301_200.0, "t2": 1_704_303_000.0, "t_aux": 1_704_265_200.0, "no_pilot": True, "thermal_drift_hz_s": 3.2, "uncal_offset_hz": 54_000.0, "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False},
    ]

    lats_st = np.linspace(-80.0, 80.0, 641)
    lst_grid_st, t_ant_map_st = _galactic_synchrotron_sky_map(lats_st)

    bench_results = []
    all_ok = ok_grav
    for c in cases:
        no_sats_c = bool(c.get("no_satellites", False))
        no_pilot_c = bool(c.get("no_pilot", False))
        nat_only_c = bool(c.get("natural_only", False))
        with tempfile.TemporaryDirectory(prefix="bf_st_") as td:
            pass_files = []
            if not no_sats_c:
                _, _, _, om_syn, raan_dot_syn = j2_secular_rates(c["h_km"], c["inc_deg"])
                inc_r = math.radians(c["inc_deg"])
                t_pearl = 2.0 * math.pi / om_syn / c["n_pearls"]
                rc_s, u0_base = orbital_tangent_seed(c["lat"], c["inc_deg"], 1 if c["descending"] else 0)
                raan_base = rc_s + (-0.04 if c["descending"] else +0.04)
                plane_starts = [(c["t1"], raan_base, u0_base)]
                if "t_plane2" in c:
                    plane_starts.append((c["t_plane2"], raan_base + 0.03, u0_base + 0.17))
                th_drift = float(c.get("thermal_drift_hz_s", 0.0))
                uncal_df = float(c.get("uncal_offset_hz", 0.0))
                for p_idx, (t_p0, r_b_p, u_b_p) in enumerate(plane_starts):
                    for idx_m, m_slot in enumerate((0, 2, 5)):
                        du = -m_slot * (2.0 * math.pi / c["n_pearls"])
                        t_center_m = m_slot * t_pearl / max(0.85, 1.0 - ((OMEGA_EARTH - raan_dot_syn) * math.cos(inc_r)) / om_syn)
                        t_rel = t_center_m + np.linspace(-75.0, 80.0, 38)
                        fp, _ = eci_rotating_doppler(t_rel, u_b_p + du, r_b_p, c["h_km"], -1500.0 + uncal_df + 350.0 * idx_m - 220.0 * p_idx, f_ref, c["lat"], inc_deg=c["inc_deg"])
                        fp_drifted = fp + th_drift * (t_rel - float(np.mean(t_rel)))
                        pf = pathlib.Path(td) / f"p{p_idx}_{idx_m}.json"
                        pf.write_text(json.dumps({
                            "pilots": ([] if no_pilot_c else [{"t": t_p0, "ppm": 0.0}, {"t": t_p0 + 5000.0, "ppm": 0.0}]),
                            "bursts": [{"t": float(t_p0 + tv), "f_raw_hz": float(fv * ch_mult[k % 2] + rng.normal(0.0, 8.0))} for k, (tv, fv) in enumerate(zip(t_rel, fp_drifted))],
                        }), encoding="utf-8")
                        pass_files.append(str(pf))
            sf = pathlib.Path(td) / "survey.json"
            if no_sats_c:
                ep_list = []
                hi_list = []
                i_lat_st = int(np.argmin(np.abs(lats_st - c["lat"])))
                sl_st, cl_st = math.sin(math.radians(c["lat"])), math.cos(math.radians(c["lat"]))
                n_steps_st = 96 if (c.get("strict_natural_stack") or c.get("stacked_nosat_sdr")) else (24 if not c.get("hf_active_24h") else 12)
                dt_st = 86400.0 / float(n_steps_st)
                rng_st_loc = np.random.default_rng(2026) if (c.get("strict_natural_stack") or c.get("stacked_nosat_sdr")) else rng
                for k_hr in range(n_steps_st):
                    ts_e = c["t1"] + k_hr * dt_st
                    gmst_r, ra_s, s_ds, s_da, *_ = j2000_solar_gmst(ts_e)
                    gmst_r, ra_s, s_ds, s_da = float(gmst_r), float(ra_s), float(s_ds), float(s_da)
                    tau_loc = gmst_r + math.radians(c["lon"]) - ra_s + math.pi
                    c_ds, c_da = math.sqrt(max(0.0, 1.0 - s_ds * s_ds)), math.sqrt(max(0.0, 1.0 - s_da * s_da))
                    sh_a = sl_st * s_da + cl_st * c_da * math.cos(tau_loc - 0.5 * math.pi)
                    sh_s = sl_st * s_ds + cl_st * c_ds * math.cos(tau_loc - math.pi)
                    chi_d = math.degrees(math.acos(max(-1.0, min(1.0, sh_s))))
                    lst_loc = (gmst_r + math.radians(c["lon"])) % (2.0 * math.pi)
                    t_gal = float(np.interp(lst_loc, lst_grid_st, t_ant_map_st[i_lat_st], period=2.0 * math.pi))
                    if c.get("strict_natural_stack"):
                        cna_v = 2.6 * ((max(0.0, math.cos(math.radians(min(110.0, chi_d))) + 0.107) ** 1.3) / (1.0 + math.exp((chi_d - 96.14) / 1.1))) + float(rng_st_loc.normal(0.0, 0.04))
                        g74 = 10.0 * math.log10(1.0 + 0.85 * t_gal) - 8.2 + float(rng_st_loc.normal(0.0, 0.04))
                        g151 = 0.42 * t_gal - 1.1 + float(rng_st_loc.normal(0.0, 0.03))
                        g408 = 0.18 * t_gal - 0.4 + float(rng_st_loc.normal(0.0, 0.02))
                        fc1_v = 2750.0 - 980.0 / (1.0 + math.exp(-(chi_d - 96.5) / 1.3)) + float(rng_st_loc.normal(0.0, 18.0))
                        # Inject synthetic 1,090 MHz traffic and uncorrelated 49 MHz noise to test --natural-only and coherence gating
                        ep_list.append({
                            "utc": ts_e,
                            "bands": [],
                            "riometer_cna_db": round(cna_v, 3),
                            "vlf_tweek": {"fc1_hz": round(fc1_v, 1), "strokes": 18},
                            "galactic_dicke": {"diff_db": round(float(rng_st_loc.normal(0.0, 1.8)), 3), "diff_74_db": round(g74, 3), "diff_151_db": round(g151, 3), "diff_408_db": round(g408, 3)},
                            "lband_1090m": {"frames_8s": int(40 + 35 * math.cos(tau_loc + 1.9))},
                        })
                    elif c.get("stacked_nosat_sdr"):
                        ppm_drift = 4.2 * math.sin(2.0 * math.pi * k_hr / float(n_steps_st))
                        _, dm_pt, _ = chapman_muf_grid(ts_e, np.array([c["lat"]]), np.array([c["lon"]]))
                        df_iono = 0.55 * float(dm_pt[0, 0]) + float(rng_st_loc.normal(0.0, 0.06))
                        cna_v = 2.2 * ((max(0.0, math.cos(math.radians(min(110.0, chi_d))) + 0.107) ** 1.3) / (1.0 + math.exp((chi_d - 96.14) / 1.1))) + float(rng_st_loc.normal(0.0, 0.05))
                        tau_dec_ms = 240.0 * math.exp(-1.65 * max(0.0, sh_a) + float(rng_st_loc.normal(0.0, 0.08)))
                        fm_pings = int(rng_st_loc.poisson(max(0.5, 2.0 + 14.0 * (0.72 * max(0.0, sh_a) + 0.28 * max(0.0, sh_s)))))
                        g74 = 10.0 * math.log10(1.0 + 0.85 * t_gal) - 8.2 + float(rng_st_loc.normal(0.0, 0.05))
                        g151 = 0.42 * t_gal - 1.1 + float(rng_st_loc.normal(0.0, 0.03))
                        ep_list.append({
                            "utc": ts_e,
                            "bands": [],
                            "riometer_cna_db": round(cna_v, 3),
                            "local_lo_refs": [
                                {"f_hz": round(96_500_000.0 * (1.0 + ppm_drift * 1.0e-6), 3), "snr_db": 35.0},
                                {"f_hz": round(446_500_000.0 * (1.0 + ppm_drift * 1.0e-6), 3), "snr_db": 32.0},
                            ],
                            "hf_skywave_carriers": [
                                {"f_hz": round((27_185_000.0 + df_iono) * (1.0 + ppm_drift * 1.0e-6), 3), "snr_db": 22.0},
                                {"f_hz": round((26_510_000.0 + df_iono) * (1.0 + ppm_drift * 1.0e-6), 3), "snr_db": 20.5},
                            ],
                            "vhf_meteor_fm": {"pings": fm_pings, "median_decay_ms": round(max(12.0, tau_dec_ms), 2), "decay_samples": max(2, fm_pings // 2)},
                            "galactic_dicke": {"diff_74_db": round(g74, 3), "diff_151_db": round(g151, 3)},
                        })
                    else:
                        m50 = int(rng.poisson(max(0.3, 1.2 + 9.5 * (0.72 * max(0.0, sh_a) + 0.28 * max(0.0, sh_s)))))
                        diff_gal = 10.0 * math.log10(1.0 + 0.85 * t_gal) - 10.8 + float(rng.normal(0.0, 0.07))
                        bands_e = _synth_chapman_epoch(ts_e, c["lat"], c["lon"])["bands"] if c.get("hf_active_24h") else [{"f_mhz": fm, "floor_db": 55.0, "pll_locked": True, "p95_excess_db": 0.45, "p99_excess_db": 0.75, "bins_above_6db": 0} for fm in band_grid]
                        ep_list.append({
                            "utc": ts_e,
                            "bands": bands_e,
                            "vhf_meteor_50m": {"ping_frames_6db": m50, "max_ping_db": 8.2},
                            "galactic_dicke": {"fl_49_db": round(56.0 + diff_gal, 3), "fl_446_db": 56.0, "diff_db": round(diff_gal, 3)},
                        })
                sf.write_text(json.dumps({"ionosphere_epochs": ep_list, "hi_21cm_epochs": hi_list}), encoding="utf-8")
            elif c.get("hf_deaf_multiband"):
                ep_list = []
                for k_hr in range(20):
                    ts_e = c["t1"] + k_hr * 3600.0
                    tau_loc = float(local_solar_hour_angle(ts_e, c["lon"]))
                    g_a = _diurnal_1090_template(np.array([tau_loc]))[0]
                    g_m = 0.70 * math.cos(tau_loc - (6.0 / 12.0) * math.pi) + 0.30 * math.cos(tau_loc - math.pi)
                    f1090 = int(rng.poisson(max(0.4, math.exp(2.4 + 1.35 * g_a) - 1.0)))
                    m50 = int(rng.poisson(max(0.2, 4.0 + 3.0 * g_m)))
                    sso_hit = 1 if math.cos(2.0 * (tau_loc - (8.75 / 12.0) * math.pi)) >= 0.88 else 0
                    ep_list.append({
                        "utc": ts_e,
                        "bands": [{"f_mhz": fm, "floor_db": 55.0, "pll_locked": True, "p95_excess_db": 0.45, "p99_excess_db": 0.75, "bins_above_6db": 0} for fm in band_grid],
                        "vhf_meteor_50m": {"ping_frames_6db": m50, "max_ping_db": 7.5},
                        "vhf_sso_137m": {"moving_tracks": sso_hit, "best_snr_db": (9.4 if sso_hit else 0.0), "df_dt_hz_s": (-28.0 if sso_hit else 0.0)},
                        "lband_1090m": {"frames_8s": f1090, "rate_hz": round(f1090 / 8.0, 3)},
                    })
                sf.write_text(json.dumps({"ionosphere_epochs": ep_list}), encoding="utf-8")
            else:
                sf.write_text(json.dumps({"ionosphere_epochs": [_synth_chapman_epoch(c["t_aux"], c["lat"], c["lon"]), _synth_chapman_epoch(c["t1"], c["lat"], c["lon"]), _synth_chapman_epoch(c["t2"], c["lat"], c["lon"])]}), encoding="utf-8")
            bc = solve_locate(argparse.Namespace(survey_json=str(sf), passes=pass_files, natural_only=nat_only_c, no_satellites=no_sats_c, no_pilot=no_pilot_c))

        dlon = abs(((bc["map_lon_deg"] - c["lon"] + 180.0) % 360.0) - 180.0)
        dlat = abs(bc["map_lat_deg"] - c["lat"])
        if no_sats_c:
            dist_err_km = float(geodesic_distance_km(bc["map_lat_deg"], bc["map_lon_deg"], c["lat"], c["lon"]))
            if c.get("strict_natural_stack"):
                case_ok = (bc["leo_coplanar"]["clusters_used"] == 0) and (dist_err_km <= 35.0) and (bc["hemisphere_probability"] >= 0.999) and ("lband_1090m_diurnal" not in bc["stacked_layers"])
            elif c.get("stacked_nosat_sdr"):
                case_ok = (bc["leo_coplanar"]["clusters_used"] == 0) and (dist_err_km <= 35.0) and (bc["hemisphere_probability"] >= 0.999) and ("hf_skywave_terminator_doppler" in bc["stacked_layers"]) and ("vhf_meteor_diffusion_decay" in bc["stacked_layers"])
            else:
                lat_tol = 3.0 if c.get("hf_active_24h") else 4.5
                lon_tol = 4.5 if c.get("hf_active_24h") else 5.5
                case_ok = (bc["leo_coplanar"]["clusters_used"] == 0) and (dlat <= lat_tol) and (dlon <= lon_tol) and (bc["hemisphere_probability"] >= 0.98)
            rec_orb = [0, 0.0, 0.0]
        else:
            exp_cl = 2 if "t_plane2" in c else 1
            hemi_req = 0.55 if c.get("hf_deaf_multiband") else 0.95
            case_ok = (
                (bc["leo_coplanar"]["fitted_n_pearls"] == c["n_pearls"])
                and (bc["leo_coplanar"]["clusters_used"] == exp_cl)
                and (dlat <= (1.5 if exp_cl == 2 else 2.5))
                and (dlon <= 7.5)
                and (bc["hemisphere_probability"] >= hemi_req)
            )
            rec_orb = [bc["leo_coplanar"]["fitted_n_pearls"], bc["leo_coplanar"]["fitted_h_km"], bc["leo_coplanar"]["fitted_inc_deg"]]
        all_ok = all_ok and case_ok
        bench_results.append({
            "site": c["site"],
            "true_lat_lon": [c["lat"], c["lon"]],
            "map_lat_lon": [bc["map_lat_deg"], bc["map_lon_deg"]],
            "clusters_used": bc["leo_coplanar"]["clusters_used"],
            "hemisphere_probability": bc["hemisphere_probability"],
            "recovered_pearls_h_inc": rec_orb,
            "ok": bool(case_ok),
        })

    # Synthetic unit checks for locate, origin, array, SLAM, crystal deskewing, sense modes, and cosmography
    with tempfile.TemporaryDirectory(prefix="bf_inv_") as td_inv:
        clk_err_s = -19_380.0
        t_sso_true = 1_704_338_400.0
        rc_d, u0_d = orbital_tangent_seed(39.74, 98.7, 0)
        t_arc_s = np.linspace(0.0, 50.0, 35)
        f_sso_syn, _ = eci_rotating_doppler(t_arc_s, u0_d - 0.02, rc_d, 825.0, 420.0, 137_500_000.0, 39.74, inc_deg=98.7)
        clk_eps = []
        for k_h in range(0, 16, 2):
            ts_true = 1_704_309_600.0 + k_h * 3600.0
            ep_c = _synth_chapman_epoch(ts_true, 39.74, -104.99)
            ep_c["utc"] = ts_true + clk_err_s
            if k_h == 8:
                ep_c["vhf_sso_137m"] = {
                    "moving_tracks": 1, "best_snr_db": 12.5, "df_dt_hz_s": -32.0,
                    "sso_arc": {"t_utc": [float(t_sso_true + clk_err_s + tv) for tv in t_arc_s], "f_hz": [float(fv + rng.normal(0.0, 3.5)) for fv in f_sso_syn]},
                }
            clk_eps.append(ep_c)
        p_clk_f = pathlib.Path(td_inv) / "clk.json"
        p_clk_f.write_text(json.dumps({"ionosphere_epochs": clk_eps}), encoding="utf-8")
        res_clk = solve_locate(argparse.Namespace(survey_json=str(p_clk_f), passes=[], lat=39.74, lon=-104.99, no_satellites=False, natural_only=False, reference_date=""))
        clk_err_resid = abs(float(res_clk["map_clock_offset_seconds"]) - (-clk_err_s))
        eph_chk = solve_locate(argparse.Namespace(lat=39.74, lon=-104.99, ephem=True))
        ok_clock = clk_err_resid <= 600.0 and "v_obs_lsr_proj_kms" in eph_chk

        rc_m, u0_m = orbital_tangent_seed(48.14, 97.55, 0)
        t_c_arc = np.linspace(-90.0, 90.0, 60)
        f_cube, _ = eci_rotating_doppler(t_c_arc, u0_m, rc_m + 0.06, 540.0, 1200.0, 436_750_000.0, 48.14, inc_deg=97.55)
        p_ori_sat = pathlib.Path(td_inv) / "ori_sat.json"
        p_ori_sat.write_text(json.dumps({"sso_arc": {"t_utc": [float(1_704_320_000.0 + tv) for tv in t_c_arc], "f_hz": [float(fv + rng.normal(0.0, 2.5)) for fv in f_cube]}}), encoding="utf-8")
        res_osat = solve_origin(argparse.Namespace(input_file=str(p_ori_sat), lat=48.14, lon=11.58, freq_mhz=None, rate_hz=2_048_000, no_pilot=False))
        p_ori_grav = pathlib.Path(td_inv) / "ori_grav.json"
        p_ori_grav.write_text(json.dumps({"bursts": bursts}), encoding="utf-8")
        res_ograv = solve_origin(argparse.Namespace(input_file=str(p_ori_grav), lat=lat_g, lon=None, no_pilot=True))
        ok_ori_sat = (
            res_osat["classification"] == "SPACEBORNE_ORBITAL"
            and res_osat["orbital_regime"] == "SUN_SYNCHRONOUS_LEO"
            and abs(float(res_osat["altitude_km"]) - 540.0) <= 65.0
            and abs(float(res_osat["subsat_tca_lat_deg"]) - 48.14) <= 2.0
            and len(res_ograv.get("tracks", [])) >= 1
        )

        r_e0, r_i0 = MEAN_EARTH_R_KM, MEAN_EARTH_R_KM + F2_PEAK_KM
        th_sw = 1650.0 / r_e0
        s1_sw = math.sqrt(r_e0 ** 2 + r_i0 ** 2 - 2.0 * r_e0 * r_i0 * math.cos(0.5 * th_sw))
        s2_sw = math.sqrt(r_e0 ** 2 + r_i0 ** 2 - 2.0 * r_e0 * r_i0 * math.cos(0.25 * th_sw))
        dtau_true_ms = ((4.0 * s2_sw - 2.0 * s1_sw) / C_KMS) * 1000.0
        lat_mid, lon_mid = great_circle_destination(34.08, -107.62, 825.0, 90.0)
        lat_tx_true, lon_tx_true = great_circle_destination(34.08, -107.62, 1650.0, 90.0)
        sin_inc_sw = (r_e0 * math.sin(0.5 * th_sw)) / s1_sw
        ob_sw = (1.0 / math.sqrt(1.0 - sin_inc_sw ** 2)) / (1.0 / math.sqrt(1.0 - ((r_e0 * math.cos(math.radians(12.0))) / r_i0) ** 2))
        sw_eps = [{"utc": 1_704_300_000.0 + k_h * 3600.0, "open": bool(float(chapman_muf_grid(1_704_300_000.0 + k_h * 3600.0, np.array([lat_mid]), np.array([lon_mid]))[0][0, 0]) * ob_sw >= 26.8)} for k_h in range(24)]
        p_ori_sw = pathlib.Path(td_inv) / "ori_sw.json"
        p_ori_sw.write_text(json.dumps({"hf_skywave": {"f_mhz": 26.8, "multipath_delay_ms": round(dtau_true_ms, 4), "epochs": sw_eps}}), encoding="utf-8")
        res_osw = solve_origin(argparse.Namespace(input_file=str(p_ori_sw), lat=34.08, lon=-107.62, freq_mhz=None, rate_hz=2_048_000, no_pilot=True))
        ok_ori_sw = (
            res_osw["classification"] == "SKYWAVE_OTH_TERRESTRIAL"
            and abs(float(res_osw["estimated_range_km"]) - 1650.0) <= 120.0
            and abs(float(res_osw["estimated_origin_lat_deg"]) - lat_tx_true) <= 3.6
            and abs(((float(res_osw["estimated_origin_lon_deg"]) - lon_tx_true + 180.0) % 360.0) - 180.0) <= 3.6
        )

        st_coords = [(38.43, -79.84), (53.23, -2.30), (35.24, -116.79), (18.34, -66.75)]
        fs_arr, n_arr = 20_000.0, 8000
        base_burst = sum(amp_i * np.exp(-0.5 * ((np.arange(n_arr) - pk_i) / 14.0) ** 2) for pk_i, amp_i in ((3600, 14.0), (3950, 9.5), (4420, 12.0)))
        t0_arr = 1_704_320_000.0
        gmst_ar = float(j2000_solar_gmst(t0_arr)[0])
        ra_tr, dec_tr = math.radians(83.63), math.radians(22.01)
        lon_ece_tr = ra_tr - gmst_ar
        s_hat_tr = np.array([math.cos(dec_tr) * math.cos(lon_ece_tr), math.cos(dec_tr) * math.sin(lon_ece_tr), math.sin(dec_tr)])
        r_arr = [wgs84_ecef(la, lo) for la, lo in st_coords]
        pw_specs = []
        t_grid_a = np.arange(n_arr, dtype=np.float64) / fs_arr
        for idx_k, ((la, lo), rk) in enumerate(zip(st_coords, r_arr)):
            dt_k = -float(np.dot(rk - r_arr[0], s_hat_tr)) / C_MPS
            env_k = np.interp(t_grid_a - dt_k, t_grid_a, base_burst, left=0.0, right=0.0)
            sig_k = (0.4 + 2.5 * idx_k) * (np.sqrt(env_k + 0.2) * np.exp(1j * (2.0 * math.pi * (410.0 * idx_k) * t_grid_a + rng.uniform(0, 6.28))) + 0.15 * (rng.normal(size=n_arr) + 1j * rng.normal(size=n_arr)))
            p_j = pathlib.Path(td_inv) / f"pw_{idx_k}.json"
            p_j.write_text(json.dumps({"t0_utc": t0_arr, "rate_hz": fs_arr, "envelope": (np.abs(sig_k) ** 2).tolist()}), encoding="utf-8")
            pw_specs.append(f"{la},{lo},{p_j}")
        res_apw = solve_array(argparse.Namespace(stations=pw_specs, rate_hz=int(fs_arr)))
        ok_arr_pw = (
            res_apw["wavefront_regime"] == "EXTRASOLAR_PLANE_WAVE"
            and abs(((float(res_apw["ra_j2000_deg"]) - 83.63 + 180.0) % 360.0) - 180.0) <= 2.0
            and abs(float(res_apw["dec_j2000_deg"]) - 22.01) <= 2.0
        )

        p_tx_e = wgs84_ecef(36.20, -95.90, 0.0)
        d0_e = float(np.linalg.norm(r_arr[0] - p_tx_e))
        tr_specs = []
        for idx_k, ((la, lo), rk) in enumerate(zip(st_coords, r_arr)):
            dt_k = (float(np.linalg.norm(rk - p_tx_e)) - d0_e) / C_MPS
            env_k = np.interp(t_grid_a - dt_k, t_grid_a, base_burst, left=0.0, right=0.0) + rng.normal(0.0, 0.25, size=n_arr)
            p_j = pathlib.Path(td_inv) / f"tr_{idx_k}.json"
            p_j.write_text(json.dumps({"t0_utc": t0_arr, "rate_hz": fs_arr, "envelope": env_k.tolist()}), encoding="utf-8")
            tr_specs.append(f"{la},{lo},{p_j}")
        res_atr = solve_array(argparse.Namespace(stations=tr_specs, rate_hz=int(fs_arr)))
        ok_arr_tr = (
            res_atr["wavefront_regime"] == "TERRESTRIAL_EMITTER"
            and abs(float(res_atr["origin_lat_deg"]) - 36.20) <= 0.8
            and abs(float(res_atr["origin_lon_deg"]) - (-95.90)) <= 0.8
        )

        f0_m = 1_626_250_000.0
        st_leo = [(36.0, -82.0), (42.5, -73.0), (33.5, -90.0), (44.0, -86.0)]
        r_mid_m = wgs84_ecef(39.0, -82.5, 620_000.0)
        u_up_m = r_mid_m / np.linalg.norm(r_mid_m)
        u_e_m = np.array([-math.sin(math.radians(-82.5)), math.cos(math.radians(-82.5)), 0.0])
        u_n_m = np.cross(u_up_m, u_e_m)
        v_mid_m = math.sqrt(GM_EARTH / np.linalg.norm(r_mid_m)) * u_n_m
        dv_burn_true = 25.0 * u_n_m
        rm_mag = float(np.linalg.norm(r_mid_m))
        z2_m = (r_mid_m[2] / rm_mag) ** 2
        j2_m = 1.5 * WGS84_J2 * ((WGS84_A / rm_mag) ** 2)
        g_m0 = -(GM_EARTH / (rm_mag ** 3)) * np.array([r_mid_m[0] * (1 + j2_m * (1 - 5 * z2_m)), r_mid_m[1] * (1 + j2_m * (1 - 5 * z2_m)), r_mid_m[2] * (1 + j2_m * (3 - 5 * z2_m))])
        j_m0 = -(GM_EARTH / (rm_mag ** 3)) * (v_mid_m - 3.0 * (float(np.dot(r_mid_m, v_mid_m)) / (rm_mag ** 2)) * r_mid_m)
        tau_m_v = np.linspace(-65.0, 65.0, 45)
        fdoa_specs = []
        for idx_k, (la, lo) in enumerate(st_leo):
            rk0 = wgs84_ecef(la, lo)
            th_v = OMEGA_EARTH * tau_m_v
            rx, ry = rk0[0] * np.cos(th_v) - rk0[1] * np.sin(th_v), rk0[0] * np.sin(th_v) + rk0[1] * np.cos(th_v)
            r_ob = np.stack([rx, ry, np.full_like(tau_m_v, rk0[2])], axis=1)
            v_ob = np.stack([-OMEGA_EARTH * ry, OMEGA_EARTH * rx, np.zeros_like(tau_m_v)], axis=1)
            tc = tau_m_v[:, None]
            wv_t, wr_t = 0.5 * (1.0 + np.tanh(tc / 4.0)), 0.5 * (tc + 4.0 * np.log(np.cosh(tc / 4.0)))
            rs = r_mid_m[None, :] + v_mid_m[None, :] * tc + 0.5 * g_m0[None, :] * (tc ** 2) + (1.0 / 6.0) * j_m0[None, :] * (tc ** 3) + wr_t * dv_burn_true[None, :]
            vs = v_mid_m[None, :] + g_m0[None, :] * tc + 0.5 * j_m0[None, :] * (tc ** 2) + wv_t * dv_burn_true[None, :]
            rd = np.sum((rs - r_ob) * (vs - v_ob), axis=1) / np.linalg.norm(rs - r_ob, axis=1)
            fk_sim = f0_m * (1.0 - rd / C_MPS) + 18_000.0 * idx_k + rng.normal(0.0, 1.5, size=len(tau_m_v))
            p_f = pathlib.Path(td_inv) / f"fd_{idx_k}.json"
            p_f.write_text(json.dumps({"f_nom_hz": f0_m, "track": [{"t": float(t0_arr + tv), "f_hz": float(fv)} for tv, fv in zip(tau_m_v, fk_sim)]}), encoding="utf-8")
            fdoa_specs.append(f"{la},{lo},{p_f}")
        res_afd = solve_array(argparse.Namespace(stations=fdoa_specs, freq_mhz=1626.25, rate_hz=48000))
        ok_arr_fd = res_afd["maneuver_detected"] is True and abs(float(res_afd["altitude_km"]) - 620.0) <= 15.0 and abs(float(res_afd["estimated_delta_v_mps"]) - 25.0) <= 3.5

        fs_oc = 200.0
        t_oc = np.arange(int(64.0 * fs_oc), dtype=np.float64) / fs_oc
        f_rf_oc = 14_000_000.0
        f_b_true = math.sqrt(9.80665 * f_rf_oc / (math.pi * C_MPS))
        df_c_true = 2.0 * f_rf_oc * (0.65 / C_MPS)
        iq_oc = 8.0 * np.exp(2j * math.pi * 12.4 * t_oc) + 1.6 * np.exp(2j * math.pi * (12.4 + f_b_true + df_c_true) * t_oc) + 0.7 * np.exp(2j * math.pi * (12.4 - f_b_true + df_c_true) * t_oc) + 0.08 * (rng.normal(size=len(t_oc)) + 1j * rng.normal(size=len(t_oc)))
        p_oc = pathlib.Path(td_inv) / "ocean.cf32"
        iq_oc.astype(np.complex64).tofile(p_oc)
        res_soc = solve_sense(argparse.Namespace(mode="bragg", iq_file=str(p_oc), freq_mhz=14.0, rate_hz=int(fs_oc)))
        ok_sense_oc = abs(float(res_soc["radial_ocean_current_mps"]) - 0.65) <= 0.12 and float(res_soc["approaching_to_receding_db"]) > 3.0

        ep_lat_t, ep_lon_t, t_airburst, v_agw_t = 19.40, -155.30, 1_704_310_000.0, 0.54
        sh_st = [(21.31, -157.86), (19.72, -155.08), (22.09, -159.52), (20.79, -156.33)]
        t_sh_v = np.linspace(0.0, 1800.0, 901)
        sh_specs = []
        for idx_k, (sla, slo) in enumerate(sh_st):
            t_arr_k = math.hypot(geodesic_distance_km(ep_lat_t, ep_lon_t, sla, slo), 250.0) / v_agw_t
            u_nw = (t_sh_v - t_arr_k) / 28.0
            f_nw = 15_000_000.0 - 2.4 * u_nw * np.exp(-0.5 * u_nw * u_nw) + rng.normal(0.0, 0.08, size=len(t_sh_v))
            p_sh = pathlib.Path(td_inv) / f"sh_{idx_k}.json"
            p_sh.write_text(json.dumps({"f_nom_hz": 15e6, "track": [{"t": float(t_airburst + tv), "f_hz": float(fv)} for tv, fv in zip(t_sh_v, f_nw)]}), encoding="utf-8")
            sh_specs.append(f"{sla},{slo},{p_sh}")
        res_ssh = solve_sense(argparse.Namespace(mode="shock", stations=sh_specs, rate_hz=48000))
        ok_sense_sh = abs(float(res_ssh["epicenter_lat_deg"]) - ep_lat_t) <= 0.6 and abs(float(res_ssh["epicenter_lon_deg"]) - ep_lon_t) <= 0.6 and abs(float(res_ssh["propagation_speed_mps"]) - 540.0) <= 45.0

        fl_zen_la, fl_zen_lo, t_fl_x = 12.0, -45.0, 1_704_320_600.0
        a10_true = 11500.0 * math.sqrt(5.0e-5)
        s_sun_v = np.array([math.cos(math.radians(fl_zen_la)) * math.cos(math.radians(fl_zen_lo)), math.cos(math.radians(fl_zen_la)) * math.sin(math.radians(fl_zen_lo)), math.sin(math.radians(fl_zen_la))])
        fl_sts = [(-8.05, -34.88, 15.0), (14.72, -17.46, 18.0), (28.46, -16.25, 14.0), (38.72, -9.14, 12.0), (18.47, -66.11, 21.0), (35.68, 139.69, 15.0)]
        t_fl_grid = t_fl_x + np.linspace(-480.0, 480.0, 97)
        fl_specs = []
        for idx_f, (sla, slo, fm_s) in enumerate(fl_sts):
            u_s = np.array([math.cos(math.radians(sla)) * math.cos(math.radians(slo)), math.cos(math.radians(sla)) * math.sin(math.radians(slo)), math.sin(math.radians(sla))])
            drop_f = a10_true * (max(0.0, float(np.dot(u_s, s_sun_v))) ** 0.75) * ((10.0 / fm_s) ** 2)
            pwr_f = -55.0 + np.where(t_fl_grid >= t_fl_x, -drop_f * np.exp(-(t_fl_grid - t_fl_x) / 420.0), 0.0) + rng.normal(0.0, 0.12, size=len(t_fl_grid))
            p_fl = pathlib.Path(td_inv) / f"fl_{idx_f}.json"
            p_fl.write_text(json.dumps({"f_mhz": fm_s, "samples": [{"t": float(tv), "floor_db": float(pv)} for tv, pv in zip(t_fl_grid, pwr_f)]}), encoding="utf-8")
            fl_specs.append(f"{sla},{slo},{p_fl}")
        res_sfl = solve_sense(argparse.Namespace(mode="flare", stations=fl_specs, rate_hz=48000))
        ok_sense_fl = abs(float(res_sfl["flare_onset_utc"]) - t_fl_x) <= 20.0 and geodesic_distance_km(float(res_sfl["subsolar_lat_deg"]), float(res_sfl["subsolar_lon_deg"]), fl_zen_la, fl_zen_lo) <= 350.0 and abs(float(res_sfl["flare_decay_tau_seconds"]) - 420.0) <= 60.0 and str(res_sfl["estimated_goes_class"]).startswith("M")

        aud_t1, aud_t2, aud_ta, aud_skew = 1_704_329_400.0, 1_704_331_200.0, 1_704_288_000.0, -7200.0
        aud_sf = pathlib.Path(td_inv) / "aud_survey.json"
        aud_sf.write_text(json.dumps({"ionosphere_epochs": [{**_synth_chapman_epoch(ts_a, 34.08, -107.62), "utc": ts_a + aud_skew} for ts_a in (aud_ta, aud_t1, aud_t2)]}), encoding="utf-8")
        _, _, _, om_syna, rdot_a = j2_secular_rates(780.0, 86.4)
        inc_ra = math.radians(86.4)
        t_prl_a = 2.0 * math.pi / om_syna / 11
        rc_a0, u_a0 = orbital_tangent_seed(34.08, 86.4, 0)
        aud_passes = []
        for idx_m, m_sl in enumerate((0, 3)):
            du_a = -m_sl * (2.0 * math.pi / 11.0)
            tc_a = m_sl * t_prl_a / (1.0 - ((OMEGA_EARTH - rdot_a) * math.cos(inc_ra)) / om_syna) + np.linspace(-70.0, 75.0, 36)
            fp_a, _ = eci_rotating_doppler(tc_a, u_a0 + du_a, rc_a0 + 0.03, 780.0, -1200.0, f_ref, 34.08, inc_deg=86.4)
            p_af = pathlib.Path(td_inv) / f"aud_p{idx_m}.json"
            p_af.write_text(json.dumps({"pilots": [], "bursts": [{"t": float(aud_t1 + aud_skew + tv), "f_raw_hz": float(fv + rng.normal(0.0, 6.0))} for tv, fv in zip(tc_a, fp_a)]}), encoding="utf-8")
            aud_passes.append(str(p_af))
        res_aud = solve_locate(argparse.Namespace(survey_json=str(aud_sf), passes=aud_passes, claimed_lat=51.50, claimed_lon=-0.12, pos_tol_km=250.0, clock_tol_s=900.0, no_satellites=False, no_pilot=True, natural_only=False))
        ok_audit = bool(res_aud["location_spoof_flagged"] is True and res_aud["clock_tamper_flagged"] is True)

        tec_sts = [(35.68, 139.69), (36.20, 138.25), (35.18, 136.91), (36.65, 138.19), (43.06, 141.35), (33.59, 130.40), (31.59, 130.56), (39.70, 141.15), (26.21, 127.68)]
        anom_la, anom_lo = 36.00, 138.20
        tec_specs = []
        for idx_t, (sla, slo) in enumerate(tec_sts):
            w_an = math.exp(-0.5 * ((geodesic_distance_km(anom_la, anom_lo, sla, slo) / 240.0) ** 2))
            eps_t = []
            for kh_t in range(6):
                tu_t = 1_704_332_400.0 + kh_t * 1800.0
                mc_t = float(chapman_muf_points(tu_t, np.array([sla]), np.array([slo]))[0])
                m_sim = 9.5 + 1.32 * (mc_t - 9.5) + (2.6 + 0.48 * kh_t) * w_an + (6.5 if (idx_t == 8 and kh_t == 2) else 0.0) + float(rng.normal(0.0, 0.12))
                eps_t.append({"utc": tu_t, "muf_mhz": round(m_sim, 3)})
            pt_f = pathlib.Path(td_inv) / f"tec_{idx_t}.json"
            pt_f.write_text(json.dumps({"epochs": eps_t}), encoding="utf-8")
            tec_specs.append(f"{sla},{slo},{pt_f}")
        res_tec = solve_sense(argparse.Namespace(mode="tectonic", stations=tec_specs))
        ok_tectonic = res_tec["localized_anomaly_detected"] is True and int(res_tec["coincident_stations"]) >= 3 and abs(float(res_tec["median_global_solar_scale"]) - 1.32) <= 0.15 and float(res_tec["precursor_trend_mhz_per_hr"]) >= 0.30 and geodesic_distance_km(float(res_tec["anomaly_lat_deg"]), float(res_tec["anomaly_lon_deg"]), anom_la, anom_lo) <= 180.0

        sp_la_t, sp_lo_t, t_sp_fl, v_sf_t = 24.50, -52.00, 1_704_320_100.250, 0.992 * C_KMS
        sp_paths = [(40.68, -74.04, 38.72, -9.14), (25.76, -80.19, 14.72, -17.46), (18.47, -66.11, 28.46, -16.25), (10.48, -66.90, -8.05, -34.88)]
        fs_sp, n_sp, t0_sp = 10_000.0, 4000, 1_704_320_100.100
        t_sp_vec = t0_sp + np.arange(n_sp, dtype=np.float64) / fs_sp
        sp_specs = []
        ufl_v = np.array([math.cos(math.radians(sp_la_t)) * math.cos(math.radians(sp_lo_t)), math.cos(math.radians(sp_la_t)) * math.sin(math.radians(sp_lo_t)), math.sin(math.radians(sp_la_t))])
        for idx_p, (tla, tlo, rla, rlo) in enumerate(sp_paths):
            t_arr = t_sp_fl + geodesic_distance_km(sp_la_t, sp_lo_t, rla, rlo) / v_sf_t
            env_sf = np.abs(rng.normal(0.1, 0.02, size=n_sp)) + 14.0 * np.exp(-0.5 * (((t_sp_vec - t_arr) * fs_sp) / 1.4) ** 2)
            utx_v = np.array([math.cos(math.radians(tla)) * math.cos(math.radians(tlo)), math.cos(math.radians(tla)) * math.sin(math.radians(tlo)), math.sin(math.radians(tla))])
            urx_v = np.array([math.cos(math.radians(rla)) * math.cos(math.radians(rlo)), math.cos(math.radians(rla)) * math.sin(math.radians(rlo)), math.sin(math.radians(rla))])
            t_sk_v = np.arange(800, dtype=np.float64) / 20.0
            sky_db = -62.0 + rng.normal(0.0, 0.06, size=len(t_sk_v))
            if float(spherical_segment_distance_km(ufl_v, utx_v, urx_v)) <= 350.0:
                m_ef = t_sk_v >= 8.0
                sky_db[m_ef] -= 3.8 * np.exp(-(t_sk_v[m_ef] - 8.0) / 14.5)
            p_sp = pathlib.Path(td_inv) / f"sp_{idx_p}.json"
            p_sp.write_text(json.dumps({"t0_utc": t0_sp, "rate_hz": fs_sp, "sferic_envelope": env_sf.tolist(), "skywave_rate_hz": 20.0, "skywave_db": sky_db.tolist()}), encoding="utf-8")
            sp_specs.append(f"{tla},{tlo},{rla},{rlo},{p_sp}")
        res_spr = solve_sense(argparse.Namespace(mode="sprites", paths=sp_specs, rate_hz=48_000))
        ok_sprites = int(res_spr["early_fast_perturbed_paths"]) == 2 and abs(float(res_spr["flash_lat_deg"]) - sp_la_t) <= 0.4 and abs(float(res_spr["flash_lon_deg"]) - sp_lo_t) <= 0.4 and abs(float(res_spr["flash_onset_utc"]) - t_sp_fl) <= 0.003 and abs(float(res_spr["recombination_tau_seconds"]) - 14.5) <= 2.0

        fs_gr = 400.0
        tv_gr = np.arange(int(fs_gr * 48.0), dtype=np.float64) / fs_gr
        gr_sts = [(33.75, -84.39), (39.95, -75.17), (41.88, -87.63), (29.76, -95.37), (48.86, 2.35)]
        tr_la_g, tr_lo_g, t_tr_g, v_em_g = 35.20, -80.80, 22.0, 820.0
        gr_specs = []
        for idx_g, (gla, glo) in enumerate(gr_sts):
            if idx_g < 4:
                f0_g = 60.0
                t_arr_g = t_tr_g + geodesic_distance_km(tr_la_g, tr_lo_g, gla, glo) / v_em_g
                df_g = 0.018 * np.sin(2.0 * math.pi * 0.25 * tv_gr + math.radians((glo + 85.0) * 2.5)) - 0.045 * 0.5 * (1.0 + np.tanh((tv_gr - t_arr_g) / 0.45))
            else:
                f0_g = 50.0
                df_g = 0.012 * np.cos(2.0 * math.pi * 0.31 * tv_gr + 0.7)
            ph_i = 2.0 * math.pi * (f0_g * tv_gr + np.cumsum(df_g) / fs_gr)
            comb_g = 1.0 * np.cos(ph_i) + 0.45 * np.cos(2.0 * ph_i) + 0.22 * np.cos(3.0 * ph_i)
            p_gr = pathlib.Path(td_inv) / f"gr_{idx_g}.cf32"
            iq_gr = ((6.0 + 1.8 * comb_g) * np.exp(2j * math.pi * 112.0 * tv_gr) + 0.02 * (rng.normal(size=len(tv_gr)) + 1j * rng.normal(size=len(tv_gr)))) if idx_g == 0 else ((4.0 * comb_g + rng.normal(0.0, 0.03, size=len(tv_gr))) + 0j)
            iq_gr.astype(np.complex64).tofile(p_gr)
            gr_specs.append(f"{gla},{glo},{p_gr}")
        res_grd = solve_sense(argparse.Namespace(mode="grid", stations=gr_specs, rate_hz=int(fs_gr)))
        gt_obj = res_grd.get("generator_trip") or {}
        ok_grid = res_grd["detected_nominal_hz"] == [60.0, 60.0, 60.0, 60.0, 50.0] and res_grd["synchronous_interconnections"] == [[0, 1, 2, 3], [4]] and abs(float(res_grd["inter_area_torque_mode_hz"]) - 0.25) <= 0.01 and bool(gt_obj.get("trip_detected")) and geodesic_distance_km(float(gt_obj["trip_lat_deg"]), float(gt_obj["trip_lon_deg"]), tr_la_g, tr_lo_g) <= 150.0

        import inspect
        cos_src = inspect.getsource(solve_cosmography) + inspect.getsource(oblate_rotating_doppler) + inspect.getsource(orbital_tangent_seed)
        forbidden_earth = ("WGS84_A", "WGS84_F", "WGS84_E2", "WGS84_J2", "WGS84_J3", "GM_EARTH", "OMEGA_EARTH", "MEAN_EARTH_R_KM", "j2000_solar_gmst", "chapman_muf_grid", "chapman_muf_points")
        ok_cos_pure = not any(tok in cos_src for tok in forbidden_earth)
        p_sid_al = 69120.0
        p_orb_al = 240.0 * p_sid_al
        p_sol_al = (p_orb_al * p_sid_al) / (p_orb_al - p_sid_al)
        om_p_al, om_o_al = 2.0 * math.pi / p_sid_al, 2.0 * math.pi / p_orb_al
        rp_al_m, g_al_t, j2_al_t, j3_al_t = 4_850_000.0, 7.401, 1.65e-3, -2.2e-6
        gm_p_al = g_al_t * (rp_al_m ** 2)
        q_al_true = ((om_p_al ** 2) * (rp_al_m ** 3)) / gm_p_al
        f_al_true = 1.5 * j2_al_t + 0.5 * q_al_true
        e2_al_true = f_al_true * (2.0 - f_al_true)
        lat_al_t, inc_al_t, obliq_al_t, v_orb_al, ecc_al_t = 36.50, 82.0, 31.0, 25_000.0, 0.095
        t_gal_al = np.linspace(0.0, 8.0 * p_sid_al, 520)
        y_gal_al = 12.0 + 3.4 * np.cos(om_p_al * t_gal_al - 0.7) + 1.1 * np.cos(2.0 * om_p_al * t_gal_al + 0.4) + rng.normal(0.0, 0.03, size=len(t_gal_al))
        y_sol_al = 20.0 + 7.2 * np.cos((2.0 * math.pi / p_sol_al) * t_gal_al - 1.2) + 2.1 * np.cos(2.0 * (2.0 * math.pi / p_sol_al) * t_gal_al) + rng.normal(0.0, 0.04, size=len(t_gal_al))
        a_sat_al = rp_al_m + 650_000.0
        eta_al = rp_al_m / a_sat_al
        ci_al, si_al = math.cos(math.radians(inc_al_t)), math.sin(math.radians(inc_al_t))
        gam_al = 0.5 * j2_al_t * (eta_al ** 2)
        nm_al = math.sqrt(gm_p_al / (a_sat_al ** 3))
        omu_al, rdot_al = nm_al * (1.0 + 3.0 * gam_al * (4.0 * ci_al * ci_al - 1.0)), -3.0 * gam_al * nm_al * ci_al
        rorb_al = a_sat_al * (1.0 - 0.5 * gam_al * (3.0 * si_al * si_al - 2.0))
        ef_al = -(j3_al_t / (2.0 * j2_al_t)) * eta_al * si_al
        lr_al = math.radians(lat_al_t)
        nc_al = rp_al_m / math.sqrt(1.0 - e2_al_true * (math.sin(lr_al) ** 2))
        rxy_al, rz_al = nc_al * math.cos(lr_al), nc_al * (1.0 - e2_al_true) * math.sin(lr_al)
        rc_al_b, ut_al = orbital_tangent_seed(lat_al_t, inc_al_t, 0)
        rc0_al, f_sat_al = rc_al_b + 0.02, 437_500_000.0
        tc_sc_al = np.arange(-600.0, 1.25 * p_sid_al, 10.0)
        rn_sc, u_sc = rc0_al + rdot_al * tc_sc_al, ut_al + omu_al * tc_sc_al
        xs_sc = rorb_al * (np.cos(rn_sc) * np.cos(u_sc) - np.sin(rn_sc) * np.sin(u_sc) * ci_al)
        ys_sc = rorb_al * (np.sin(rn_sc) * np.cos(u_sc) + np.cos(rn_sc) * np.sin(u_sc) * ci_al)
        zs_sc = rorb_al * np.sin(u_sc) * si_al
        rho_sc = np.sqrt((xs_sc - rxy_al * np.cos(om_p_al * tc_sc_al)) ** 2 + (ys_sc - rxy_al * np.sin(om_p_al * tc_sc_al)) ** 2 + (zs_sc - rz_al) ** 2)
        al_tcas: list[float] = []
        for i_sc in range(1, len(rho_sc) - 1):
            if rho_sc[i_sc] < rho_sc[i_sc - 1] and rho_sc[i_sc] < rho_sc[i_sc + 1] and rho_sc[i_sc] < 1_350_000.0:
                if not al_tcas or (float(tc_sc_al[i_sc]) - al_tcas[-1]) > 2500.0:
                    al_tcas.append(float(tc_sc_al[i_sc]))
        al_passes = []
        for p_i, t_pk_al in enumerate(al_tcas[:3]):
            tk_al = t_pk_al + np.linspace(-95.0, 95.0, 49)
            fp_al, _ = oblate_rotating_doppler(tk_al, ut_al, rc0_al, rp_al_m, a_sat_al, f_sat_al, lat_al_t, inc_al_t, om_p_al, j2_al_t, e2_al_true, gm_val=gm_p_al, ecc_frozen=ef_al)
            fk_al = fp_al + 320.0 * p_i + rng.normal(0.0, 0.5, size=len(tk_al))
            al_passes.append({"t": (1_800_000_000.0 + tk_al).tolist(), "f_hz": fk_al.tolist()})
        eps_al_r = math.radians(obliq_al_t)
        t_hi_al = np.sort(np.linspace(0.0, p_orb_al, 180) + rng.uniform(-0.35 * p_sid_al, 0.35 * p_sid_al, size=180))
        hi_al_list = []
        for tv_h in t_hi_al:
            th_s, ph_o = om_p_al * tv_h, om_o_al * tv_h
            uz_v = np.array([math.cos(lr_al) * math.cos(th_s), math.cos(lr_al) * math.sin(th_s), math.sin(lr_al)])
            vp_v = v_orb_al * (
                np.array([-math.sin(ph_o), math.cos(ph_o) * math.cos(eps_al_r), math.cos(ph_o) * math.sin(eps_al_r)])
                + ecc_al_t * np.array([-math.sin(2.0 * ph_o), math.cos(2.0 * ph_o) * math.cos(eps_al_r), math.cos(2.0 * ph_o) * math.sin(eps_al_r)])
            )
            v_los_al = (6.5 * math.cos(th_s - 0.8) - 3.2 * math.sin(2.0 * th_s)) - float(np.dot(vp_v, uz_v)) + float(rng.normal(0.0, 0.08))
            hi_al_list.append({"t": float(1_800_000_000.0 + tv_h), "f_hi_hz": float(HI_REST_HZ * (1.0 - v_los_al / C_MPS))})
        p_al_f = pathlib.Path(td_inv) / "alien_cosmo.json"
        p_al_f.write_text(json.dumps({
            "galactic_series": [{"t": float(1_800_000_000.0 + t), "flux": float(y)} for t, y in zip(t_gal_al, y_gal_al)],
            "solar_series": [{"t": float(1_800_000_000.0 + t), "val": float(y)} for t, y in zip(t_gal_al, y_sol_al)],
            "orbital_passes": al_passes,
            "hi_21cm_epochs": hi_al_list,
        }), encoding="utf-8")
        res_cos = solve_cosmography(argparse.Namespace(archive_json=str(p_al_f)))
        ok_cosmo = (
            ok_cos_pure
            and res_cos["spin_sense"] == "prograde"
            and abs(float(res_cos["planet_radius_km"]) - 4850.0) / 4850.0 <= 0.02
            and abs(float(res_cos["planet_surface_gravity_mps2"]) - 7.401) / 7.401 <= 0.03
            and abs(float(res_cos["hydrostatic_flattening"]) - f_al_true) <= 0.002
            and 0.25 <= float(res_cos["polar_moi_c_mr2"]) <= 0.38
            and abs(float(res_cos["observer_abs_lat_deg"]) - 36.50) <= 1.0
            and abs(float(res_cos["planet_obliquity_deg"]) - 31.0) <= 1.5
            and abs(float(res_cos["orbital_speed_kms"]) - 25.0) <= 1.0
            and abs(float(res_cos["orbital_eccentricity"]) - ecc_al_t) <= 0.02
        )

        sl_nodes_t = [
            (34.08, -107.62, 1_710_987_000.0, 1_710_947_400.0),
            (39.74, -104.99, 1_710_986_400.0, 1_710_946_800.0),
            (38.43, -79.84, 1_710_980_400.0, 1_710_940_800.0),
            (33.75, -84.39, 1_710_981_600.0, 1_710_942_000.0),
            (32.78, -96.80, 1_710_984_600.0, 1_710_945_000.0),
        ]
        sl_skews_t = [0.0, +0.285, -0.340, +0.118, -0.195]
        sl_drifts_ppm = [0.0, +42.0, -35.0, +18.0, -27.0]
        sl_evs_t = [(39.50, -95.00), (33.00, -84.00), (43.00, -93.00), (36.00, -112.00), (41.00, -102.00), (31.50, -97.00), (42.00, -82.00), (37.50, -88.00), (30.50, -90.00), (35.50, -101.00), (36.80, -93.50), (34.20, -103.00)]
        fs_sl, n_sl = 20_000.0, 4000
        t_sl_v = np.arange(n_sl, dtype=np.float64) / fs_sl
        base_sl_ev = sum(am_s * np.exp(-0.5 * ((np.arange(n_sl) - pk_s) / 10.0) ** 2) for pk_s, am_s in ((1700, 12.0), (2020, 9.0), (2350, 14.0)))
        r_sl_nt = np.array([wgs84_ecef(la, lo) for la, lo, _, _ in sl_nodes_t], dtype=np.float64)
        r_sl_et = np.array([wgs84_ecef(la, lo) for la, lo in sl_evs_t], dtype=np.float64)
        sl_node_files = []
        for k_s, ((nla, nlo, ts_d1, ts_da), sk_k, dr_ppm, rk_s) in enumerate(zip(sl_nodes_t, sl_skews_t, sl_drifts_ppm, r_sl_nt)):
            rc_sk, u_sk = orbital_tangent_seed(nla, 86.4, 0)
            p_k_files = []
            for idx_p, m_sl in enumerate((0, 2, 5)):
                du_k = -m_sl * (2.0 * math.pi / 11.0)
                tc_k = m_sl * t_prl_a / (1.0 - ((OMEGA_EARTH - rdot_a) * math.cos(inc_ra)) / om_syna) + np.linspace(-70.0, 75.0, 36)
                fp_k, _ = eci_rotating_doppler(tc_k, u_sk + du_k, rc_sk + 0.03, 780.0, -900.0, f_ref, nla, inc_deg=86.4)
                pf_k = pathlib.Path(td_inv) / f"sl_n{k_s}_p{idx_p}.json"
                pf_k.write_text(json.dumps({"pilots": [], "bursts": [{"t": float(ts_d1 + sk_k + tv), "f_raw_hz": float(fv + rng.normal(0.0, 6.0))} for tv, fv in zip(tc_k, fp_k)]}), encoding="utf-8")
                p_k_files.append(str(pf_k))
            eps_sk = [{**_synth_chapman_epoch(ts_x, nla, nlo), "utc": ts_x + sk_k} for ts_x in (ts_da, ts_d1, ts_d1 + 1800.0)]
            evs_k = []
            for m_e, re_m in enumerate(r_sl_et):
                dt_gm = (float(np.linalg.norm(rk_s - re_m)) - float(np.linalg.norm(r_sl_nt[0] - re_m))) / C_MPS
                clk_at_m = sk_k + (dr_ppm * 1.0e-6) * (120.0 * (m_e - 0.5 * (len(r_sl_et) - 1)))
                env_m = np.interp(t_sl_v - dt_gm, t_sl_v, base_sl_ev, left=0.0, right=0.0) + rng.normal(0.0, 0.12, size=n_sl)
                if m_e == 0:
                    iq_ev = np.sqrt(np.maximum(0.05, env_m + 0.3)) * np.exp(1j * (2.0 * math.pi * (310.0 * k_s) * t_sl_v + rng.uniform(0, 6.28)))
                    p_iq_ev = pathlib.Path(td_inv) / f"sl_ev0_n{k_s}.cf32"
                    iq_ev.astype(np.complex64).tofile(p_iq_ev)
                    evs_k.append({"t0_raw": 1_704_340_000.0 + 120.0 * m_e + clk_at_m, "rate_hz": fs_sl, "iq_file": str(p_iq_ev)})
                else:
                    evs_k.append({"t0_raw": 1_704_340_000.0 + 120.0 * m_e + clk_at_m, "rate_hz": fs_sl, "envelope": env_m.tolist()})
            nf_k = pathlib.Path(td_inv) / f"sl_node_{k_s}.json"
            nf_k.write_text(json.dumps({"ionosphere_epochs": eps_sk, "pass_files": p_k_files, "events": evs_k}), encoding="utf-8")
            sl_node_files.append(str(nf_k))
        res_slm = solve_array(argparse.Namespace(nodes=sl_node_files, anchor_node=None, anchor_lat=None, anchor_lon=None, allow_3d_emitters=False, natural_only=True))
        r_sl_fit = np.array([wgs84_ecef(float(s["slam_lat_deg"]), float(s["slam_lon_deg"])) for s in res_slm["assimilated_stations"]], dtype=np.float64)
        bl_t_mat = np.linalg.norm(r_sl_nt[:, None, :] - r_sl_nt[None, :, :], axis=2)
        bl_f_mat = np.linalg.norm(r_sl_fit[:, None, :] - r_sl_fit[None, :, :], axis=2)
        mean_bl_err_km = float(np.mean(np.abs(bl_f_mat - bl_t_mat))) / 1000.0
        max_sk_err_ms = max(abs(float(res_slm["assimilated_stations"][k]["relative_clock_skew_ms"]) - sl_skews_t[k] * 1000.0) for k in range(1, len(sl_nodes_t)))
        max_dr_err_ppm = max(abs(float(res_slm["assimilated_stations"][k]["clock_drift_ppm"]) - sl_drifts_ppm[k]) for k in range(1, len(sl_nodes_t)))
        ok_slam = float(res_slm["post_slam_tdoa_rms_us"]) <= 12.0 and mean_bl_err_km <= 20.0 and max_sk_err_ms <= 1.5 and max_dr_err_ppm <= 2.5

        fs_dk = 12_000.0
        n_dk = int(fs_dk * 4.0)
        tv_dk = np.arange(n_dk, dtype=np.float64) / fs_dk
        sferic_tr = sum(16.0 * np.exp(-0.5 * (((np.arange(n_dk) - pk_d) / 14.0) ** 2)) for pk_d in (9500, 18400, 29100, 39200))
        iq_anc = 8.0 * np.exp(1j * 2.0 * math.pi * 3996.2 * tv_dk) + sferic_tr * np.exp(1j * 2.0 * math.pi * 1120.0 * tv_dk) + 0.15 * (rng.normal(size=n_dk) + 1j * rng.normal(size=n_dk))
        lag_true_s, df_true_hz = 0.185, 37.42
        tv_sh = tv_dk - lag_true_s
        sf_u = np.interp(tv_sh, tv_dk, sferic_tr, left=0.0, right=0.0)
        iq_unl = (7.5 * np.exp(1j * (2.0 * math.pi * 3996.2 * tv_sh + 1.1)) + sf_u * np.exp(1j * 2.0 * math.pi * 1120.0 * tv_sh)) * np.exp(1j * 2.0 * math.pi * df_true_hz * tv_dk) + 0.15 * (rng.normal(size=n_dk) + 1j * rng.normal(size=n_dk))
        recs_dk = [
            {"lat": 51.50, "lon": -0.12, "iq": iq_anc, "fs": fs_dk, "t0": 1_704_350_000.0, "has_gps": True, "has_utc": True},
            {"lat": 52.20, "lon": +0.12, "iq": iq_unl, "fs": fs_dk, "t0": 1_704_350_410.0, "has_gps": False, "has_utc": False},
        ]
        deskew_unlocked_streams(recs_dk)
        ok_deskew = abs(float(recs_dk[1]["deskew_hz"]) - df_true_hz) <= 0.08 and abs(float(recs_dk[1]["t0"]) - (1_704_350_000.0 - lag_true_s)) <= 0.003

        # Synthetic unit checks for passband inspect, 2D CAF correlate, cycle closure, and 1-hop skywave inversion
        coh_dir = pathlib.Path(td_inv) / "sw_cohort"
        coh_dir.mkdir(parents=True, exist_ok=True)
        tx_sw_la, tx_sw_lo, h_sw_true, clone_bias_s = 25.05, 121.52, 225.0, +0.0042
        rx_sw_ring = [(35.68, 139.69, "kiwi_66m"), (22.32, 114.17, "kiwi_66m"), (37.56, 126.98, "kiwi_122m"), (14.60, 120.98, "kiwi_66m"), (26.21, 127.68, "kiwi_66m"), (1.35, 103.82, "kiwi_122m")]
        fs_sw = 12_000.0
        n_sw = int(fs_sw * 6.0)
        tv_sw = np.arange(n_sw, dtype=np.float64) / fs_sw
        # Synthesize passband with (a) pure unmodulated CW at -2400 Hz and (b) 25 Hz pulsed wideband burst signal around +1150 Hz
        bits_sw = rng.choice([-1.0, 1.0], size=300)
        chip_env = np.repeat(bits_sw, n_sw // len(bits_sw))
        gate_25hz = (np.sin(2.0 * math.pi * 25.0 * tv_sw) > 0.2).astype(np.float64)
        mod_base = gate_25hz * np.convolve(chip_env, np.hanning(16) / np.sum(np.hanning(16)), mode="same")
        mf_sw_nodes = []
        for k_rx, (rla_s, rlo_s, hwc_s) in enumerate(rx_sw_ring):
            d_gc_s = geodesic_distance_km(tx_sw_la, tx_sw_lo, rla_s, rlo_s)
            tau_s = float(skywave_slant_path_km(d_gc_s, h_sw_true)) / C_KMS + (clone_bias_s if hwc_s == "kiwi_122m" else 0.0)
            mod_del = np.interp(tv_sw - tau_s, tv_sw, mod_base, left=0.0, right=0.0)
            df_lo_k = (-1.25 + 0.5 * k_rx)
            iq_k = (
                6.0 * np.exp(2j * math.pi * (-2400.0 + 0.3 * k_rx) * tv_sw)
                + 5.5 * mod_del * np.exp(2j * math.pi * (1150.0 + df_lo_k) * tv_sw + 1j * rng.uniform(0, 6.28))
                + 0.18 * (rng.normal(size=n_sw) + 1j * rng.normal(size=n_sw))
            )
            f_cf = coh_dir / f"rx_{k_rx:04d}.cf32"
            iq_k.astype(np.complex64).tofile(f_cf)
            mf_sw_nodes.append({"index": k_rx, "host": f"rx{k_rx}", "port": 8073, "hw_class": hwc_s, "lat": rla_s, "lon": rlo_s, "fs_hz": fs_sw, "t0_utc": 1_704_360_000.0, "gps_locked": True, "file": f_cf.name})
        (coh_dir / "manifest.json").write_text(json.dumps({"freq_hz": 11_175_000.0, "stations": mf_sw_nodes}), encoding="utf-8")
        res_insp = solve_inspect(argparse.Namespace(input_source=str(coh_dir), cohort=None, rate_hz=12000, min_snr_db=6.0, merge_gap_hz=200.0))
        cw_sigs = [s for s in res_insp["signals"] if abs(float(s["offset_hz"]) - (-2400.0)) <= 120.0]
        mod_sigs = [s for s in res_insp["signals"] if abs(float(s["offset_hz"]) - 1150.0) <= 250.0]
        ok_inspect = bool(cw_sigs and cw_sigs[0]["tdoa_viable"] is False and mod_sigs and mod_sigs[0]["tdoa_viable"] is True and mod_sigs[0]["cyclic_rate_hz"] is not None and abs(float(mod_sigs[0]["cyclic_rate_hz"]) - 25.0) <= 0.5)
        res_all_sw = solve_array(argparse.Namespace(cohort=str(coh_dir), all_signals=True, bandpass_hz=None, notch_hz=None, delays=None, nodes=None, satnogs_obs=None, freq_mhz=None, rate_hz=12000, propagation="auto", method="caf", min_snr_db=6.0, min_z=5.0, genuine_kiwi=False))
        geo_sw = res_all_sw["results"][0]["geolocation"] if res_all_sw.get("results") else {}
        ok_gran_sw = bool(
            res_all_sw["signals_geolocated"] == 1
            and geodesic_distance_km(float(geo_sw.get("origin_lat_deg", 0.0)), float(geo_sw.get("origin_lon_deg", 0.0)), tx_sw_la, tx_sw_lo) <= 45.0
            and abs(float(geo_sw.get("clone_delay_bias_ms", 0.0)) - 4.2) <= 0.6
        )

        # Synthetic 3D twilight ionospheric tilt and spoofed-station quarantine unit check
        t_twi_ut = 1_704_322_800.0  # Dusk terminator crossing North America (~23:00 UTC)
        tx_tw_la, tx_tw_lo = 39.50, -92.00
        st_tw_true = [(42.5, -71.5), (33.8, -84.4), (44.9, -93.2), (30.3, -97.7), (39.7, -105.0), (47.6, -122.3), (34.1, -118.2)]
        st_tw_claimed = list(st_tw_true)
        st_tw_claimed[6] = (34.1, -114.2)  # Displace station 6 by 369 km to test outlier quarantine
        _, w_nt_true = _midpoint_twilight_state(tx_tw_la, tx_tw_lo, np.array([s[0] for s in st_tw_true]), np.array([s[1] for s in st_tw_true]), t_twi_ut)
        h_tw_true = 215.0 + 80.0 * w_nt_true
        tau_tw_true = np.array([float(skywave_slant_path_km(geodesic_distance_km(tx_tw_la, tx_tw_lo, rla, rlo), hk)) / C_KMS for (rla, rlo), hk in zip(st_tw_true, h_tw_true)])
        bls_tw = [
            {"i": i_t, "j": j_t, "dt_s": float(tau_tw_true[j_t] - tau_tw_true[i_t] + rng.normal(0.0, 1.5e-5)), "z_sigma": 22.0}
            for i_t in range(len(st_tw_claimed)) for j_t in range(i_t + 1, len(st_tw_claimed))
        ]
        res_tomo = invert_tdoa_wavefront(
            {
                "epoch_utc": t_twi_ut,
                "method_used": "caf",
                "stations": [{"index": k_t, "host": f"tw_{k_t}", "lat": s[0], "lon": s[1], "hw_class": "kiwi_66m"} for k_t, s in enumerate(st_tw_claimed)],
                "baselines": bls_tw,
            },
            f_center_hz=11_175_000.0,
            propagation="skywave",
        )
        ok_tomo_q = bool(
            res_tomo.get("inhomogeneous_ionosphere_active") is True
            and len(res_tomo.get("quarantined_stations") or []) == 1
            and int(res_tomo["quarantined_stations"][0]["index"]) == 6
            and geodesic_distance_km(float(res_tomo["origin_lat_deg"]), float(res_tomo["origin_lon_deg"]), tx_tw_la, tx_tw_lo) <= 22.0
        )

        # Synthetic 21 cm HI comb-excision and sidereal barycentric recovery unit check
        rng_hi_st = np.random.default_rng(2027)
        hi_edges = np.linspace(-150_000.0, 150_000.0, 129)
        hi_fc = 0.5 * (hi_edges[:-1] + hi_edges[1:])
        t_sid_u = 86164.0905
        t_hi_utcs = []
        for d_hi in range(24):
            for s_hi in range(0, 24, 2):
                for sub_hi in range(3):
                    t_hi_utcs.append(1_735_689_600.0 + d_hi * t_sid_u + (s_hi + 0.15 + 0.25 * sub_hi) * (t_sid_u / 24.0))
        t_hi_arr = np.array(t_hi_utcs, dtype=np.float64)
        gm_hi_arr = j2000_solar_gmst(t_hi_arr)[0] % (2.0 * math.pi)
        comb_static = np.zeros(128, dtype=np.float64)
        for b_cm in (16, 31, 46, 62, 77, 111):
            comb_static[b_cm] = 0.038 if b_cm != 111 else -0.041
        profs_birdie = rng_hi_st.normal(0.0, 0.0085, size=(len(t_hi_arr), 128)) + comb_static[None, :]
        profs_birdie[::5, 45:48] += np.array([0.045, 0.125, 0.085])[None, :]
        st_bird_p = pathlib.Path(td_inv) / "hi_birdie_only.npz"
        np.savez_compressed(st_bird_p, utc=t_hi_arr, gmst_rad=gm_hi_arr, profiles=profs_birdie.astype(np.float32), f_edges_hz=hi_edges)
        eps_bird, meta_bird = _extract_sidereal_hi_epochs_from_stack(st_bird_p)
        hi_lat_t, hi_lon_t = 38.5, -96.0
        v_e_hi = earth_heliocentric_velocity_mps(t_hi_arr)
        ra_hi = gm_hi_arr + math.radians(hi_lon_t)
        cl_h, sl_h = math.cos(math.radians(hi_lat_t)), math.sin(math.radians(hi_lat_t))
        v_proj_hi = cl_h * (v_e_hi[:, 0] * np.cos(ra_hi) + v_e_hi[:, 1] * np.sin(ra_hi)) + sl_h * v_e_hi[:, 2]
        f_hi_shift = (HI_REST_HZ / C_MPS) * v_proj_hi
        profs_hi_sig = profs_birdie.copy()
        for k_ep_h in range(len(t_hi_arr)):
            if abs(f_hi_shift[k_ep_h]) <= 95_000.0:
                profs_hi_sig[k_ep_h] += 0.025 * np.exp(-0.5 * ((hi_fc - f_hi_shift[k_ep_h]) / 18_000.0) ** 2)
        hi_dir_t = pathlib.Path(td_inv) / "hi_stack_case"
        hi_dir_t.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(hi_dir_t / "hi_21cm_stack.npz", utc=t_hi_arr, gmst_rad=gm_hi_arr, profiles=profs_hi_sig.astype(np.float32), f_edges_hz=hi_edges)
        hi_surv_p = hi_dir_t / "survey.json"
        hi_surv_p.write_text(json.dumps({"ionosphere_epochs": []}), encoding="utf-8")
        res_hi_nav = solve_coldstart_nav(str(hi_surv_p), no_satellites=True, no_pilot=True, natural_only=True)
        ok_hi_stack = bool(
            len(eps_bird) == 0
            and int(meta_bird.get("spur_bins_masked", 0)) >= 6
            and "natural_hi21cm_sidereal_barycentric" in res_hi_nav.get("stacked_layers", [])
            and geodesic_distance_km(float(res_hi_nav["map_lat_deg"]), float(res_hi_nav["map_lon_deg"]), hi_lat_t, hi_lon_t) <= 350.0
        )

        # Synthetic multi-session Galactic thermal-step and inverse-variance weighting unit check
        rng_ms = np.random.default_rng(2028)
        ms_lat_t, ms_lon_t = 40.5, -74.0
        i_ms_la = int(np.argmin(np.abs(lats_st - ms_lat_t)))
        ms_eps = []
        # Session 1 (72 h clean): slope +0.75 on fl_446_db (~62 dB), noise 0.05 dB
        for k_m in range(288):
            tu_m = 1_735_689_600.0 + k_m * 900.0
            gm_m = float(j2000_solar_gmst(tu_m)[0])
            t_g_m = float(np.interp((gm_m + math.radians(ms_lon_t)) % (2.0 * math.pi), lst_grid_st, t_ant_map_st[i_ms_la], period=2.0 * math.pi))
            r446_m = 62.0 + 0.85 * math.sin(2.0 * math.pi * k_m / 37.0) + 0.65 * (k_m / 288.0) + float(rng_ms.normal(0.0, 0.04))
            f49_m = 50.5 + 0.75 * (r446_m - 62.0) + 1.15 * math.log1p(0.85 * t_g_m) + float(rng_ms.normal(0.0, 0.05))
            ms_eps.append({"utc": tu_m, "bands": [], "galactic_dicke": {"fl_49_db": round(f49_m, 3), "fl_446_db": round(r446_m, 3), "fl_49_db_gauss_bins": 680, "fl_446_db_gauss_bins": 680}})
        # Session 2 after 8-min fast auto-restart (36 h noisy): -4.0 dB ref gain step, flipped thermal slope -0.60, 8x noise + excursion
        for k_m in range(144):
            tu_m = 1_735_689_600.0 + 287 * 900.0 + 480.0 + k_m * 900.0
            gm_m = float(j2000_solar_gmst(tu_m)[0])
            t_g_m = float(np.interp((gm_m + math.radians(ms_lon_t)) % (2.0 * math.pi), lst_grid_st, t_ant_map_st[i_ms_la], period=2.0 * math.pi))
            r446_m = 58.0 + 1.05 * math.cos(2.0 * math.pi * k_m / 41.0) - 0.50 * (k_m / 144.0) + float(rng_ms.normal(0.0, 0.07))
            exc_m = -2.8 if 24 <= k_m < 56 else 0.0
            f49_m = 51.2 - 0.60 * (r446_m - 58.0) + 1.15 * math.log1p(0.85 * t_g_m) + exc_m + float(rng_ms.normal(0.0, 0.42))
            ms_eps.append({"utc": tu_m, "bands": [], "galactic_dicke": {"fl_49_db": round(f49_m, 3), "fl_446_db": round(r446_m, 3), "fl_49_db_gauss_bins": 680, "fl_446_db_gauss_bins": 680}})
        ms_surv_p = pathlib.Path(td_inv) / "ms_gal_ivw.json"
        ms_surv_p.write_text(json.dumps({"ionosphere_epochs": ms_eps}), encoding="utf-8")
        res_ms_nav = solve_coldstart_nav(str(ms_surv_p), no_satellites=True, no_pilot=True, natural_only=True)
        ok_gal_ms = bool(
            "natural_galactic_synchrotron" in res_ms_nav.get("stacked_layers", [])
            and geodesic_distance_km(float(res_ms_nav["map_lat_deg"]), float(res_ms_nav["map_lon_deg"]), ms_lat_t, ms_lon_t) <= 450.0
            and float(res_ms_nav.get("hemisphere_probability", 0.0)) >= 0.85
        )

        # Synthetic crystal-free VHF/UHF consecutive-orbit (n_pearls == 1) 2D cold-start unit check
        rng_vu = np.random.default_rng(2029)
        vu_lat_t, vu_lon_t = 45.29, -75.73
        vu_pfiles = []
        for idx_vu, (fc_vu, hk_vu, ik_vu, lt_vu, br_vu) in enumerate((
            (137_620_000.0, 812.0, 98.7, 20.75, 0),
            (437_018_000.0, 545.0, 97.6, 10.50, 1),
        )):
            _, _, _, omu_vu, rdot_vu = j2_secular_rates(hk_vu, ik_vu)
            rc_vu, us_vu = orbital_tangent_seed(vu_lat_t, ik_vu, br_vu, clamp=0.95)
            torb_vu = 2.0 * math.pi / omu_vu
            rc1_vu = rc_vu - 0.5 * (OMEGA_EARTH - rdot_vu) * torb_vu + 0.03
            tgt_tau = (lt_vu / 12.0) * math.pi - rc1_vu
            ts_g_vu = 1_797_750_000.0 + np.linspace(0.0, 86400.0, 2880)
            t1_vu = float(ts_g_vu[int(np.argmin(np.abs(((local_solar_hour_angle(ts_g_vu, vu_lon_t) - tgt_tau + math.pi) % (2.0 * math.pi)) - math.pi)))])
            for orb_k, dt_orb in enumerate((0.0, torb_vu)):
                tk_vu = dt_orb + np.linspace(-70.0, 70.0, 72)
                f_vu, _ = eci_rotating_doppler(tk_vu, us_vu, rc1_vu, hk_vu, 1350.0 + 40.0 * orb_k, fc_vu, vu_lat_t, inc_deg=ik_vu)
                f_vu_o = f_vu + (0.0015e-6 * fc_vu) * (tk_vu - dt_orb) + rng_vu.normal(0.0, 1.2 if fc_vu < 200e6 else 2.5, size=len(tk_vu))
                pf_vu = pathlib.Path(td_inv) / f"vu_c{idx_vu}_p{orb_k}.json"
                pf_vu.write_text(json.dumps({"leo_arc": {"pilots": [], "bursts": [{"t": round(float(t1_vu + tv), 3), "f_raw_hz": round(float(fv), 2), "cw_snr_db": 22.0} for tv, fv in zip(tk_vu, f_vu_o)]}}), encoding="utf-8")
                vu_pfiles.append(str(pf_vu))
        vu_surv = pathlib.Path(td_inv) / "vu_surv.json"
        vu_surv.write_text(json.dumps({"ionosphere_epochs": [_synth_chapman_epoch(1_797_770_000.0 + 3600.0 * k, vu_lat_t, vu_lon_t) for k in range(4)]}), encoding="utf-8")
        res_vu_nav = solve_coldstart_nav(str(vu_surv), vu_pfiles, no_satellites=False, no_pilot=True, natural_only=False)
        ok_vhf_consec = bool(
            int(res_vu_nav.get("leo_coplanar", {}).get("used_passes", 0)) == 4
            and int(res_vu_nav.get("leo_coplanar", {}).get("fitted_n_pearls", 0)) == 1
            and int(res_vu_nav.get("sso_arcs_inverted", 0)) >= 2
            and geodesic_distance_km(float(res_vu_nav["map_lat_deg"]), float(res_vu_nav["map_lon_deg"]), vu_lat_t, vu_lon_t) <= 250.0
        )

        # Synthetic 10-minute (600 s, 20-cycle) pure-natural (zero-satellite, zero-human, crystal-free) cold-start unit check
        rng_fn = np.random.default_rng(2030)
        fn_lat_t, fn_lon_t, fn_t0 = 38.50, -96.00, 1_798_319_000.0
        fn_f_mhz = np.array([3.52, 4.99, 6.78, 10.02, 13.385, 16.85, 21.48, 25.61, 28.95], dtype=np.float64)
        v_fn_grid = np.linspace(-130.0, 130.0, 66)
        lst_fn_g, hi_fn_map = _galactic_hi_velocity_sky_map(np.array([fn_lat_t]), v_fn_grid)
        _, gal_fn_map = _galactic_synchrotron_sky_map(np.array([fn_lat_t]))
        fn_jl_p = pathlib.Path(td_inv) / "fast_nat_10m.jsonl"
        fn_lines: list[str] = []
        fn_dts = np.linspace(0.0, 600.0, 20)
        for w_fn, dt_fn in enumerate(fn_dts):
            tu_fn = fn_t0 + float(dt_fn)
            gm_fn, rs_fn, sd_fn, *_ = j2000_solar_gmst(tu_fn)
            cd_fn = math.sqrt(max(0.0, 1.0 - float(sd_fn) ** 2))
            cz_fn = math.sin(math.radians(fn_lat_t)) * float(sd_fn) + math.cos(math.radians(fn_lat_t)) * cd_fn * math.cos(float(gm_fn - rs_fn) + math.radians(fn_lon_t))
            chi_fn = math.degrees(math.acos(max(-1.0, min(1.0, cz_fn))))
            dch_fn = ((max(0.0, math.cos(math.radians(min(110.0, chi_fn))) + 0.107)) ** 1.3) / (1.0 + math.exp((chi_fn - 96.14) / 1.1))
            dw_fn = 1.0 / (1.0 + math.exp(-(chi_fn - 93.5) / 3.5))
            m2_prob_fn = 0.34 + 0.42 / (1.0 + math.exp(-(chi_fn - 84.5) / 3.0))
            rho_prob_fn = 0.13 + 0.53 / (1.0 + math.exp(-(chi_fn - 94.5) / 11.0))
            muf_fn = float(chapman_muf_grid(tu_fn, np.array([fn_lat_t]), np.array([fn_lon_t]))[0][0, 0])
            fof2_fn = muf_fn / 3.15
            lst_fn = (float(gm_fn) + math.radians(fn_lon_t)) % (2.0 * math.pi)
            tg_fn = float(np.interp(lst_fn, lst_fn_g, gal_fn_map[0], period=2.0 * math.pi))
            beta_fn = 2.58 - 0.08 * ((tg_fn - 1.2) / 1.2)
            iris_fn = []
            for fk_m in fn_f_mhz:
                ir_t = (1.0 / (1.0 + ((fof2_fn / fk_m) ** 2) ** 2.2)) ** 0.75
                tr_t = ir_t * math.exp(-min(14.0, 1.60 * dch_fn * ((10.0 / fk_m) ** 2)))
                ts_k = (11500.0 * tg_fn) * ((fk_m / 28.95) ** (-beta_fn)) * tr_t + 450.0 * (1.0 - tr_t)
                fl_k = 10.0 * math.log10(ts_k + 2200.0) + float(rng_fn.normal(0.0, 0.025))
                iris_fn.append({"f_khz": round(fk_m * 1000.0, 1), "gauss_floor_db": round(fl_k, 4), "q05_db": round(fl_k - 0.25, 4), "med_db": round(fl_k + 0.35, 4), "gauss_bins": 74, "total_bins": 98})
            fc1_fn = (1.0 - dw_fn) * (1960.0 + 150.0 * min(1.0, dch_fn)) + dw_fn * 1855.0
            n_tw_c = max(2, int(round(18.0 * rho_prob_fn)))
            tw_list_fn = [{"fc1_hz": round(fc1_fn + float(rng_fn.normal(0.0, 10.0)), 1), "z": 5.4, "m2": bool(k_t < int(round(n_tw_c * m2_prob_fn)))} for k_t in range(n_tw_c)]
            rec_fn: dict = {
                "utc": tu_fn,
                "iris_bands": iris_fn,
                "vlf": {"strokes": 18, "m2_tweeks": sum(1 for t_x in tw_list_fn if t_x["m2"]), "tweeks": tw_list_fn},
            }
            if w_fn == len(fn_dts) - 1:
                gi_fn = int(round(lst_fn / (2.0 * math.pi) * 72)) % 72
                hi_tr = hi_fn_map[0, gi_fn]
                hi_obs = 0.042 * np.interp(v_fn_grid - 14.0, v_fn_grid, hi_tr, left=0.0, right=0.0) + rng_fn.normal(0.0, 0.0009, size=len(v_fn_grid))
                rec_fn["hi_21cm_fast"] = {"v_kms": v_fn_grid.tolist(), "ratio": [round(float(x), 6) for x in hi_obs]}
            fn_lines.append(json.dumps(rec_fn))
        fn_jl_p.write_text("\n".join(fn_lines) + "\n", encoding="utf-8")
        res_fn_nav = solve_coldstart_nav(str(fn_jl_p), no_satellites=True, no_pilot=True, natural_only=True)
        prov_fn = _build_provenance("locate", argparse.Namespace(ephem=False, tle=None, natural_only=True, no_satellites=True), res_fn_nav)
        ok_fast_nat_10m = bool(
            "natural_decametric_iris_cna" in res_fn_nav.get("stacked_layers", [])
            and "natural_vlf_tweek_waveguide" in res_fn_nav.get("stacked_layers", [])
            and "natural_hi21cm_velocity_profile" in res_fn_nav.get("stacked_layers", [])
            and prov_fn["human_signals_used"] is False
            and not prov_fn["alerts"]
            and geodesic_distance_km(float(res_fn_nav["map_lat_deg"]), float(res_fn_nav["map_lon_deg"]), fn_lat_t, fn_lon_t) <= 500.0
        )

        # Synthetic 4-wave (4 x 10 min over 8.25 h, < 30 MHz only, uncalibrated antenna) Southern Hemisphere diurnal trajectory unit check
        rng_sh = np.random.default_rng(2031)
        sh_lat_t, sh_lon_t, sh_t0 = -33.98, 25.64, 1_798_329_600.0
        sh_ant_db = np.array([-5.5, -2.8, -1.2, +1.6, +2.1, +0.8, -0.7, +0.9, 0.0], dtype=np.float64)
        _, gal_sh_map = _galactic_synchrotron_sky_map(np.array([sh_lat_t]))
        sh_jl_p = pathlib.Path(td_inv) / "fast_nat_4wave_9h.jsonl"
        sh_lines: list[str] = []
        for w_off_s in (0.0, 9900.0, 18300.0, 29700.0):
            for c_sh in np.linspace(0.0, 600.0, 6):
                tu_sh = sh_t0 + w_off_s + float(c_sh)
                gm_sh, rs_sh, sd_sh, *_ = j2000_solar_gmst(tu_sh)
                cd_sh = math.sqrt(max(0.0, 1.0 - float(sd_sh) ** 2))
                cz_sh = math.sin(math.radians(sh_lat_t)) * float(sd_sh) + math.cos(math.radians(sh_lat_t)) * cd_sh * math.cos(float(gm_sh - rs_sh) + math.radians(sh_lon_t))
                chi_sh = math.degrees(math.acos(max(-1.0, min(1.0, cz_sh))))
                dch_sh = ((max(0.0, math.cos(math.radians(min(110.0, chi_sh))) + 0.107)) ** 1.3) / (1.0 + math.exp((chi_sh - 96.14) / 1.1))
                dw_sh = 1.0 / (1.0 + np.exp(-(chi_sh - 93.5) / 3.5))
                dw2_sh = 1.0 / (1.0 + np.exp(-(chi_sh - 92.0) / 8.0))
                rho_sh = 0.13 + 0.53 / (1.0 + np.exp(-(chi_sh - 94.5) / 11.0))
                fof2_sh = float(chapman_muf_grid(tu_sh, np.array([sh_lat_t]), np.array([sh_lon_t]))[0][0, 0]) / 3.15
                lst_sh = (float(gm_sh) + math.radians(sh_lon_t)) % (2.0 * math.pi)
                tg_sh = float(np.interp(lst_sh, lst_fn_g, gal_sh_map[0], period=2.0 * math.pi))
                beta_sh = 2.58 - 0.08 * ((tg_sh - 1.2) / 1.2)
                iris_sh = []
                for idx_fk, fk_m in enumerate(fn_f_mhz):
                    ir_s = (1.0 / (1.0 + ((fof2_sh / fk_m) ** 2) ** 2.2)) ** 0.75
                    tr_s = ir_s * math.exp(-min(14.0, 1.60 * dch_sh * ((10.0 / fk_m) ** 2)))
                    ts_s = (11500.0 * tg_sh) * ((fk_m / 28.95) ** (-beta_sh)) * tr_s + 450.0 * (1.0 - tr_s)
                    fl_s = 10.0 * math.log10(ts_s + 2200.0) + float(sh_ant_db[idx_fk]) + float(rng_sh.normal(0.0, 0.06))
                    iris_sh.append({"f_khz": round(fk_m * 1000.0, 1), "gauss_floor_db": round(fl_s, 4), "q05_db": round(fl_s - 0.25, 4), "med_db": round(fl_s + 0.35, 4), "gauss_bins": 74, "total_bins": 98})
                fc1_sh = (1.0 - dw_sh) * (1960.0 + 150.0 * min(1.0, dch_sh)) + dw_sh * 1855.0
                n_tw_s = max(0, int(round(18.0 * rho_sh)))
                tw_sh = [{"fc1_hz": round(fc1_sh + float(rng_sh.normal(0.0, 12.0)), 1), "z": 5.2, "m2": True} for _ in range(n_tw_s)]
                bg32_sh = [-42.0 + (2.4 * dw2_sh if 3 <= b_i < 10 else 0.0) + float(rng_sh.normal(0.0, 0.08)) for b_i in range(32)]
                sh_lines.append(json.dumps({"utc": tu_sh, "iris_bands": iris_sh, "vlf": {"strokes": 18, "m2_tweeks": n_tw_s, "tweeks": tw_sh, "bg_250hz_db": bg32_sh}}))
        sh_jl_p.write_text((chr(10)).join(sh_lines) + chr(10), encoding="utf-8")
        res_sh_nav = solve_coldstart_nav(str(sh_jl_p), no_satellites=True, no_pilot=True, natural_only=True)
        prov_sh = _build_provenance("locate", argparse.Namespace(ephem=False, tle=None, natural_only=True, no_satellites=True), res_sh_nav)
        ok_diurnal_9h = bool(
            "natural_diurnal_sky_trajectory" in res_sh_nav.get("stacked_layers", [])
            and float(res_sh_nav["posterior_mean_lat_deg"]) < -15.0
            and float(res_sh_nav.get("hemisphere_probability", 0.0)) >= 0.90
            and prov_sh["human_signals_used"] is False
            and not prov_sh["alerts"]
            and geodesic_distance_km(float(res_sh_nav["posterior_mean_lat_deg"]), float(res_sh_nav["posterior_mean_lon_deg"]), sh_lat_t, sh_lon_t) <= 1400.0
        )

    all_ok = (
        all_ok and ok_docstrings and ok_bindings and ok_clock and ok_ori_sat and ok_ori_sw and ok_arr_pw and ok_arr_tr and ok_arr_fd
        and ok_sense_oc and ok_sense_sh and ok_sense_fl and ok_audit and ok_tectonic and ok_sprites
        and ok_grid and ok_cosmo and ok_slam and ok_deskew and ok_inspect and ok_gran_sw and ok_tomo_q
        and ok_hi_stack and ok_gal_ms and ok_vhf_consec and ok_fast_nat_10m and ok_diurnal_9h
    )

    out = {
        "selftest_ok": bool(all_ok),
        "evaluation_scope": "SYNTHETIC_FORWARD_MODEL_UNIT_TESTS_ONLY",
        "empirical_rf_hardware": False,
        "source_invariants": {
            "one_line_docstrings_ok": bool(ok_docstrings),
            "single_module_bindings_ok": bool(ok_bindings),
            "top_level_definitions": int(n_top_defs),
        },
        "gravimetry": {
            "fused_bursts": tr["n_bursts"],
            "recovered_altitude_km": tr["spherical_free_altitude_km"],
            "recovered_gm_ratio": tr["gm_ratio"],
            "residual_rms_hz": tr["residual_rms_hz"],
        },
        "locate_clock_and_audit": {
            "injected_offset_s": -clk_err_s,
            "recovered_offset_s": res_clk["map_clock_offset_seconds"],
            "residual_error_s": round(clk_err_resid, 2),
            "clock_ok": bool(ok_clock),
            "spoof_audit_ok": bool(ok_audit),
        },
        "origin_recovery": {
            "sso_cubesat_and_gravimetry_ok": bool(ok_ori_sat),
            "oth_skywave_ok": bool(ok_ori_sw),
            "vhf_uhf_consecutive_orbit_ok": bool(ok_vhf_consec),
        },
        "array_and_slam_recovery": {
            "extrasolar_parallax_sieve_ok": bool(ok_arr_pw),
            "terrestrial_hbt_tdoa_ok": bool(ok_arr_tr),
            "fdoa_6dof_thruster_burn_ok": bool(ok_arr_fd),
            "zero_anchor_parasitic_slam_ok": bool(ok_slam),
            "slam_mean_baseline_err_km": round(mean_bl_err_km, 2),
            "parasitic_crystal_deskew_ok": bool(ok_deskew),
            "passband_inspect_crlb_and_cyclic_ok": bool(ok_inspect),
            "skywave_2dcaf_closure_and_clone_cal_ok": bool(ok_gran_sw),
            "twilight_tomography_and_spoof_quarantine_ok": bool(ok_tomo_q),
        },
        "sense_and_cosmography_recovery": {
            "bragg_ocean_current_ok": bool(ok_sense_oc),
            "ionospheric_nwave_shock_ok": bool(ok_sense_sh),
            "solar_xray_flare_ok": bool(ok_sense_fl),
            "tectonic_chapman_strip_ok": bool(ok_tectonic),
            "oceanic_sprites_ok": bool(ok_sprites),
            "continental_grid_synchrophasor_ok": bool(ok_grid),
            "tabula_rasa_alien_cosmography_ok": bool(ok_cosmo),
            "hi21cm_stack_birdie_excision_ok": bool(ok_hi_stack),
            "galactic_multisession_ivw_ok": bool(ok_gal_ms),
            "fast_10min_pure_natural_ok": bool(ok_fast_nat_10m),
            "diurnal_4wave_pure_natural_ok": bool(ok_diurnal_9h),
        },
        "synthetic_forward_model_unit_tests": bench_results,
    }
    if not all_ok:
        print(json.dumps(out, indent=2))
        raise SystemExit(1)
    return out


# ---------------------------------------------------------------------------
# Provenance Classification and Toolbox Registry
# ---------------------------------------------------------------------------

_HUMAN_LAYERS = {
    "leo_coplanar_doppler": "artificial LEO satellite downlinks",
    "earth_j3_gravimetry": "artificial LEO orbital tracks",
    "sso_ltan_doppler": "sun-synchronous satellite beacons",
    "chapman_muf_cutoff": "terrestrial HF broadcast/utility skywave",
    "hf_skywave_terminator_doppler": "terrestrial HF skywave carriers",
    "vhf_meteor_apex_rate": "terrestrial FM/VHF transmitters (meteor-scattered)",
    "vhf_meteor_diffusion_decay": "terrestrial FM transmitters (meteor-scattered)",
    "lband_1090m_diurnal": "1,090 MHz aviation transponders",
}

_TOOLBOX_REGISTRY = {
    "CORE_BLIND_SKY": {
        "description": "Almanac-free, map-free single-receiver blind positioning, sky radiometry, 21 cm HI, and cosmography.",
        "commands": ["survey", "locate", "hi", "origin", "cosmography"],
    },
    "ZERO_ANCHOR_SLAM": {
        "description": "Sky-bootstrapped Radio SLAM solving anonymous, clock-scrambled receivers and emitters jointly.",
        "commands": ["array --nodes"],
    },
    "CONVENTIONAL_TDOA_TOOLBOX": {
        "description": "Known-station multi-signal discovery, harvesting, passband inspection, cycle-closure correlation, and TDOA/FDOA triangulation.",
        "commands": ["discover", "harvest", "inspect", "correlate", "array"],
    },
    "EARTH_SYSTEM_SENSE_TOOLBOX": {
        "description": "Passive environmental and infrastructure sensing (Bragg ocean, flares, N-waves, tectonic F2, sprites, AC grid).",
        "commands": ["sense"],
    },
    "SYNTHETIC_VERIFICATION": {
        "description": "Closed-loop algebraic unit tests on forward equations (not empirical RF measurements).",
        "commands": ["selftest"],
    },
}


def _build_provenance(cmd: str, args: argparse.Namespace, res: dict) -> dict:
    """Classify subcommand toolbox membership and emit alerts whenever conventional triangulation or human signals are used."""
    human_sources: list[str] = []
    alerts: list[str] = []
    conv_tdoa = False

    if cmd == "selftest":
        toolbox = "SYNTHETIC_VERIFICATION"
        alerts.append("SYNTHETIC_ONLY: closed-loop forward-model unit tests; not empirical RF hardware measurements.")
    elif cmd == "toolbox":
        toolbox = "TOOLBOX_REGISTRY"
    elif cmd in ("discover", "harvest", "inspect", "correlate"):
        toolbox = "CONVENTIONAL_TDOA_TOOLBOX"
        conv_tdoa = True
        human_sources.append("public WebSDR directory metadata and multi-station RF emissions")
        alerts.append(f"CONVENTIONAL_TDOA_TOOLBOX: '{cmd}' belongs to the standard multi-receiver triangulation workbench, not single-receiver blind navigation.")
        alerts.append("HUMAN_SIGNALS: relies on public networked receiver directories and/or manmade terrestrial/orbital RF transmissions.")
    elif cmd == "array":
        if getattr(args, "nodes", None):
            toolbox = "ZERO_ANCHOR_SLAM"
            if not getattr(args, "natural_only", False):
                human_sources.append("opportunistic shared RF emitters/skywave seeds")
                alerts.append("HUMAN_SIGNALS: zero-anchor SLAM ran without --natural-only (may ingest opportunistic human RF emissions).")
        else:
            toolbox = "CONVENTIONAL_TDOA_TOOLBOX"
            conv_tdoa = True
            human_sources.append("known-station TDOA/FDOA baselines and correlated RF emitters")
            alerts.append("CONVENTIONAL_TDOA_TOOLBOX: known-station multi-signal triangulation active (trusted peer coordinates, not single-receiver blindfix).")
            alerts.append("HUMAN_SIGNALS: cross-correlates external RF transmissions across networked receivers unless gated strictly to natural sferics.")
    elif cmd == "sense":
        toolbox = "EARTH_SYSTEM_SENSE_TOOLBOX"
        m_s = str(getattr(args, "mode", "auto")).lower()
        human_sources.append(f"sense:{m_s} (human infrastructure/broadcast carrier illumination or AC power grid)")
        alerts.append(f"HUMAN_SIGNALS: 'sense --mode {m_s}' relies on anthropogenic RF illumination or AC mains harmonics.")
    elif cmd == "locate":
        toolbox = "CORE_BLIND_SKY"
        if getattr(args, "ephem", False):
            pass
        elif getattr(args, "tle", None):
            human_sources.extend(["offline TLE satellite almanac", "artificial LEO satellite downlinks"])
            alerts.append("HUMAN_SIGNALS: '--tle' benchmark uses an external satellite almanac and artificial spacecraft transmissions.")
        else:
            used_layers = list(res.get("stacked_layers") or [])
            for ly in used_layers:
                if ly in _HUMAN_LAYERS:
                    human_sources.append(_HUMAN_LAYERS[ly])
            if not getattr(args, "natural_only", False) and not human_sources and res.get("mode") != "ZENITH_EPHEMERIS":
                human_sources.append("non-natural-only solver mode (opportunistic human RF enabled)")
            if human_sources:
                alerts.append("HUMAN_SIGNALS: solution includes human RF signals (" + "; ".join(sorted(set(human_sources))) + "). Pass --no-satellites --natural-only for pure natural sky.")
    elif cmd == "survey":
        toolbox = "CORE_BLIND_SKY"
        if getattr(args, "allow_tx", False):
            human_sources.append("active local Flipper harmonic pilot transmission (--allow-tx)")
        if not getattr(args, "no_satellites", False):
            human_sources.append("artificial LEO/SSO satellite downlinks")
        if not getattr(args, "natural_only", False):
            human_sources.append("opportunistic HF skywave, FM meteor-scatter, and 1,090 MHz radar channels")
        if human_sources:
            alerts.append("HUMAN_SIGNALS: survey captures/uses human RF signals (" + "; ".join(human_sources) + "). Pass --no-satellites --natural-only for pure natural capture.")
    elif cmd == "origin":
        toolbox = "CORE_BLIND_SKY"
        cls = str(res.get("classification", ""))
        if cls != "SIDEREAL_EXTRASOLAR":
            human_sources.append(f"classified artificial/terrestrial signal ({cls or 'orbital/terrestrial'})")
            alerts.append("HUMAN_SIGNALS: 'origin' is analyzing a human-made orbital, airborne, or terrestrial RF emitter.")
    elif cmd == "hi":
        toolbox = "CORE_BLIND_SKY"
        if getattr(args, "flipper_pilot", False):
            human_sources.append("active Flipper sub-GHz harmonic pilot (--flipper-pilot)")
            alerts.append("HUMAN_SIGNALS: '--flipper-pilot' relies on a local human-generated RF calibration tone.")
    elif cmd == "cosmography":
        toolbox = "CORE_BLIND_SKY"
        if res.get("orbital_passes_used", 0) or res.get("planet_radius_km") is not None:
            human_sources.append("artificial spacecraft orbital Doppler passes")
            alerts.append("HUMAN_SIGNALS: 'cosmography' uses artificial spacecraft Doppler passes alongside natural Galactic/solar/HI channels.")
    else:
        toolbox = "CORE_BLIND_SKY"

    return {
        "toolbox": toolbox,
        "conventional_triangulation": conv_tdoa,
        "human_signals_used": bool(human_sources),
        "human_signal_sources": sorted(set(human_sources)),
        "alerts": alerts,
    }


def solve_toolbox(_args: argparse.Namespace) -> dict:
    """Return the structured registry of blindfix toolboxes and pure-natural versus human-signal command tiers."""
    return {
        "mode": "BLINDFIX_TOOLBOX_REGISTRY",
        "pure_natural_commands": [
            "survey --no-satellites --natural-only",
            "locate --no-satellites --natural-only",
            "hi (passive 21 cm HI / --calibrate-ppm)",
            "array --nodes --natural-only (zero-anchor natural SLAM)",
        ],
        "toolboxes": _TOOLBOX_REGISTRY,
    }


# ---------------------------------------------------------------------------
# Command-Line Interface
# ---------------------------------------------------------------------------

def _add_discovery_filter_args(parser: argparse.ArgumentParser) -> None:
    """Attach receiver hardware, region, and GDOP filtering flags to an argparse subparser."""
    parser.add_argument("--gps-only", action="store_true", help="Restrict to hardware GPSDO-disciplined receivers")
    parser.add_argument("--genuine-kiwi", action="store_true", help="Exclude 122.88 MHz Web-888/RaspSDR clones with distinct DDC group delay")
    parser.add_argument("--bbox", default=None, help="Geographic bounding box 'lat_min,lat_max,lon_min,lon_max'")
    parser.add_argument("--near", default=None, help="Geodesic cap 'lat,lon,radius_km'")
    parser.add_argument("--target", default=None, help="Azimuthal 12-sector GDOP stratification center 'lat,lon'")


def _add_cohort_args(parser: argparse.ArgumentParser, default_sec: float = 8.0) -> None:
    """Attach multi-station cohort input and live-discovery flags to an argparse subparser."""
    parser.add_argument("--cohort", default=None, help="Harvested cohort directory or manifest.json preserving GPSDO UTC epochs")
    parser.add_argument("--window-s", nargs=2, type=float, metavar=("START_S", "END_S"), default=None, help="Optional relative time slice [start_s, end_s] for burst/TDMA isolation")
    parser.add_argument("--stations", nargs="*", default=[], help="Station specs 'lat,lon,path_or_uri' (.wav/.iq/.json, kiwi://, spyserver://, https://)")
    parser.add_argument("--stations-file", default=None, help="Text or JSON file of station specs")
    parser.add_argument("--auto-global", action="store_true", help="Automatically discover and ingest online open KiwiSDR/SpyServer nodes")
    parser.add_argument("--network", default="all", choices=["all", "kiwi", "spyserver"], help="Public directory pool for discovery")
    parser.add_argument("--seconds", type=float, default=default_sec, help=f"Capture seconds for live discovery (default: {default_sec})")
    parser.add_argument("--min-spacing-km", type=float, default=0.0, help="Minimum geodesic spacing in km")
    parser.add_argument("--max-stations", type=int, default=0, help="Station cap (0 = all reachable online stations)")
    parser.add_argument("--max-parallel", type=int, default=28, help="Concurrent capture threads (default: 28)")
    _add_discovery_filter_args(parser)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser and all subcommand definitions."""
    ap = argparse.ArgumentParser(description="Almanac-free, geographic-data-free, zero-bit terrestrial geolocation, interferometry, planetary sensing, gravimetry, and 21 cm spectroscopy.")
    ap.add_argument("--port", default=None, help="Optional Flipper serial port override")
    ap.add_argument("--quiet-alerts", action="store_true", help="Suppress stderr provenance/human-signal alerts (JSON provenance block is still included)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tb = sub.add_parser("toolbox", help="[META] List categorized toolboxes and pure-natural vs. human-signal command tiers.")
    p_tb.set_defaults(func=solve_toolbox)

    p_st = sub.add_parser("selftest", help="[SYNTHETIC] Run closed-loop synthetic forward-model unit tests (solver math only, not empirical RF accuracy).")
    p_st.set_defaults(func=solve_selftest)

    p_ds = sub.add_parser("discover", help="[TDOA-TOOLBOX] Discover, filter, and GDOP-stratify online global KiwiSDR and SpyServer receivers.")
    p_ds.add_argument("--freq-khz", type=float, default=14074.0, help="Target center frequency in kHz")
    p_ds.add_argument("--freq-mhz", type=float, default=None, help="Alternative target center frequency in MHz")
    p_ds.add_argument("--seconds", type=float, default=14.0, help="Nominal URI capture duration in seconds")
    p_ds.add_argument("--network", default="all", choices=["all", "kiwi", "spyserver"])
    p_ds.add_argument("--max-stations", type=int, default=32, help="Station cap with geodesic/azimuthal stratification (0 = all)")
    p_ds.add_argument("--min-spacing-km", type=float, default=35.0, help="Minimum inter-station spacing in km (default: 35)")
    p_ds.add_argument("--out", default=None, help="Optional output file (.json full metadata or .txt station specs)")
    _add_discovery_filter_args(p_ds)
    p_ds.set_defaults(func=solve_discover)

    p_sv = sub.add_parser("survey", help="[CORE] Capture local SDR sky survey (--out), single LEO Doppler arc (--leo-only), or multi-hour campaign (--out-dir --hours).")
    p_sv.add_argument("--out", default=None, help="Output JSON file for single sky snapshot or --leo-only pass")
    p_sv.add_argument("--out-dir", default=None, help="Output directory for an unattended multi-hour / 24-hour campaign")
    p_sv.add_argument("--hours", type=float, default=24.0, help="Campaign duration in hours when --out-dir is set (<=0 for indefinite continuous recording; default: 24.0)")
    p_sv.add_argument("--leo-only", action="store_true", help="Record a segmented L-band LEO Doppler arc only")
    p_sv.add_argument("--lat", type=float, default=None, help="Optional observer latitude for immediate orbital inversion under --leo-only")
    p_sv.add_argument("--hf-interval-min", type=float, default=30.0)
    p_sv.add_argument("--cluster-interval-hr", type=float, default=3.0)
    p_sv.add_argument("--freq-mhz", type=float, default=1626.25, help="LEO pass center frequency in MHz (default: 1626.25)")
    p_sv.add_argument("--leo-bands", default="", help="Optional comma-separated LEO sentry bands in MHz (e.g. 137.5,436.7)")
    p_sv.add_argument("--segments", type=int, default=3)
    p_sv.add_argument("--seg-seconds", type=float, default=45.0)
    p_sv.add_argument("--gain", type=float, default=49.6)
    p_sv.add_argument("--allow-tx", action="store_true")
    p_sv.add_argument("--ppm", type=float, default=None)
    p_sv.add_argument("--prewarm-seconds", type=float, default=None)
    p_sv.add_argument("--serial-lock-dir", default=None)
    p_sv.add_argument("--no-satellites", action="store_true", help="Record natural ionospheric, meteor, and Galactic observables only")
    p_sv.add_argument("--no-pilot", action="store_true", help="Solve campaign orbital passes in crystal-free drift-projected mode")
    p_sv.add_argument("--natural-only", action="store_true", help="Skip 1,090 MHz secondary radar scan")
    p_sv.add_argument("--no-spinup", action="store_true", help="Disable exponential 3m->6m->cruise startup burst cadence")
    p_sv.add_argument("--with-hi", action="store_true", help="Append a passive 12s folded 1,420.4058 MHz 21 cm HI spectrum at the end of each cruise epoch")
    p_sv.add_argument("--fast-natural", action="store_true", help="Record a 10-minute continuous pure-natural Dicke, riometer, and 21 cm HI burst (--out)")
    p_sv.add_argument("--duration-s", type=float, default=600.0, help="Capture window in seconds for --fast-natural (default: 600.0)")
    p_sv.set_defaults(func=run_survey)

    p_hv = sub.add_parser("harvest", help="[TDOA-TOOLBOX] Harvest synchronized multi-station KiwiSDR + SpyServer IQ cohorts with Kaiser-sinc UTC alignment.")
    p_hv.add_argument("--out-dir", required=True, help="Output directory for synchronized .cf32 streams, stations.txt, and manifest.json")
    p_hv.add_argument("--freq-khz", type=float, default=20.0, help="Center frequency in kHz (for LF/HF KiwiSDR + SpyServer)")
    p_hv.add_argument("--freq-mhz", type=float, default=None, help="Alternative center frequency in MHz (overrides --freq-khz when set)")
    p_hv.add_argument("--stations", nargs="*", default=[], help="Optional explicit station specs to harvest")
    p_hv.add_argument("--stations-file", default=None, help="Optional file of station specs from 'discover'")
    p_hv.add_argument("--seconds", type=float, default=14.0, help="Capture seconds per wave (default: 14.0)")
    p_hv.add_argument("--network", default="all", choices=["all", "kiwi", "spyserver"], help="Public directory pool to harvest")
    p_hv.add_argument("--max-stations", type=int, default=0, help="Station cap (0 = every reachable open receiver worldwide)")
    p_hv.add_argument("--min-spacing-km", type=float, default=0.0, help="Optional minimum geodesic spacing in km")
    p_hv.add_argument("--max-parallel", type=int, default=28, help="Concurrent sockets per wave (default: 28)")
    _add_discovery_filter_args(p_hv)
    p_hv.set_defaults(func=run_harvest)

    p_in = sub.add_parser("inspect", help="[TDOA-TOOLBOX] Segment passband emissions and compute Gabor TDOA CRLB, Spectral Kurtosis, and cyclostationary rates.")
    p_in.add_argument("input_source", nargs="?", default=None, help="Cohort directory, manifest.json, IQ/WAV file, or live URI")
    _add_cohort_args(p_in, default_sec=10.0)
    p_in.add_argument("--freq-mhz", type=float, default=None, help="Center frequency in MHz (for headerless IQ files)")
    p_in.add_argument("--freq-khz", type=float, default=None, help="Center frequency in kHz")
    p_in.add_argument("--rate-hz", type=int, default=48_000, help="Default sample rate in Hz for headerless IQ files")
    p_in.add_argument("--min-snr-db", type=float, default=6.0, help="Minimum excess SNR in dB per station (default: 6.0)")
    p_in.add_argument("--merge-gap-hz", type=float, default=200.0, help="Sub-band merge gap in Hz for tone combs/FSK pairs (default: 200)")
    p_in.set_defaults(func=solve_inspect)

    p_cr = sub.add_parser("correlate", help="[TDOA-TOOLBOX] Extract sub-band delays & LO offsets via 2D CAF/SCOT/FM/HBT and vet baselines by 2-core triangle closure.")
    _add_cohort_args(p_cr, default_sec=12.0)
    p_cr.add_argument("--freq-mhz", type=float, default=None)
    p_cr.add_argument("--freq-khz", type=float, default=None)
    p_cr.add_argument("--rate-hz", type=int, default=48_000)
    p_cr.add_argument("--bandpass-hz", nargs=2, type=float, metavar=("LO_HZ", "HI_HZ"), default=None, help="Baseband filter bounds [lo_hz, hi_hz]")
    p_cr.add_argument("--notch-hz", nargs=2, type=float, metavar=("LO_HZ", "HI_HZ"), default=None, help="Optional carrier notch [lo_hz, hi_hz]")
    p_cr.add_argument("--method", default="auto", choices=["auto", "caf", "scot", "fm", "hbt"], help="Canonical correlation estimator")
    p_cr.add_argument("--min-snr-db", type=float, default=5.5)
    p_cr.add_argument("--min-z", type=float, default=5.0)
    p_cr.add_argument("--env-lp-hz", type=float, default=0.0, help="Optional envelope low-pass cutoff in Hz for --method hbt")
    p_cr.add_argument("--closure-tol-ms", type=float, default=0.85, help="Huber cycle-closure scale in ms (default: 0.85)")
    p_cr.add_argument("--out", default=None, help="Optional output JSON file of vetted baselines for 'array --delays'")
    p_cr.set_defaults(func=solve_correlate)

    p_lc = sub.add_parser("locate", help="[CORE] Solve whole-Earth cold-start, blackout UTC clock (--lat --lon), spoof audit (--claimed-lat --claimed-lon), --tle fix, or --ephem.")
    p_lc.add_argument("--survey-json", default=None, help="Sky survey JSON file")
    p_lc.add_argument("--hi-stack", default=None, help="Optional hi_21cm_stack.npz path (auto-discovered beside --survey-json if present)")
    p_lc.add_argument("--passes", nargs="*", default=[], help="Optional LEO Doppler pass JSON files (or 2 pass files for --tle)")
    p_lc.add_argument("--lat", type=float, default=None, help="Known station latitude (for blackout UTC clock recovery or --ephem)")
    p_lc.add_argument("--lon", type=float, default=None, help="Known station longitude (for blackout UTC clock recovery or --ephem)")
    p_lc.add_argument("--reference-date", default="", help="Optional YYYY-MM-DD date anchor for blackout clock recovery")
    p_lc.add_argument("--claimed-lat", type=float, default=None, help="Untrusted receiver claimed latitude for spoof/clock audit")
    p_lc.add_argument("--claimed-lon", type=float, default=None, help="Untrusted receiver claimed longitude for spoof/clock audit")
    p_lc.add_argument("--pos-tol-km", type=float, default=250.0)
    p_lc.add_argument("--clock-tol-s", type=float, default=900.0)
    p_lc.add_argument("--tle", default=None, help="Offline TLE catalog for two-pass Doppler geolocation benchmark")
    p_lc.add_argument("--ephem", action="store_true", help="Print zenith J2000 RA/Dec, Galactic (l, b), LST, and LSR radial velocity")
    p_lc.add_argument("--no-satellites", action="store_true")
    p_lc.add_argument("--no-pilot", action="store_true")
    p_lc.add_argument("--natural-only", action="store_true")
    p_lc.add_argument("--beam-model", default="baseline", choices=["baseline", "cosine", "cos2", "monopole_null", "auto"], help="Galactic upper-hemisphere antenna beam pattern or profile-likelihood marginalization (default: baseline)")
    p_lc.set_defaults(func=solve_locate)

    p_or = sub.add_parser("origin", help="[CORE] Classify and locate an orbital, airborne, sidereal, stationary, or OTH skywave emitter, or invert burst orbits.")
    p_or.add_argument("input_file", help="Capture JSON file, raw IQ/WAV file, or live kiwi:///spyserver:// URI")
    p_or.add_argument("--lat", type=float, required=True, help="Observer latitude in degrees")
    p_or.add_argument("--lon", type=float, default=None, help="Observer longitude in degrees (omit to run burst orbital gravimetry only)")
    p_or.add_argument("--freq-mhz", type=float, default=None, help="Nominal center frequency in MHz (for headerless IQ/WAV streams)")
    p_or.add_argument("--rate-hz", type=int, default=2_048_000, help="Sample rate in Hz for raw IQ files (default: 2048000)")
    p_or.add_argument("--no-pilot", action="store_true")
    p_or.set_defaults(func=solve_origin)

    p_ar = sub.add_parser("array", help="[TDOA-TOOLBOX / SLAM] Invert multi-station skywave/waveguide/3D wavefronts, HBT parallax, 6-DOF FDOA, or zero-anchor Radio SLAM (--nodes).")
    _add_cohort_args(p_ar, default_sec=12.0)
    p_ar.add_argument("--delays", default=None, help="Pre-vetted baseline JSON produced by 'correlate --out'")
    p_ar.add_argument("--bandpass-hz", nargs=2, type=float, metavar=("LO_HZ", "HI_HZ"), default=None, help="Baseband sub-band filter [lo_hz, hi_hz]")
    p_ar.add_argument("--notch-hz", nargs=2, type=float, metavar=("LO_HZ", "HI_HZ"), default=None, help="Optional carrier notch [lo_hz, hi_hz]")
    p_ar.add_argument("--all-signals", action="store_true", help="Automatically segment and geolocate every TDOA-viable signal in the passband")
    p_ar.add_argument("--method", default="auto", choices=["auto", "caf", "scot", "fm", "hbt"], help="Correlation estimator when inverting IQ")
    p_ar.add_argument("--propagation", default="auto", choices=["auto", "skywave", "groundwave", "waveguide", "los", "space"], help="Wavefront propagation physics")
    p_ar.add_argument("--min-snr-db", type=float, default=5.5)
    p_ar.add_argument("--min-z", type=float, default=5.0)
    p_ar.add_argument("--env-lp-hz", type=float, default=0.0)
    p_ar.add_argument("--satnogs-obs", nargs="*", type=int, default=None, help="Optional public SatNOGS observation IDs to inspect")
    p_ar.add_argument("--freq-mhz", type=float, default=None, help="Nominal carrier frequency in MHz")
    p_ar.add_argument("--freq-khz", type=float, default=None, help="Nominal carrier frequency in kHz")
    p_ar.add_argument("--rate-hz", type=int, default=48_000, help="Default sample rate for raw headerless IQ files")
    p_ar.add_argument("--nodes", nargs="*", default=None, help="4+ anonymous zero-coordinate receiver JSON files for sky-seeded Radio SLAM")
    p_ar.add_argument("--anchor-node", type=int, default=None, help="Optional reference node index for --nodes SLAM")
    p_ar.add_argument("--anchor-lat", type=float, default=None)
    p_ar.add_argument("--anchor-lon", type=float, default=None)
    p_ar.add_argument("--allow-3d-emitters", action="store_true", help="Solve 3D emitter altitudes alongside station coordinates in SLAM")
    p_ar.add_argument("--natural-only", action="store_true")
    p_ar.set_defaults(func=solve_array)

    p_sn = sub.add_parser("sense", help="[SENSE-TOOLBOX] Passive Earth-system & grid sensing: bragg ocean, flare SWF, shock N-waves, tectonic F2, sprites, or 50/60 Hz grid.")
    p_sn.add_argument("--mode", default="auto", choices=["auto", "bragg", "flare", "shock", "tectonic", "sprites", "grid"])
    p_sn.add_argument("--iq-file", default=None, help="Coastal HF IQ/WAV file or URI for Bragg ocean scatter")
    p_sn.add_argument("--paths", nargs="*", default=None, help="3+ 'tx_lat,tx_lon,rx_lat,rx_lon,path_or_uri' specs for sprites")
    _add_cohort_args(p_sn, default_sec=24.0)
    p_sn.add_argument("--freq-mhz", type=float, default=None, help="Carrier frequency in MHz (for bragg or flare)")
    p_sn.add_argument("--freq-khz", type=float, default=198.0, help="Target RF frequency in kHz for --auto-global grid extraction")
    p_sn.add_argument("--rate-hz", type=int, default=48_000, help="Default sample rate in Hz for headerless IQ streams")
    p_sn.set_defaults(func=solve_sense)

    p_hi = sub.add_parser("hi", help="[CORE] Galactic 1,420.4058 MHz 21 cm spectroscopy (folded, --save-ref, --diff) and crystal ppm calibration (--calibrate-ppm, --flipper-pilot).")
    p_hi.add_argument("--lat", type=float, default=None)
    p_hi.add_argument("--lon", type=float, default=None)
    p_hi.add_argument("--calibrate-ppm", action="store_true", help="Measure receiver ppm offset directly off Galactic 21 cm HI")
    p_hi.add_argument("--flipper-pilot", action="store_true", help="Measure receiver ppm offset off Flipper sub-GHz harmonic (requires --allow-tx)")
    p_hi.add_argument("--save-ref", default=None, help="Record fixed-LO 21 cm reference PSD archive (.npz)")
    p_hi.add_argument("--diff", nargs=2, metavar=("ON_NPZ", "OFF_NPZ"), default=None, help="Difference two fixed-LO 21 cm PSD archives")
    p_hi.add_argument("--cycles", type=int, default=10)
    p_hi.add_argument("--dwell", type=float, default=2.0)
    p_hi.add_argument("--throw-khz", type=float, default=560.0)
    p_hi.add_argument("--seconds", type=float, default=20.0, help="Integration seconds for --save-ref")
    p_hi.add_argument("--gain", type=float, default=49.6)
    p_hi.add_argument("--tsys", type=float, default=580.0)
    p_hi.add_argument("--allow-tx", action="store_true")
    p_hi.add_argument("--ppm", type=float, default=None)
    p_hi.set_defaults(func=solve_hi)

    p_co = sub.add_parser("cosmography", help="[CORE] Tabula Rasa reconstruction of an unknown planet and host star from (c, nu_HI) alone.")
    p_co.add_argument("archive_json", help="Archive JSON containing galactic_series, solar_series, orbital_passes, and hi_21cm_epochs")
    p_co.set_defaults(func=solve_cosmography)

    return ap


def main() -> None:
    """Run the CLI entrypoint with optional BLINDFIX_SSH_HOST remote forwarding and provenance reporting."""
    ssh_host = os.environ.get("BLINDFIX_SSH_HOST", "").strip()
    if ssh_host:
        remote_py = os.environ.get("BLINDFIX_REMOTE_PYTHON", "python3")
        remote_sc = os.environ.get("BLINDFIX_REMOTE_SCRIPT", "blindfix.py")
        quoted = " ".join(subprocess.list2cmdline([a]) for a in sys.argv[1:])
        rc = subprocess.call(["ssh", "-o", "BatchMode=yes", ssh_host, f"{remote_py} {remote_sc} {quoted}"])
        raise SystemExit(rc)
    argv = list(sys.argv[1:])
    if argv and argv[0] == "coldstart-campaign":
        argv[0] = "survey"
    elif argv and argv[0] == "capture":
        argv[0] = "harvest"
    ap = build_parser()
    args = ap.parse_args(argv)
    res = args.func(args)
    if res is not None:
        if isinstance(res, dict):
            prov = _build_provenance(str(args.cmd), args, res)
            res = {"provenance": prov, **res}
            if not getattr(args, "quiet_alerts", False):
                for al in prov["alerts"]:
                    print(f"[ALERT] {al}", file=sys.stderr)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
