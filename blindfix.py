#!/usr/bin/env python3
"""blindfix.py -- Almanac-free, geographic-data-free, zero-bit terrestrial geolocation,
sky-noise tomography, orbital Doppler gravimetry, and 1,420.4058 MHz neutral hydrogen
radiometry from raw radio envelopes and natural celestial emissions.

Supports pure satellite-free, crystal-independent sky navigation (--no-satellites --natural-only)
on any generic IQ/audio receiver, crystal-free orbital Doppler (--no-pilot), 21 cm Galactic
hydrogen sky frequency calibration (hi-pilot), and optional Flipper Zero harmonic standards.

Commands:
    python blindfix.py selftest
    python blindfix.py blind-coldstart --survey-json survey.json --no-satellites --natural-only
    python blindfix.py blind-coldstart --survey-json survey.json --passes pass1.json pass2.json [--no-pilot]
    python blindfix.py coldstart-campaign --out-dir campaign_dir --hours 24 [--no-satellites]
    python blindfix.py blind-clock --survey-json survey.json --lat <deg> --lon <deg>
    python blindfix.py blind-origin capture_or_iq --lat <deg> --lon <deg> [--no-pilot]
    python blindfix.py blind-array --stations lat,lon,file_or_uri ... [--freq-mhz <MHz>]
    python blindfix.py blind-slam --nodes node0.json node1.json node2.json node3.json [--natural-only]
    python blindfix.py blind-cosmography alien_archive.json
    python blindfix.py blind-audit --survey-json survey.json --claimed-lat <deg> --claimed-lon <deg>
    python blindfix.py blind-sense [--iq-file ocean.wav --freq-mhz 14.0 | --shock-stations ... | --flare-stations ...]
    python blindfix.py blind-tectonic --stations lat,lon,epochs.json ...
    python blindfix.py blind-sprites --paths tx_lat,tx_lon,rx_lat,rx_lon,path.json ...
    python blindfix.py blind-grid --stations lat,lon,iq_or_json ... [--rate-hz 48000]
    python blindfix.py blind-haloscope [--auto-global | --stations-file nodes.txt | --modes-only]
    python blindfix.py blind-harvest --freq-khz 20.0 --seconds 10 --out-dir global_run [--max-stations 0]
    python blindfix.py hi-pilot [--lat <deg> --lon <deg>] --cycles 12
    python blindfix.py pilot --allow-tx
    python blindfix.py leo-arc --segments 3 --seg-seconds 45 [--allow-tx] --out pass1.json
    python blindfix.py fit-orbit pass1.json --lat <deg> [--no-pilot]
    python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 [--no-satellites] --out survey.json
    python blindfix.py tle-locate pass1.json pass2.json --tle catalog.tle
    python blindfix.py ephem --lat <deg> --lon <deg>
    python blindfix.py hi-folded --lat <deg> --lon <deg> --cycles 10
    python blindfix.py hi-ref --lat <deg> --lon <deg> --out on.npz
    python blindfix.py hi-diff --on on.npz --off off.npz

Self-contained single-file implementation requiring Python 3.10+ and numpy (scipy optional;
pyserial optional when --allow-tx drives a Flipper Zero; accepts generic BLINDFIX_IQ_CMD
receivers or rtl_sdr). Contains zero satellite almanacs, zero decoded packet bits, and zero
embedded geographic, political, electrical-grid, or broadcast-allocation tables.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import datetime
import gzip
import hashlib
import io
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

# Universal physical and astronomical constants only -- zero geographic coordinates or regional maps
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

# Universal CODATA SI & Standard Halo Model constants for planetary cavity / transducer haloscopy
E_CHARGE = 1.602176634e-19
HBAR_J_S = 1.054571817e-34
K_BOLTZ = 1.380649e-23
M_ELECTRON = 9.1093837015e-31
M_PROTON = 1.67262192369e-27
M_ION_OPLUS = 16.0 * M_PROTON
MU0_SI = 1.25663706212e-6
EPS0_SI = 1.0 / (MU0_SI * C_MPS * C_MPS)
ETA0_OHM = MU0_SI * C_MPS
HBAR_EV_S = HBAR_J_S / E_CHARGE
HBARC_GEV_M = HBAR_J_S * C_MPS / (E_CHARGE * 1.0e9)
PE2_PER_DENSITY = (E_CHARGE ** 2) / (M_ELECTRON * EPS0_SI * C_MPS * C_MPS)
RHO_HALO_GEV_CM3 = 0.45
RHO_HALO_J_M3 = RHO_HALO_GEV_CM3 * 1.0e9 * E_CHARGE * 1.0e6
Q_HALO = 1.0e6
POLARIZATION_RMS = math.sqrt(1.0 / 3.0)
B_HALO_T = math.sqrt(2.0 * RHO_HALO_J_M3 * MU0_SI)
KAPPA_PER_G = math.sqrt(2.0 * RHO_HALO_GEV_CM3 * ((HBARC_GEV_M * 100.0) ** 3)) / HBARC_GEV_M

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
    """Decode raw IQ or stereo WAV captures from any generic radio front end (cu8, cs8, cs16, cf32, wav)."""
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
    nsamp = int(round(rate_hz * seconds))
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
            p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=seconds + 30.0, check=False, creationflags=no_win)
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
    if len(iq) > 32768:
        t_start += 32768.0 / float(rate_hz)
        iq = iq[32768:]
    iq -= np.mean(iq)
    return iq, t_start


def measure_flipper_pilot_once(fz: FlipperCLI, sub_info: tuple[str, int, int]) -> dict:
    """Measure Flipper harmonic transfer standard in L-band (e.g. 3 x 433.92 = 1,301.76 MHz or 4 x 315.00 = 1,260.00 MHz)."""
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
    if 1 <= pk < nfft - 1:
        delta = parabolic_peak_offset(
            math.log(float(spec[pk - 1]) + 1e-18),
            math.log(float(spec[pk]) + 1e-18),
            math.log(float(spec[pk + 1]) + 1e-18),
        )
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
    """Probe the attached Flipper Zero hardware for an unlocked sub-GHz band without geographic assumptions."""
    for f_fund, harm_k in [(433_920_000, 3), (315_000_000, 4), (868_350_000, 2), (915_000_000, 1)]:
        fz.write_text(sub_path, make_raw_sub([40000, -1000] * 18, freq_hz=f_fund))
        probe = fz.cmd(f"subghz tx_from_file {sub_path} 1 0", timeout=5.0)
        if "restricted" not in probe.lower() and "error" not in probe.lower() and "blocked" not in probe.lower():
            return (sub_path, f_fund, f_fund * harm_k)
    raise RuntimeError("All candidate sub-GHz pilot frequencies were rejected by Flipper firmware; pass --ppm <val> instead")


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
    return fn(None, ("", 0, 0))


# ---------------------------------------------------------------------------
# Numerical, Astronomical, Ionospheric, and Orbital Physics Core
# ---------------------------------------------------------------------------

def psd_welch(iq: np.ndarray, nfft: int = 1024) -> np.ndarray:
    nseg = len(iq) // nfft
    win = np.hanning(nfft).astype(np.float32)
    p = (np.abs(np.fft.fftshift(np.fft.fft(iq[: nseg * nfft].reshape(nseg, nfft) * win, axis=1), axes=1)) ** 2).mean(axis=0).astype(np.float64)
    mid = nfft // 2
    p[mid - 2 : mid + 3] = 0.5 * (p[mid - 4] + p[mid + 4])
    return p


def solve_nls(res_fn, x0_arr, lo_arr=-np.inf, hi_arr=np.inf, soft_scale: float = 0.0, max_nfev: int = 200):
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
    b = WGS84_A * (1.0 - WGS84_F)
    lat_r = math.radians(lat_deg)
    r_ell = math.sqrt(
        ((WGS84_A * WGS84_A * math.cos(lat_r)) ** 2 + (b * b * math.sin(lat_r)) ** 2)
        / ((WGS84_A * math.cos(lat_r)) ** 2 + (b * math.sin(lat_r)) ** 2)
    )
    return r_ell + alt_m


def parabolic_peak_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    """Return sub-sample vertex offset in [-0.5, +0.5] of a 3-point parabola through (-1, y_m1), (0, y_0), (+1, y_p1)."""
    denom = float(y_m1) - 2.0 * float(y_0) + float(y_p1)
    if abs(denom) <= 1e-12:
        return 0.0
    return float(np.clip(0.5 * (float(y_m1) - float(y_p1)) / denom, -0.5, 0.5))


def geodesic_distance_km(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Spherical Haversine great-circle distance in km supporting both Python floats and NumPy broadcasting."""
    p1, l1 = np.radians(lat1_deg), np.radians(lon1_deg)
    p2, l2 = np.radians(lat2_deg), np.radians(lon2_deg)
    hv = np.sin(0.5 * (p2 - p1)) ** 2 + np.cos(p1) * np.cos(p2) * (np.sin(0.5 * (l2 - l1)) ** 2)
    d_km = 2.0 * MEAN_EARTH_R_KM * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, hv))))
    if np.ndim(d_km) == 0:
        return float(d_km)
    return d_km


def great_circle_destination(lat0_deg: float, lon0_deg: float, dist_km, az_deg):
    """Forward spherical great-circle destination (lat_deg, lon_deg) at distance dist_km and bearing az_deg."""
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
    """Low-precision J2000 solar ephemeris and GMST (radians) for scalar or array Unix timestamps."""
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
    """Apparent local solar phase tau (0 at midnight, pi at solar noon) in radians."""
    gmst_r, ra_s, *_ = j2000_solar_gmst(unix_ts)
    return gmst_r + np.radians(lon_deg) - ra_s + math.pi


def wgs84_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n_c = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    return np.array([
        (n_c + alt_m) * math.cos(lat) * math.cos(lon),
        (n_c + alt_m) * math.cos(lat) * math.sin(lon),
        (n_c * (1.0 - WGS84_E2) + alt_m) * math.sin(lat),
    ])


def spherical_segment_distance_km(u_pts: np.ndarray, u_tx: np.ndarray, u_rx: np.ndarray) -> np.ndarray:
    """Exact spherical distance (km) from unit 3-vector(s) u_pts (shape (3,) or (3, N)) to minor great-circle arc u_tx -> u_rx."""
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
    """Vectorized 1D spherical Chapman MUF integration across K arbitrary (lat_k, lon_k) station coordinates."""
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
    """Integrate the 24-hour spherical Chapman photoionization-recombination ODE across (lat, lon).

    Uses an exact longitudinal Fourier multiplier when lons_deg forms a uniform 360-deg ring (38x speedup)
    and falls back to the 57-step causal recurrence on partial longitude slices.
    """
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
            dlt = parabolic_peak_offset(
                math.log(float(sp_row[full_idx - 1]) + 1e-18),
                math.log(float(sp_row[full_idx]) + 1e-18),
                math.log(float(sp_row[full_idx + 1]) + 1e-18),
            )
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
    ecc_frozen: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    lat = math.radians(lat_deg)
    n_curv = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    r_xy = (n_curv + alt_m) * math.cos(lat)
    r_z = (n_curv * (1.0 - WGS84_E2) + alt_m) * math.sin(lat)

    a_bar = WGS84_A + h_km * 1000.0
    n_bar = math.sqrt(gm_val / (a_bar ** 3))
    inc = math.radians(inc_deg)
    ci, si = math.cos(inc), math.sin(inc)
    si2 = si * si
    gam = 0.5 * WGS84_J2 * ((WGS84_A / a_bar) ** 2)

    raan_dot = -3.0 * gam * n_bar * ci
    raan_t = raan + raan_dot * t
    om_u = n_bar * (1.0 + 3.0 * gam * (4.0 * ci * ci - 1.0))
    u = u0 + om_u * t
    r_orb = a_bar * (1.0 - 0.5 * gam * (3.0 * si2 - 2.0))

    cu, su = np.cos(u), np.sin(u)
    co, so = np.cos(raan_t), np.sin(raan_t)
    if ecc_frozen == 0.0:
        xs = r_orb * (co * cu - so * su * ci)
        ys = r_orb * (so * cu + co * su * ci)
        zs = r_orb * (su * si)
        vt = r_orb * om_u
        vxs = vt * (-co * su - so * cu * ci) - raan_dot * ys
        vys = vt * (-so * su + co * cu * ci) + raan_dot * xs
        vzs = vt * (cu * si)
    else:
        # J3 pear-shaped Earth frozen eccentricity (argp = +pi/2 over North Pole): r = r_orb*(1 - e*sin u)
        er_x, er_y, er_z = co * cu - so * su * ci, so * cu + co * su * ci, su * si
        et_x, et_y, et_z = -co * su - so * cu * ci, -so * su + co * cu * ci, cu * si
        r_ef = r_orb * (1.0 - ecc_frozen * su)
        vr_ef = -r_orb * om_u * ecc_frozen * cu
        vt_ef = r_orb * om_u * (1.0 + ecc_frozen * su)
        xs, ys, zs = r_ef * er_x, r_ef * er_y, r_ef * er_z
        vxs = vr_ef * er_x + vt_ef * et_x - raan_dot * ys
        vys = vr_ef * er_y + vt_ef * et_y + raan_dot * xs
        vzs = vr_ef * er_z + vt_ef * et_z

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
    """Fold multi-channel FDMA bursts onto a single reference carrier via 2D kinematic graph segmentation
    and Huber-quintic RANSAC multiplicative Doppler ratio estimation (zero hardcoded frequencies or steps).
    """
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

    for i in range(n):
        for j in range(i + 1, n):
            dt = t_rel[j] - t_rel[i]
            if dt > 45.0:
                break
            df = f_all[j] - f_all[i]
            if dt < 0.03:
                if abs(df) <= 600.0:
                    parent[_find(i)] = _find(j)
            else:
                if abs(df) <= 26_000.0 and (-750.0 * dt - 250.0) <= df <= (50.0 * dt + 250.0):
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
                inl_c = np.abs(fk_s / float(r_cand) - fp0) <= 60.0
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
            s_cur = solve_nls(lambda c: np.polyval(c, (t_j - t_mid) / t_half) - df_j, x_init, -np.inf, np.inf, soft_scale=18.0)
            deg_p = deg_j
            refined: list[tuple[np.ndarray, float]] = [(c0, 1.0)]
            for ck, rk in matched[1:]:
                fp_k = f_ref + np.polyval(s_cur.x, (t_rel[ck] - t_mid) / t_half)
                inl_k = np.abs(f_all[ck] / rk - fp_k) <= 55.0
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


def _extract_dominant_track_from_file(json_path: str, ignore_pilots: bool = False) -> tuple[np.ndarray, np.ndarray, float, bool]:
    d = json.loads(pathlib.Path(json_path).read_text(encoding="utf-8"))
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
        t_tca_p, psi_p, h_p, df0_p, df1_p = float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        ro = r_e + h_p * 1000.0
        om = math.sqrt(GM_EARTH / (ro ** 3))
        tau = dt - t_tca_p
        cpsi = math.cos(psi_p) * np.cos(om * tau)
        rho = np.sqrt(r_e ** 2 + ro ** 2 - 2.0 * r_e * ro * cpsi)
        rdot = (r_e * ro * math.cos(psi_p) * om * np.sin(om * tau)) / rho
        ftx = f_ref + df0_p + df1_p * (dt - dt_mid)
        return (ftx - ftx * (rdot / C_MPS)) - fs_a

    drift_lim = 0.05 if has_live_pilot else 15.0
    p0 = np.array([dt_mid, 0.05, 780.0, float(np.median(fs_a) - f_ref), 0.0])
    lo = [-250.0, 1e-4, 350.0, -120000.0, -drift_lim]
    hi = [float(dt[-1]) + 250.0, 0.55, 1800.0, 120000.0, +drift_lim]
    s1 = solve_nls(_sph_fit, p0, lo, hi, soft_scale=80.0)
    s2 = solve_nls(_sph_fit, s1.x, lo, hi, soft_scale=25.0)
    inl = np.abs(_sph_fit(s2.x)) < (120.0 if has_live_pilot else 160.0)
    ts_in, fs_in = ts_a[inl], fs_a[inl]
    if len(ts_in) < 8 or float(ts_in[-1] - ts_in[0]) < 20.0 or float(fs_in[-1] - fs_in[0]) > -800.0:
        return np.array([]), np.array([]), f_ref, has_live_pilot
    return ts_in, fs_in, f_ref, has_live_pilot


def _extract_iono_epochs_from_file(json_path: str) -> list[dict]:
    d = json.loads(pathlib.Path(json_path).read_text(encoding="utf-8"))
    epochs = []
    if isinstance(d.get("ionosphere_epochs"), list):
        epochs.extend(d["ionosphere_epochs"])
    blk = d.get("ionosphere")
    if isinstance(blk, dict) and "bands" in blk:
        epochs.append(blk)
    return epochs


def _tle_ecef(l1: str, l2: str, unix_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
# Subcommand Implementations
# ---------------------------------------------------------------------------

def cmd_ephem(args: argparse.Namespace) -> None:
    print(json.dumps(astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), args.lat, args.lon), indent=2))


def cmd_pilot(args: argparse.Namespace) -> None:
    if not args.allow_tx:
        raise SystemExit("pilot transmits on an unlocked sub-GHz band and requires --allow-tx")
    res = with_pilot_session(True, None, args.port, lambda fz, sub: measure_flipper_pilot_once(fz, sub))
    print(json.dumps(res, indent=2))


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
    """Symmetric dual-LO frequency-switched 21 cm capture, robust polynomial baseline removal, and folding."""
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


def cmd_hi_pilot(args: argparse.Namespace) -> None:
    """Measure absolute receiver ppm offset directly off Galactic 1,420.40575177 MHz neutral hydrogen."""
    idx_offsets, folded, _, _, df_bin = capture_folded_hi_spectrum(
        int(round(HI_REST_HZ)), args.cycles, args.dwell, args.throw_khz, args.gain, 4096, 160_000.0, "hip"
    )
    folded_sm = np.convolve(folded, np.ones(16) / 16.0, mode="same")
    f_off_hz = idx_offsets * df_bin
    v_corr_kms = 0.0
    if args.lat is not None and args.lon is not None:
        v_corr_kms = astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), args.lat, args.lon)["v_obs_lsr_proj_kms"]
    f_expect_shift = HI_REST_HZ * (-v_corr_kms / C_KMS)
    srch = np.abs(f_off_hz - f_expect_shift) <= 220_000.0
    w_pos = np.maximum(0.0, folded_sm[srch] - float(np.percentile(folded_sm[srch], 35)))
    if float(np.sum(w_pos)) > 1e-12:
        f_meas_off = float(np.sum(w_pos * f_off_hz[srch]) / np.sum(w_pos))
    else:
        f_meas_off = float(f_off_hz[srch][int(np.argmax(folded_sm[srch]))])
    ppm_hi = 1e6 * (f_expect_shift - f_meas_off) / HI_REST_HZ
    wing_sig = float(np.std(folded_sm[np.abs(f_off_hz - f_meas_off) > 180_000.0])) + 1e-12
    pk_snr = float(np.max(folded_sm[srch]) / wing_sig)
    print(json.dumps({
        "t": round(time.time(), 3),
        "hi_rest_hz": HI_REST_HZ,
        "lsr_correction_kms": round(v_corr_kms, 3),
        "centroid_offset_hz": round(f_meas_off, 2),
        "ppm": round(ppm_hi, 4),
        "line_snr_sigma": round(pk_snr, 2),
    }, indent=2))


def cmd_hi_folded(args: argparse.Namespace) -> None:
    def _run(fz, sub):
        ppm_in = 0.0 if args.ppm is None else float(args.ppm)
        pilot = measure_flipper_pilot_once(fz, sub) if fz is not None else {"ppm": ppm_in, "t": time.time()}
        ephem = astro_zenith_and_lsr(datetime.datetime.now(datetime.timezone.utc), args.lat, args.lon)
        f_center_sdr = int(round(HI_REST_HZ * (1.0 + pilot["ppm"] * 1e-6)))
        idx_offsets, folded, r_flat, clean_fit, df_bin = capture_folded_hi_spectrum(
            f_center_sdr, args.cycles, args.dwell, args.throw_khz, args.gain, 1024, 145_000.0, "hi"
        )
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
        ppm_in = 0.0 if args.ppm is None else float(args.ppm)
        pilot = measure_flipper_pilot_once(fz, sub) if fz is not None else {"ppm": ppm_in, "t": time.time()}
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


def prewarm_receiver(freq_hz: int, rate_hz: int, gain_db: float, seconds: float) -> None:
    """Hold the receiver active before crystal-free Doppler captures so local-oscillator silicon reaches thermal equilibrium."""
    rem = float(seconds)
    idx = 0
    while rem > 0.2:
        step = min(15.0, rem)
        iq_w, _ = capture_iq(freq_hz, rate_hz, gain_db, step, f"warm{idx}")
        del iq_w
        rem -= step
        idx += 1


def cmd_leo_arc(args: argparse.Namespace) -> None:
    def _run(fz, sub):
        f_lo = int(round(args.freq_mhz * 1e6))
        rate = 2_048_000
        ppm_in = 0.0 if args.ppm is None else float(args.ppm)
        pw_s = float(args.prewarm_seconds) if args.prewarm_seconds is not None else (0.0 if fz is not None else 45.0)
        if pw_s > 0.0:
            prewarm_receiver(f_lo, rate, args.gain, pw_s)
        pilots = [measure_flipper_pilot_once(fz, sub)] if fz is not None else [{"t": time.time(), "ppm": ppm_in}]
        all_bursts: list[dict] = []
        for seg_i in range(args.segments):
            if seg_i > 0 and fz is None:
                time.sleep(0.02)
            iq_seg, t_st = capture_iq(f_lo, rate, args.gain, args.seg_seconds, f"leo{seg_i}")
            if fz is not None:
                pilots.append(measure_flipper_pilot_once(fz, sub))
            else:
                pilots.append({"t": time.time(), "ppm": ppm_in})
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
    no_pilot = bool(getattr(args, "no_pilot", False))
    print(json.dumps(fit_tracks_and_invert_orbit(bursts, args.lat, pilots=pilots, ignore_pilots=no_pilot), indent=2))


def cmd_tle_locate(args: argparse.Namespace) -> None:
    tle_lines = [ln.strip() for ln in pathlib.Path(args.tle).read_text(encoding="utf-8").splitlines() if ln.strip()]
    sats = [(tle_lines[i], tle_lines[i + 1], tle_lines[i + 2]) for i in range(0, len(tle_lines) - 2, 3) if tle_lines[i + 1].startswith("1 ")]
    t1, f1, f_ref1, _ = _extract_dominant_track_from_file(args.pass1)
    t2, f2, f_ref2, _ = _extract_dominant_track_from_file(args.pass2)
    sat_p1 = [(name, *_tle_ecef(l1, l2, t1)) for name, l1, l2 in sats]
    sat_p2 = [(name, *_tle_ecef(l1, l2, t2)) for name, l1, l2 in sats]
    seeds = []
    for s_b, (name_b, r2, v2) in enumerate(sat_p2):
        u_m = r2[len(r2) // 2] / np.linalg.norm(r2[len(r2) // 2])
        lat_s = math.degrees(math.asin(float(u_m[2])))
        lon_s = math.degrees(math.atan2(float(u_m[1]), float(u_m[0])))
        for dlon in [-3.5, +3.5]:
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
    print(json.dumps({"solutions": out}, indent=2))


def _measure_multiband_diurnal_addons(include_satellites: bool = True, natural_only: bool = False) -> dict:
    """Sample geographic-data-free higher-frequency diurnal, meteoric, sidereal, and optional orbital channels."""
    out: dict = {}

    # 1) 50.300 MHz 6-meter meteor-scatter & sporadic-E transient ping detector (48 x 50 ms frames)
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
    # Subtract stationary per-bin temporal median so continuous local spurs cancel to 0 dB
    trans50 = mat50 - np.median(mat50, axis=0, keepdims=True)
    trans50_sm = np.median(np.stack([np.roll(trans50, k, axis=1) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)[:, 64:448]
    frame_peaks50 = np.max(trans50_sm, axis=1)
    out["vhf_meteor_50m"] = {
        "ping_frames_6db": int(np.sum(frame_peaks50 >= 6.0)),
        "max_ping_db": round(float(np.max(frame_peaks50)), 2),
    }

    # 2) Optional dual-shell sun-synchronous moving-Doppler & closed-loop S-curve capture (137.500 MHz VHF + 436.750 MHz UHF)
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
        t_b0 = time.time()
        iq_b, _ = capture_iq(f_center_hz, 2_048_000, gain_db, 5.0, tag)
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
        seed_bins_b = np.where(snr_mat_b[0, c0_b:c1_b] >= 8.5)[0] + c0_b
        mov_tracks = 0
        best_snr_b = 0.0
        best_rate_b = 0.0
        best_bin_b = -1
        used_b = -100
        for sb in seed_bins_b:
            if sb - used_b < 8:
                continue
            if float(np.median(snr_mat_b[:, sb])) >= float(snr_mat_b[0, sb]) - 1.5:
                continue
            if float(np.median(snr_mat_b[-3:, sb])) >= float(snr_mat_b[0, sb]) - 2.2:
                continue
            for rate_hz_s in np.linspace(rate_lo, rate_hi, n_rates):
                bins_t = np.clip(np.round(sb + (rate_hz_s * 0.5 * np.arange(n_tb)) / df_bin_b).astype(int), 1, nfft_b - 2)
                if int(bins_t[-1]) > int(sb) - 1:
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
            last_lock_t = t_b0 + 5.0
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
                            dlt = parabolic_peak_offset(
                                math.log(float(pe[b_pk - 1]) + 1e-18),
                                math.log(float(pe[b_pk]) + 1e-18),
                                math.log(float(pe[b_pk + 1]) + 1e-18),
                            )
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

    # 3) Optional 1,090.000 MHz secondary radar: 32s sub-window occupancy + Wick 4th-order cumulant (skipped under --natural-only)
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

    # 4) Multi-band Dicke-ratio Galactic synchrotron sidereal drift scan (49.0 MHz, ITU-protected 408.0 MHz, and 446.5 MHz)
    time.sleep(0.12)
    iq49, _ = capture_iq(49_000_000, 2_048_000, 40.2, 1.3, "gal49")
    pb49 = 10.0 * np.log10(psd_welch(iq49, 4096) + 1e-12)
    del iq49
    med49 = np.median(np.stack([np.roll(pb49, k) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)[448:3648]
    fl49 = float(np.percentile(med49, 20))
    time.sleep(0.10)
    iq408, _ = capture_iq(408_000_000, 2_048_000, 40.2, 1.3, "gal408")
    pb408 = 10.0 * np.log10(psd_welch(iq408, 4096) + 1e-12)
    del iq408
    med408 = np.median(np.stack([np.roll(pb408, k) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)[448:3648]
    fl408 = float(np.percentile(med408, 20))
    time.sleep(0.10)
    iq446, _ = capture_iq(446_500_000, 2_048_000, 40.2, 1.3, "gal446")
    pb446 = 10.0 * np.log10(psd_welch(iq446, 4096) + 1e-12)
    del iq446
    med446 = np.median(np.stack([np.roll(pb446, k) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)[448:3648]
    fl446 = float(np.percentile(med446, 20))
    out["galactic_dicke"] = {
        "fl_49_db": round(fl49, 3),
        "fl_408_db": round(fl408, 3),
        "fl_446_db": round(fl446, 3),
        "diff_408_db": round(fl408 - fl446, 3),
        "diff_db": round(fl49 - fl446, 3),
    }
    return out


def _measure_hf_skywave_epoch(
    include_multiband: bool = True,
    include_satellites: bool = True,
    natural_only: bool = False,
) -> dict:
    """Sample an 8-point 24.8-35.5 MHz upper-HF continuum profile plus multi-band VHF/UHF/L-band observables."""
    t_utc = time.time()
    hf_pts = []
    x_blk = np.linspace(-1.0, 1.0, 16)
    x_core = np.linspace(-1.0, 1.0, 3200)
    # Avoid integer multiples of 16/24/32/48 MHz local oscillator harmonics
    for fm in [24.8, 25.9, 26.5, 27.185, 28.4, 29.6, 31.3, 35.5]:
        time.sleep(0.18)
        iq, _ = capture_iq(int(round(fm * 1e6)), 2_048_000, 49.6, 1.2, "hf")
        pb = psd_welch(iq, 4096)
        pdb = 10.0 * np.log10(pb + 1e-12)
        pdb_med5 = np.median(np.stack([np.roll(pdb, k) for k in (-2, -1, 0, 1, 2)], axis=0), axis=0)
        # Analyze central +/-800 kHz flat passband and remove smooth quadratic IF filter droop
        pdb_core = pdb_med5[448:3648]
        fl = float(np.median(pdb_core))
        y_blk = np.percentile(pdb_core.reshape(16, 200), 25, axis=1)
        base_curve = np.polyval(np.polyfit(x_blk, y_blk, 2), x_core)
        detrended = pdb_core - base_curve
        detrended -= float(np.median(detrended))
        hf_pts.append({
            "f_mhz": fm,
            "floor_db": round(fl, 2),
            "p95_excess_db": round(float(np.percentile(detrended, 95)), 2),
            "p99_excess_db": round(float(np.percentile(detrended, 99)), 2),
            "bins_above_6db": int(np.sum(detrended >= 6.0)),
        })
    ref_floor = float(np.median([p["floor_db"] for p in hf_pts[-4:]]))
    for p in hf_pts:
        p["pll_locked"] = bool(p["floor_db"] >= ref_floor - 14.0)
    res = {"utc": round(t_utc, 3), "bands": hf_pts}
    if include_multiband:
        res.update(_measure_multiband_diurnal_addons(include_satellites=include_satellites, natural_only=natural_only))
    return res


def cmd_coldstart_survey(args: argparse.Namespace) -> None:
    """Record bracketed F2 skywave, meteor, and Galactic epochs plus an optional LEO Doppler pass."""
    no_sats = bool(getattr(args, "no_satellites", False))
    nat_only = bool(getattr(args, "natural_only", False))
    iono_start = _measure_hf_skywave_epoch(include_satellites=(not no_sats), natural_only=nat_only)
    pilots: list[dict] = []
    bursts: list[dict] = []
    if not no_sats:
        ppm_in = 0.0 if args.ppm is None else float(args.ppm)

        def _with_fz(fz, sub):
            f_leo = int(round(args.freq_mhz * 1e6))
            pw_s = float(args.prewarm_seconds) if getattr(args, "prewarm_seconds", None) is not None else (0.0 if fz is not None else 45.0)
            if pw_s > 0.0:
                prewarm_receiver(f_leo, 2_048_000, 49.6, pw_s)
            p_l = [measure_flipper_pilot_once(fz, sub)] if fz is not None else [{"t": time.time(), "ppm": ppm_in}]
            b_l = []
            for si in range(args.segments):
                time.sleep(0.18 if fz is not None else 0.02)
                iq_s, ts_s = capture_iq(f_leo, 2_048_000, 49.6, args.seg_seconds, f"cs_{si}")
                p_l.append(measure_flipper_pilot_once(fz, sub) if fz is not None else {"t": time.time(), "ppm": ppm_in})
                b_l.extend(extract_lband_bursts(iq_s, ts_s, f_leo, 2_048_000))
                del iq_s
            return p_l, b_l

        pilots, bursts = with_pilot_session(args.allow_tx, args.ppm, args.port, _with_fz)
    iono_end = _measure_hf_skywave_epoch(include_satellites=(not no_sats), natural_only=nat_only)
    payload: dict = {"ionosphere_epochs": [iono_start, iono_end]}
    if not no_sats:
        payload["leo_arc"] = {"pilots": pilots, "bursts": bursts}
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(out_p), "bursts": len(bursts), "iono_epochs": 2, "no_satellites": no_sats}, indent=2))


def _project_pass_nuisance(tk: np.ndarray, diff: np.ndarray, project_drift: bool) -> np.ndarray:
    """Analytically project out carrier offset and (in crystal-free mode) 52s Newton-cooling LO self-heating + residual drift."""
    df0_opt = float(np.clip(-np.mean(diff), -120000.0, 120000.0))
    res = diff + df0_opt
    if project_drift and len(tk) >= 8:
        ev = np.exp(-(tk - float(tk[0])) / 52.0)
        ec = ev - float(np.mean(ev))
        ce = float(np.clip(-float(np.sum(ec * res)) / (float(np.sum(ec * ec)) + 1.2), -750.0, 250.0))
        res = res + ce * ec
        tc = tk - float(np.mean(tk))
        c1 = float(np.clip(-float(np.sum(tc * res)) / (float(np.sum(tc * tc)) + 600.0), -4.5, 4.5))
        res = res + c1 * tc
    return res


def _galactic_synchrotron_sky_map(lats_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute expected upper-hemisphere Galactic synchrotron sky curve T_ant(lat, lst) over 320 Fibonacci-sphere pointings."""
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
    gain_sky = np.where(cos_z > 0.05, cos_z * (1.35 - 0.55 * cos_z * cos_z), 0.0)
    t_ant_map = np.sum(gain_sky * t_sky[None, None, :], axis=2) / (np.sum(gain_sky, axis=2) + 1e-12)
    return lst_grid, t_ant_map


def closed_form_coldstart_seed(
    rp: list[tuple[np.ndarray, np.ndarray, float]],
    h_seed: float,
    iono_epochs: list[dict],
    project_drift: bool = False,
) -> dict:
    """Exact 3D Euclidean Chord, Spin-Axis Cross-Product, and Spherical Navigational Triangle closed-form solver.

    In the orbital frame where pass 0 closest approach lies along +x and the orbit normal is +z,
    each pass k defines the observer unit vector q_k = (cos(s_k*psi_k)*cos(du_k), cos(s_k*psi_k)*sin(du_k), sin(s_k*psi_k))
    with du_k = omega_orb*(t_k - t_0) - 2*pi*m_k/N. Rigid eastward station rotation around Earth's spin axis z_spin
    at constant latitude phi enforces two exact non-perturbative invariants for all inclinations 0..180 deg:
        1) Equal-latitude chords: ||q_j - q_i|| / (2*sin(0.5*Omega_E*(t_j - t_i))) = cos(phi)
        2) Spin-axis cross product: z_spin = ((q_1 - q_0) x (q_2 - q_0)) / ||...||,  (z_spin . q_0)^2 + cos^2(phi) = 1,
           cos(i) = z_spin_z
    """
    r_e = MEAN_EARTH_R_KM * 1000.0

    def _joint_sph(p: np.ndarray) -> np.ndarray:
        ro = r_e + p[0] * 1000.0
        om = math.sqrt(GM_EARTH / (ro ** 3))
        out = []
        for k, (tk, fk, fr_k) in enumerate(rp):
            t_tca_k, psi_k, df_k = p[1 + 3 * k], p[2 + 3 * k], p[3 + 3 * k]
            dt = tk - t_tca_k
            cpsi = math.cos(psi_k) * np.cos(om * dt)
            rho = np.sqrt(r_e ** 2 + ro ** 2 - 2.0 * r_e * ro * cpsi)
            rdot = (r_e * ro * math.cos(psi_k) * om * np.sin(om * dt)) / rho
            ftx = fr_k + df_k
            diff_k = (ftx - ftx * (rdot / C_MPS)) - fk
            if project_drift and len(tk) >= 8:
                tc_s = tk - float(np.mean(tk))
                df1_s = float(np.clip(-float(np.sum(tc_s * diff_k)) / (float(np.sum(tc_s * tc_s)) + 100.0), -15.0, 15.0))
                diff_k = diff_k + df1_s * tc_s
            out.append(diff_k)
        return np.concatenate(out)

    x0 = [h_seed]
    lo, hi = [max(380.0, h_seed - 140.0)], [min(1650.0, h_seed + 100.0)]
    for tk, fk, fr_k in rp:
        x0.extend([float(np.median(tk)), 0.05, float(np.median(fk) - fr_k)])
        lo.extend([float(tk[0]) - 220.0, 1e-4, -80000.0])
        hi.extend([float(tk[-1]) + 220.0, 0.55, +80000.0])

    sol_s = solve_nls(_joint_sph, np.array(x0), lo, hi, soft_scale=25.0, max_nfev=90)
    h_cf = float(sol_s.x[0])
    a_cf = WGS84_A + h_cf * 1000.0
    n_bar_cf = math.sqrt(GM_EARTH / (a_cf ** 3))
    gam_cf = 0.5 * WGS84_J2 * ((WGS84_A / a_cf) ** 2)
    t_tcas = np.array([float(sol_s.x[1 + 3 * k]) for k in range(len(rp))], dtype=np.float64)
    psis = np.array([abs(float(sol_s.x[2 + 3 * k])) for k in range(len(rp))], dtype=np.float64)

    n_p = len(rp)
    best_cf = None
    for n_cand in range(8, 17):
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
    """Extract PLL-locked, passband-calibrated, monotone-enforced HF band excess profile (f_mhz, excess_db)."""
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
    """Bin (t_utc, value, exposure_weight) into equal-weight circular UTC Voronoi phase cells on S^1."""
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
    """Non-negative Variable Projection log-likelihood of 1D series y_vec against template columns g_mat."""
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
) -> tuple[bool, float, float, float, float]:
    """Invert a 137.5 MHz or 436.75 MHz Doppler S-curve and gate on secular J2 sun-synchronicity resonance."""
    t_r0 = ta_s - ta_s[0]
    fr_s = round(float(np.median(fa_s)), -2)
    h_init, h_lo, h_hi = (825.0, 700.0, 920.0) if band_tag == "137m" else (535.0, 450.0, 680.0)
    i_init, i_lo, i_hi = (98.7, 97.5, 100.2) if band_tag == "137m" else (97.5, 96.8, 99.0)
    rms_cap = 25.0 if band_tag == "137m" else 55.0
    lr_s, ir_s = math.radians(lat_deg), math.radians(i_init)
    lam_s0 = math.asin(float(np.clip(math.tan(lr_s) / math.tan(ir_s), -0.95, 0.95)))
    u0_s0 = math.atan2(math.cos(lr_s) * math.cos(ir_s) * math.sin(lam_s0) + math.sin(lr_s) * math.sin(ir_s), math.cos(lr_s) * math.cos(lam_s0))
    best_sso = (1e18, 0.0, h_init, i_init)
    for br_s in (0, 1):
        rc_s = -lam_s0 if br_s == 0 else math.pi + lam_s0
        us_s = u0_s0 if br_s == 0 else math.pi - u0_s0

        def _sso_res(ps: np.ndarray) -> np.ndarray:
            fp_s = eci_rotating_doppler(t_r0, float(ps[1]), float(ps[0]), float(ps[2]), 0.0, fr_s, lat_deg, inc_deg=float(ps[3]))[0]
            df_s = fp_s - fa_s
            return df_s - np.mean(df_s)

        sol_sso = solve_nls(
            _sso_res,
            np.array([rc_s, us_s, h_init, i_init]),
            [rc_s - 0.55, -2.0 * np.pi, h_lo, i_lo],
            [rc_s + 0.55, 2.0 * np.pi, h_hi, i_hi],
            max_nfev=55,
        )
        rms_sso = float(np.sqrt(np.mean(sol_sso.fun ** 2)))
        if rms_sso < best_sso[0]:
            best_sso = (rms_sso, float(sol_sso.x[0]), float(sol_sso.x[2]), float(sol_sso.x[3]))

    sun_mean_rate = 2.0 * math.pi / (365.24219 * 86400.0)
    a_sso = WGS84_A + best_sso[2] * 1000.0
    n_sso = math.sqrt(GM_EARTH / (a_sso ** 3))
    gam_sso = 0.5 * WGS84_J2 * ((WGS84_A / a_sso) ** 2)
    raan_dot_sso = -3.0 * gam_sso * n_sso * math.cos(math.radians(best_sso[3]))
    j2_res_err = abs(raan_dot_sso - sun_mean_rate) / sun_mean_rate

    prograde_veto = False
    if check_prograde and band_tag == "436m" and abs(lat_deg) <= 50.5:
        ir_p = math.radians(51.6)
        lam_p0 = math.asin(float(np.clip(math.tan(lr_s) / math.tan(ir_p), -0.95, 0.95)))
        u0_p0 = math.atan2(math.cos(lr_s) * math.cos(ir_p) * math.sin(lam_p0) + math.sin(lr_s) * math.sin(ir_p), math.cos(lr_s) * math.cos(lam_p0))
        best_pro_rms = 1e18
        for br_p in (0, 1):
            rc_p = -lam_p0 if br_p == 0 else math.pi + lam_p0
            us_p = u0_p0 if br_p == 0 else math.pi - u0_p0

            def _pro_res(pp: np.ndarray) -> np.ndarray:
                fp_p = eci_rotating_doppler(t_r0, float(pp[1]), float(pp[0]), float(pp[2]), 0.0, fr_s, lat_deg, inc_deg=51.6)[0]
                df_p = fp_p - fa_s
                return df_p - np.mean(df_p)

            sol_p = solve_nls(_pro_res, np.array([rc_p, us_p, 420.0]), [rc_p - 0.55, -2.0 * np.pi, 370.0], [rc_p + 0.55, 2.0 * np.pi, 480.0], max_nfev=40)
            best_pro_rms = min(best_pro_rms, float(np.sqrt(np.mean(sol_p.fun ** 2))))
        if best_sso[0] > 1.05 * best_pro_rms:
            prograde_veto = True

    accepted = bool(best_sso[0] <= rms_cap and j2_res_err <= 0.20 and (not prograde_veto))
    return accepted, best_sso[0], best_sso[1], best_sso[2], best_sso[3]


def cmd_blind_coldstart(args: argparse.Namespace) -> None:
    """Almanac-free, geographic-data-free, zero-bit whole-Earth cold-start locator."""
    no_satellites = bool(getattr(args, "no_satellites", False))
    no_pilot = bool(getattr(args, "no_pilot", False))
    all_files = list(dict.fromkeys([args.survey_json, *args.passes]))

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
    for fp in all_files:
        iono_epochs.extend(_extract_iono_epochs_from_file(fp))
    iono_epochs.sort(key=lambda e: float(e.get("utc", 0.0)))

    lats = np.linspace(-80.0, 80.0, 641)
    lons = np.linspace(-180.0, 179.5, 720)
    f_ref = valid_passes[0][2] if valid_passes else 1_626_416_666.67

    # 1) Optional Almanac-free Multi-Plane Walker Constellation |latitude| + J3 hemisphere log-likelihood
    ll_lat_1d = np.zeros_like(lats)
    ll_j3_hemi = np.zeros_like(lats)
    leo_meta: dict = {"used_passes": 0, "clusters_used": 0, "crystal_free_drift_projected": bool(project_drift)}
    if len(valid_passes) >= 2:
        r_e_nom = MEAN_EARTH_R_KM * 1000.0
        t_best_arc, f_best_arc, fr_best = max(valid_passes, key=lambda x: float(x[0][-1] - x[0][0]))
        t_b0 = t_best_arc - t_best_arc[0]
        tb_mid = 0.5 * float(t_b0[-1])

        def _sph_seed(p: np.ndarray) -> np.ndarray:
            ro = r_e_nom + p[2] * 1000.0
            om = math.sqrt(GM_EARTH / (ro ** 3))
            dt = t_b0 - p[0]
            cpsi = math.cos(p[1]) * np.cos(om * dt)
            rho = np.sqrt(r_e_nom ** 2 + ro ** 2 - 2.0 * r_e_nom * ro * cpsi)
            rdot = (r_e_nom * ro * math.cos(p[1]) * om * np.sin(om * dt)) / rho
            ftx = fr_best + p[3] + (p[4] * (t_b0 - tb_mid) if project_drift else 0.0)
            return (ftx - ftx * (rdot / C_MPS)) - f_best_arc

        d_lim0 = 15.0 if project_drift else 0.01
        s_init = solve_nls(
            _sph_seed,
            np.array([tb_mid, 0.05, 800.0, float(np.median(f_best_arc) - fr_best), 0.0]),
            [-200.0, 0.0001, 400.0, -120000.0, -d_lim0],
            [350.0, 0.45, 1600.0, 120000.0, +d_lim0],
            soft_scale=35.0,
        )
        h_seed = float(np.clip(s_init.x[2], 450.0, 1450.0))
        a_seed = WGS84_A + h_seed * 1000.0
        n_bar_seed = math.sqrt(GM_EARTH / (a_seed ** 3))
        gam_seed = 0.5 * WGS84_J2 * ((WGS84_A / a_seed) ** 2)

        raw_clusters: list[list[tuple[np.ndarray, np.ndarray, float]]] = []
        for vp in valid_passes:
            if raw_clusters and float(vp[0][0] - raw_clusters[-1][0][0][0]) <= 4200.0:
                raw_clusters[-1].append(vp)
            else:
                raw_clusters.append([vp])

        # De-mix windows where ascending and descending planes overlap inside the same 70-min window
        def _single_pass_branch(vp: tuple[np.ndarray, np.ndarray, float]) -> tuple[int, float, float]:
            tk0 = vp[0] - vp[0][0]
            fk0, fr0 = vp[1], vp[2]
            lr_p, ir_p = math.radians(38.0), math.radians(86.0)
            lam_p = math.asin(math.tan(lr_p) / math.tan(ir_p))
            u_p = math.atan2(math.cos(lr_p) * math.cos(ir_p) * math.sin(lam_p) + math.sin(lr_p) * math.sin(ir_p), math.cos(lr_p) * math.cos(lam_p))
            rms_br = []
            for br_i in (0, 1):
                rc_p = -lam_p if br_i == 0 else math.pi + lam_p
                us_p = u_p if br_i == 0 else math.pi - u_p

                def _sp_res(x: np.ndarray) -> np.ndarray:
                    fp = eci_rotating_doppler(tk0, float(x[1]), float(x[0]), h_seed, 0.0, fr0, 38.0, inc_deg=86.0)[0]
                    return _project_pass_nuisance(tk0, fp - fk0, project_drift)

                sol_p = solve_nls(_sp_res, np.array([rc_p, us_p]), [rc_p - 0.65, -2.0 * np.pi], [rc_p + 0.65, 2.0 * np.pi], max_nfev=35)
                rms_br.append(float(np.sqrt(np.mean(sol_p.fun ** 2))))
            win_b = 0 if rms_br[0] <= rms_br[1] else 1
            return win_b, rms_br[win_b], rms_br[1 - win_b]

        coplanar_clusters: list[tuple[float, list[tuple[np.ndarray, np.ndarray, float]]]] = []
        for cl_p in raw_clusters:
            if len(cl_p) == 2:
                tc0 = float(cl_p[0][0][0])
                coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in cl_p]))
            elif len(cl_p) >= 3:
                tags = [_single_pass_branch(vp) for vp in cl_p]
                g0 = [vp for vp, tg in zip(cl_p, tags) if tg[0] == 0]
                g1 = [vp for vp, tg in zip(cl_p, tags) if tg[0] == 1]
                confident_split = all(tg[1] < 0.85 * tg[2] for tg in tags)
                if confident_split and len(g0) >= 2 and len(g1) >= 2:
                    for grp in (g0, g1):
                        tc0 = float(grp[0][0][0])
                        coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in grp]))
                elif confident_split and len(g0) >= 2 and len(g1) == 1:
                    tc0 = float(g0[0][0][0])
                    coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in g0]))
                elif confident_split and len(g1) >= 2 and len(g0) == 1:
                    tc0 = float(g1[0][0][0])
                    coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in g1]))
                else:
                    tc0 = float(cl_p[0][0][0])
                    coplanar_clusters.append((tc0, [(t - tc0, f, fr) for t, f, fr in cl_p]))
        coplanar_clusters.sort(key=lambda item: item[0])
        if not coplanar_clusters:
            t0 = float(valid_passes[0][0][0])
            coplanar_clusters = [(t0, [(t - t0, f, fr) for t, f, fr in valid_passes[:2]])]

        cf_per_cluster = [closed_form_coldstart_seed(cl_rp, h_seed, iono_epochs, project_drift=project_drift) for _, cl_rp in coplanar_clusters]
        if len(cf_per_cluster) == 1:
            cf_seed = cf_per_cluster[0]
        else:
            ws = np.array([1.0 / max(1e-4, float(c["chord_cap_consistency_err"]) + 0.005) for c in cf_per_cluster], dtype=np.float64)
            ws /= np.sum(ws)
            n_vals = [int(c["n_pearls"]) for c in cf_per_cluster]
            n_cons = max(set(n_vals), key=lambda nv: float(np.sum(ws[[i for i, v in enumerate(n_vals) if v == nv]])))
            cf_seed = {
                "h_km": round(float(np.sum(ws * np.array([c["h_km"] for c in cf_per_cluster]))), 1),
                "n_pearls": int(n_cons),
                "inc_deg": round(float(np.sum(ws * np.array([c["inc_deg"] for c in cf_per_cluster]))), 2),
                "abs_lat_deg": round(float(np.sum(ws * np.array([c["abs_lat_deg"] for c in cf_per_cluster]))), 2),
                "chord_cap_consistency_err": round(float(np.min([c["chord_cap_consistency_err"] for c in cf_per_cluster])), 5),
                "spherical_triangle_lons": cf_per_cluster[-1]["spherical_triangle_lons"],
            }

        inc_cf_clamped = float(np.clip(cf_seed["inc_deg"], 48.0, 112.0))
        inc_candidates = [inc_cf_clamped, 86.0] if abs(inc_cf_clamped - 86.0) > 14.0 else [inc_cf_clamped]

        def _cluster_du_list(cl_rp: list[tuple[np.ndarray, np.ndarray, float]], n_pearls: int, inc_r: float) -> list[float]:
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
                chunks.append(_project_pass_nuisance(tk, fp0 - fk, project_drift))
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
            best_ss, best_n, best_h, best_inc, best_br = 1e18, cf_seed["n_pearls"], h_seed, inc_seeds[0], 0
            best_raan, best_u0 = 0.0, 0.0
            for inc_init in inc_seeds:
                inc_r = math.radians(inc_init)
                t_inc = math.tan(inc_r)
                if abs(t_inc) > 0.1 and abs(math.tan(lr) / t_inc) > 1.02:
                    continue
                sin_lam0 = float(np.clip(math.tan(lr) / t_inc if abs(t_inc) > 0.1 else 0.0, -0.97, 0.97))
                lam0_asc = math.asin(sin_lam0)
                u0_asc = math.atan2(
                    math.cos(lr) * math.cos(inc_r) * math.sin(lam0_asc) + math.sin(lr) * math.sin(inc_r),
                    math.cos(lr) * math.cos(lam0_asc),
                )
                for br in branches:
                    if br == 0:
                        r_center, u_seed = -lam0_asc, u0_asc
                    else:
                        r_center, u_seed = math.pi + lam0_asc, math.pi - u0_asc
                    rs_seeds = [r_center - 0.05, r_center + 0.05] if two_seeds else [r_center + 0.03]
                    for n_pearls in pearl_list:
                        du_list = _cluster_du_list(cl_rp, n_pearls, inc_r)
                        for rs in rs_seeds:
                            sol = solve_nls(
                                lambda p: _varpro_cluster(p, cl_rp, lv, du_list),
                                np.array([h_seed, rs, u_seed, inc_init]),
                                [380.0, r_center - 0.75, -2.0 * np.pi, 42.0],
                                [1650.0, r_center + 0.75, 2.0 * np.pi, 125.0],
                                max_nfev=70,
                            )
                            ss = float(np.sum(sol.fun ** 2))
                            if ss < best_ss:
                                best_ss, best_n, best_h, best_inc, best_br = ss, n_pearls, float(sol.x[0]), float(sol.x[3]), br
                                best_raan, best_u0 = float(sol.x[1]), float(sol.x[2])
            return best_ss, best_n, best_h, best_inc, best_br, best_raan, best_u0

        coarse_lats = sorted({round(float(x), 1) for x in [*np.arange(2.0, 77.0, 6.0), max(2.0, min(76.0, cf_seed["abs_lat_deg"]))]})

        if len(coplanar_clusters) == 1:
            cl_rp0 = coplanar_clusters[0][1]
            coarse = [(lv, *_eval_single_cluster(cl_rp0, lv, [0, 1], [9, 10, 11, 12, 13, 14], inc_candidates, False)) for lv in coarse_lats]
            best_c = min(coarse, key=lambda x: x[1])
            pk_c, win_n, win_inc, win_br = best_c[0], best_c[2], float(np.clip(best_c[4], 45.0, 120.0)), best_c[5]
            near_pearls = sorted({max(8, win_n - 1), win_n, min(16, win_n + 1)})
            med = [(float(lv), *_eval_single_cluster(cl_rp0, float(lv), [win_br], near_pearls, [win_inc], True)) for lv in np.arange(max(1.0, pk_c - 6.0), min(80.0, pk_c + 6.5), 1.0)]
            pk_m = min(med, key=lambda x: x[1])[0]
            fine = [(float(lv), *_eval_single_cluster(cl_rp0, float(lv), [win_br], near_pearls, [win_inc], True)) for lv in np.arange(max(0.5, pk_m - 2.0), min(80.0, pk_m + 2.25), 0.5)]
            merged = sorted({round(r[0], 2): r for r in (coarse + med + fine)}.values(), key=lambda x: x[0])
            lat_p = np.array([r[0] for r in merged])
            ss_p = np.array([r[1] for r in merged])
            best_r = min(merged, key=lambda x: x[1])
            nt = sum(len(x[1]) for x in cl_rp0)
            dof = max(1, nt - (4 + len(cl_rp0)))
            ll_lat_1d = np.interp(np.abs(lats), lat_p, -0.5 * (ss_p - best_r[1]) / (best_r[1] / dof))
            leo_meta = {
                "used_passes": len(cl_rp0),
                "clusters_used": 1,
                "orbital_branch": "ascending" if win_br == 0 else "descending",
                "best_abs_lat_deg": round(best_r[0], 2),
                "fitted_n_pearls": int(best_r[2]),
                "fitted_h_km": round(best_r[3], 1),
                "fitted_inc_deg": round(best_r[4], 2),
                "rms_hz": round(math.sqrt(best_r[1] / nt), 2),
                "closed_form_seed": cf_seed,
            }
        else:
            # Multi-plane joint Walker constellation inversion across K >= 2 orbital planes
            per_cl_coarse = [
                [(lv, *_eval_single_cluster(cl_rp, lv, [0, 1], [9, 10, 11, 12, 13, 14], inc_candidates, False)) for lv in coarse_lats]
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

            # J3 pear-shaped Earth frozen-perigee (argp = +90 deg over North Pole) hemisphere symmetry breaking
            a_opt = WGS84_A + best_rj[3] * 1000.0
            e_j3_max = abs(WGS84_J3 / (2.0 * WGS84_J2)) * (WGS84_A / a_opt) * math.sin(math.radians(best_rj[4]))
            e_grid = [0.0, 0.00018, 0.00035, 0.00065, round(e_j3_max, 6)]
            inc_r_opt = math.radians(best_rj[4])
            du_opt_cl = [_cluster_du_list(cl_rp, int(best_rj[2]), inc_r_opt) for _, cl_rp in coplanar_clusters]
            hemi_chi2 = {}
            for h_sgn, sgn_v in [("N", +1.0), ("S", -1.0)]:
                lat_h = sgn_v * best_lat_cont
                lr_h = math.radians(lat_h)
                lam_h = math.asin(float(np.clip(math.tan(lr_h) / math.tan(inc_r_opt), -0.97, 0.97)))
                u0_h = math.atan2(
                    math.cos(lr_h) * math.cos(inc_r_opt) * math.sin(lam_h) + math.sin(lr_h) * math.sin(inc_r_opt),
                    math.cos(lr_h) * math.cos(lam_h),
                )
                best_e_chi = 1e18
                for ef_v in e_grid:
                    chi_e = 0.0
                    for c_i, (_, cl_rp) in enumerate(coplanar_clusters):
                        # Under equatorial reflection (+lat -> -lat), ascending (0) maps to descending (1)
                        br_eff = win_brs[c_i] if sgn_v > 0 else (1 - win_brs[c_i])
                        rc_h = -lam_h if br_eff == 0 else math.pi + lam_h
                        us_h = u0_h if br_eff == 0 else math.pi - u0_h
                        inv_s = 1.0 / math.sqrt(sig2_cl[c_i])

                        def _j3_cl(p2: np.ndarray) -> np.ndarray:
                            pts_h = []
                            for (tk, fk, fr_k), duk in zip(cl_rp, du_opt_cl[c_i]):
                                fp0 = eci_rotating_doppler(tk, float(p2[1]) + duk, float(p2[0]), best_rj[3], 0.0, fr_k, lat_h, 0.0, inc_deg=best_rj[4], ecc_frozen=ef_v)[0]
                                pts_h.append(_project_pass_nuisance(tk, fp0 - fk, project_drift) * inv_s)
                            return np.concatenate(pts_h)

                        s_h = solve_nls(_j3_cl, np.array([rc_h, us_h]), [rc_h - 0.6, -2.0 * np.pi], [rc_h + 0.6, 2.0 * np.pi], max_nfev=45)
                        chi_e += float(np.sum(s_h.fun ** 2))
                    if chi_e < best_e_chi:
                        best_e_chi = chi_e
                hemi_chi2[h_sgn] = best_e_chi
            j3_log_odds_n = float(np.clip(-0.5 * (hemi_chi2["N"] - hemi_chi2["S"]), -4.0, +4.0))
            ll_j3_hemi = np.where(lats >= 0.0, 0.5 * j3_log_odds_n, -0.5 * j3_log_odds_n)

            nt_all = sum(len(x[1]) for _, cl_rp in coplanar_clusters for x in cl_rp)
            n_opt = math.sqrt(GM_EARTH / (a_opt ** 3))
            gam_opt = 0.5 * WGS84_J2 * ((WGS84_A / a_opt) ** 2)
            raan_dot_opt = -3.0 * gam_opt * n_opt * math.cos(inc_r_opt)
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

    # 2) Continuous Multi-Band Log-Logistic Likelihood against the Integrated 24-Hour Spherical Chapman ODE
    def _active_hf_mean(ep: dict) -> float:
        vb = clean_monotone_hf_bands(ep)
        return float(np.mean([ex for _, ex in vb])) if vb else 0.0

    clusters: list[list[dict]] = []
    for ep in iono_epochs:
        if clusters and (float(ep.get("utc", 0.0)) - float(clusters[-1][0].get("utc", 0.0))) <= 5400.0:
            clusters[-1].append(ep)
        else:
            clusters.append([ep])

    last_slope: float | None = None
    if not clusters:
        clusters = [[{"utc": time.time(), "bands": []}]]

    cl_prepared = []
    for cl in clusters:
        cl_slope = None
        if len(cl) >= 2:
            dt_hr = (float(cl[-1]["utc"]) - float(cl[0]["utc"])) / 3600.0
            if dt_hr >= (5.0 / 60.0):
                b0 = dict(clean_monotone_hf_bands(cl[0]))
                b1 = dict(clean_monotone_hf_bands(cl[-1]))
                shared = sorted(set(b0.keys()) & set(b1.keys()))
                if shared:
                    cl_slope = float(np.mean([b1[f] - b0[f] for f in shared])) / dt_hr
                else:
                    cl_slope = (_active_hf_mean(cl[-1]) - _active_hf_mean(cl[0])) / dt_hr
                last_slope = cl_slope
        ep_items = []
        for ep in cl:
            ts = float(ep.get("utc", time.time()))
            vb = clean_monotone_hf_bands(ep)
            if vb:
                mg, dmg, jg = chapman_muf_grid(ts, lats, lons)
                ep_items.append((vb, mg, dmg, jg))
        cl_prepared.append((1.0 / len(cl), cl_slope, ep_items))

    span_iono_hr = (float(iono_epochs[-1].get("utc", 0.0)) - float(iono_epochs[0].get("utc", 0.0))) / 3600.0 if len(iono_epochs) >= 2 else 0.0
    all_ep_vbs = [vb for _, _, ep_items in cl_prepared for vb, _, _, _ in ep_items]
    n_open_eps = sum(1 for vb in all_ep_vbs if any(ex >= 2.2 for _, ex in vb))
    has_any_hf_open = (n_open_eps >= 2) and (n_open_eps >= 0.15 * max(1, len(all_ep_vbs)))
    if span_iono_hr >= 8.0 and not has_any_hf_open:
        s_cands = [0.58]
    elif span_iono_hr >= 6.0:
        s_cands = [0.85, 0.925, 1.0, 1.075, 1.15]
    else:
        s_cands = [1.0]
    best_s_score = -1e18
    ll_iono = np.zeros((len(lats), len(lons)), dtype=np.float64)
    best_s_muf = 1.0

    use_jac_prior = not (len(cl_prepared) >= 3 and span_iono_hr >= 4.0)
    for s_muf in s_cands:
        ll_cand = np.zeros((len(lats), len(lons)), dtype=np.float64)
        for w_cl, cl_slope, ep_items in cl_prepared:
            for vb, muf_raw, d_muf_dt_hr, jac_raw in ep_items:
                muf_grid = 9.5 + s_muf * (muf_raw - 9.5)
                jac_muf = s_muf * jac_raw
                opens = [fm for fm, ex in vb if ex >= 2.2]
                closeds = [fm for fm, ex in vb if ex < 2.2 and (not opens or fm > max(opens))]
                if opens and closeds:
                    f_lo, f_hi = max(opens), min(closeds)
                    mu_f = 0.5 * (f_lo + f_hi)
                    sig_f = max(1.0, 0.55 * (f_hi - f_lo))
                    ll_e = -0.5 * ((muf_grid - mu_f) / sig_f) ** 2
                    if use_jac_prior:
                        ll_e = ll_e + np.log(np.maximum(jac_muf, 0.06))
                    if cl_slope is not None:
                        if cl_slope < -0.08:
                            ll_e += np.where(d_muf_dt_hr < 0.0, 0.0, -6.0)
                        elif cl_slope > +0.12:
                            ll_e += np.where(d_muf_dt_hr > 0.0, 0.0, -6.0)
                elif opens:
                    f_top = max(opens)
                    ll_e = np.where(muf_grid < f_top, -0.5 * ((muf_grid - f_top) / 1.5) ** 2, 0.0)
                else:
                    f_bot = min(fm for fm, _ in vb)
                    ll_e = np.where(muf_grid > f_bot, -0.5 * ((muf_grid - f_bot) / 1.5) ** 2, 0.0)
                ll_cand += w_cl * ll_e
        prior_sig = 0.15 if has_any_hf_open else 0.45
        sc_tot = float(np.max(ll_lat_1d[:, None] + ll_cand)) - 0.5 * ((s_muf - 1.0) / prior_sig) ** 2
        if sc_tot > best_s_score:
            best_s_score = sc_tot
            ll_iono = ll_cand
            best_s_muf = s_muf
    muf_slope_db_hr = last_slope

    # 3) Multi-Band Orbital & Circular Voronoi Diurnal/Sidereal Fusion (50.3 MHz, 137.5/436.75 MHz SSO, 1,090 MHz, 49/446.5 MHz Galactic)
    natural_only = bool(getattr(args, "natural_only", False))
    ll_diurnal_lon = np.zeros_like(lons)
    ll_sso_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)

    def _solar_tau_matrix(ts_arr: np.ndarray) -> np.ndarray:
        return local_solar_hour_angle(ts_arr[:, None], lons[None, :])

    # 3a) 50.3 MHz 2D astronomical Earth-apex horizon-occultation & sporadic-E vector geometry via 2h circular Voronoi slots
    ll_met_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    met_eps = [(float(e["utc"]), float(e["vhf_meteor_50m"]["ping_frames_6db"]), 1.0) for e in iono_epochs if isinstance(e.get("vhf_meteor_50m"), dict)]
    if len(met_eps) >= 6 and (met_eps[-1][0] - met_eps[0][0]) >= 18000.0:
        p_raw = [v for _, v, _ in met_eps]
        if (max(p_raw) - min(p_raw)) >= 3.0:
            ts_m, v_m = circular_utc_voronoi_slots(met_eps, slot_hours=2.0)
            if len(ts_m) >= 4 and float(np.max(v_m) - np.min(v_m)) >= 0.8:
                tau_m = _solar_tau_matrix(ts_m)  # (M, 720)
                _, _, s_dec_sun, s_dec_apx, *_ = j2000_solar_gmst(ts_m)
                c_dec_sun = np.sqrt(np.maximum(0.0, 1.0 - s_dec_sun * s_dec_sun))
                c_dec_apx = np.sqrt(np.maximum(0.0, 1.0 - s_dec_apx * s_dec_apx))
                ym_log = np.log1p(v_m)
                ym_c = ym_log - float(np.mean(ym_log))
                slat_v = np.sin(np.radians(lats))
                clat_v = np.cos(np.radians(lats))
                cos_apx_h = np.cos(tau_m - 0.5 * math.pi)
                cos_sun_h = np.cos(tau_m - math.pi)
                ss_met_2d = np.empty((len(lats), len(lons)), dtype=np.float64)
                for r0 in range(0, len(lats), 64):
                    sl_b = slat_v[r0 : r0 + 64, None, None]
                    cl_b = clat_v[r0 : r0 + 64, None, None]
                    sh_apx = sl_b * s_dec_apx[None, :, None] + cl_b * (c_dec_apx[:, None] * cos_apx_h)[None, :, :]
                    sh_sun = sl_b * s_dec_sun[None, :, None] + cl_b * (c_dec_sun[:, None] * cos_sun_h)[None, :, :]
                    g_mb = 0.72 * np.maximum(0.0, sh_apx) + 0.28 * np.maximum(0.0, sh_sun)
                    gc_mb = g_mb - np.mean(g_mb, axis=1, keepdims=True)
                    vg_mb = np.sum(gc_mb * gc_mb, axis=1) + 1e-9
                    bh_mb = np.maximum(0.0, np.sum(ym_c[None, :, None] * gc_mb, axis=1) / vg_mb)
                    res_mb = ym_c[None, :, None] - bh_mb[:, None, :] * gc_mb
                    ss_met_2d[r0 : r0 + 64] = np.sum(res_mb * res_mb, axis=1)
                sm_min = float(np.min(ss_met_2d))
                sig2_m = max(0.06, sm_min / max(1.0, float(len(ym_log) - 2)))
                ll_met_2d = -0.5 * (ss_met_2d - sm_min) / sig2_m

    # 3b) Optional 137.5 MHz & 436.75 MHz sun-synchronous J2-resonance S-curve node inversions + 12h crossing harmonics
    sso_arcs: list[tuple[str, dict]] = []
    sso_rows_137: list[tuple[float, float]] = []
    sso_rows_436: list[tuple[float, float]] = []
    if not no_satellites:
        for e in iono_epochs:
            tu_e = float(e.get("utc", 0.0))
            b137 = e.get("vhf_sso_137m")
            if isinstance(b137, dict):
                if isinstance(b137.get("sso_arc"), dict):
                    sso_arcs.append(("137m", b137["sso_arc"]))
                elif int(b137.get("moving_tracks", 0)) >= 1:
                    sso_rows_137.append((tu_e, float(b137["moving_tracks"])))
            b436 = e.get("uhf_sso_436m")
            if isinstance(b436, dict):
                if isinstance(b436.get("sso_arc"), dict):
                    sso_arcs.append(("436m", b436["sso_arc"]))
                elif int(b436.get("moving_tracks", 0)) >= 1:
                    sso_rows_436.append((tu_e, float(b436["moving_tracks"])))

    abs_lat_sso = float(leo_meta.get("best_abs_lat_deg", 40.0))
    sso_137_inv = 0
    sso_all_inv = 0
    for band_tag, arc_d in sso_arcs:
        ta_s = np.array(arc_d["t_utc"], dtype=np.float64)
        fa_s = np.array(arc_d["f_hz"], dtype=np.float64)
        if len(ta_s) < 12:
            continue
        tau_arc = _solar_tau_matrix(np.array([float(ta_s[0])], dtype=np.float64))[0]
        hemi_fits: list[tuple[np.ndarray, float]] = []
        arc_accepted = False
        for sgn_h, h_rows in [(+1.0, lats >= 0.0), (-1.0, lats < 0.0)]:
            ok_arc, _, raan_arc, _, _ = invert_sso_scurve_arc(ta_s, fa_s, sgn_h * abs_lat_sso, band_tag, check_prograde=True)
            if ok_arc:
                arc_accepted = True
                ltan_rad = tau_arc + raan_arc
                if band_tag == "137m":
                    ll_row_s = np.log(0.75 * np.exp(5.0 * np.cos(ltan_rad - (20.75 / 12.0) * math.pi)) + 0.25 * np.exp(3.5 * np.cos(ltan_rad - (15.5 / 12.0) * math.pi)))
                else:
                    ll_row_s = np.log(0.55 * np.exp(4.5 * np.cos(ltan_rad - (22.0 / 12.0) * math.pi)) + 0.45 * np.exp(4.5 * np.cos(ltan_rad - (10.5 / 12.0) * math.pi)))
                hemi_fits.append((h_rows, ll_row_s - float(np.max(ll_row_s))))
        if arc_accepted:
            sso_all_inv += 1
            if band_tag == "137m":
                sso_137_inv += 1
            for h_rows, ll_row_s in hemi_fits:
                ll_sso_2d[h_rows, :] += ll_row_s[None, :]

    # Unbranched moving-Doppler detections sample the exact 12-hour (2*tau) sun-synchronous orbital-plane crossing harmonic
    if sso_rows_137:
        tau_s137 = _solar_tau_matrix(np.array([r[0] for r in sso_rows_137], dtype=np.float64))
        w_s137 = np.array([r[1] for r in sso_rows_137], dtype=np.float64)[:, None]
        ll_s137 = np.sum(w_s137 * np.cos(2.0 * (tau_s137 - (8.75 / 12.0) * math.pi)), axis=0)
        ll_diurnal_lon += (ll_s137 - float(np.max(ll_s137))) * (2.5 / math.sqrt(float(np.sum(w_s137))))
    if sso_rows_436:
        tau_s436 = _solar_tau_matrix(np.array([r[0] for r in sso_rows_436], dtype=np.float64))
        w_s436 = np.array([r[1] for r in sso_rows_436], dtype=np.float64)[:, None]
        ll_s436 = np.sum(w_s436 * np.cos(2.0 * (tau_s436 - (10.25 / 12.0) * math.pi)), axis=0)
        ll_diurnal_lon += (ll_s436 - float(np.max(ll_s436))) * (2.2 / math.sqrt(float(np.sum(w_s436))))

    # 3c) 1,090.0 MHz 2-hour circular Voronoi solar-phase quadrature + Anscombe rate + Wick k4 cumulant (disabled under --natural-only)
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
    if (not natural_only) and len(p1090_raw) >= 6 and (p1090_raw[-1][0] - p1090_raw[0][0]) >= 18000.0:
        ts_a, rate_a = circular_utc_voronoi_slots(p1090_raw, slot_hours=2.0)
        if len(ts_a) >= 4 and float(np.max(rate_a) - np.min(rate_a)) >= 0.40:
            tau_a = _solar_tau_matrix(ts_a)
            g_1090 = 0.80 * np.cos(tau_a - (14.0 / 12.0) * math.pi) - 0.20 * np.cos(2.0 * (tau_a - (3.25 / 12.0) * math.pi))
            ll_diurnal_lon += varpro_template_ll(np.sqrt(rate_a + 0.05), g_1090)
    if (not natural_only) and len(k4_raw) >= 8 and (k4_raw[-1][0] - k4_raw[0][0]) >= 21600.0:
        ts_k, k4_v = circular_utc_voronoi_slots(k4_raw, slot_hours=2.0)
        if len(ts_k) >= 5 and float(np.max(k4_v) - np.min(k4_v)) >= 0.04:
            tau_k = _solar_tau_matrix(ts_k)
            g_k = 0.80 * np.cos(tau_k - (14.0 / 12.0) * math.pi) - 0.20 * np.cos(2.0 * (tau_k - (3.25 / 12.0) * math.pi))
            ll_diurnal_lon += 0.5 * varpro_template_ll(np.log1p(np.maximum(0.0, k4_v)), g_k)

    # 3d) 2D All-Sky Fibonacci-Sphere Galactic Synchrotron Tomography (solves lat, N/S hemisphere, and sidereal lon without satellites)
    gal_eps = [(float(e["utc"]), float(e["galactic_dicke"]["diff_db"])) for e in iono_epochs if isinstance(e.get("galactic_dicke"), dict)]
    ll_gal_2d = np.zeros((len(lats), len(lons)), dtype=np.float64)
    if len(gal_eps) >= 8 and (gal_eps[-1][0] - gal_eps[0][0]) >= 25200.0:
        sid_buckets: dict[int, list[tuple[float, float]]] = {}
        for tu_g, df_g in gal_eps:
            gmst_r_g = float(j2000_solar_gmst(tu_g)[0])
            gmst_deg = math.degrees(gmst_r_g) % 360.0
            sid_buckets.setdefault(int(gmst_deg // 15.0), []).append((gmst_r_g, df_g))
        if len(sid_buckets) >= 6:
            gmst_sl = np.array(
                [math.atan2(np.mean([math.sin(x[0]) for x in sid_buckets[k]]), np.mean([math.cos(x[0]) for x in sid_buckets[k]])) % (2.0 * math.pi) for k in sorted(sid_buckets)],
                dtype=np.float64,
            )
            y_gal = np.array([np.mean([x[1] for x in sid_buckets[k]]) for k in sorted(sid_buckets)], dtype=np.float64)
            if float(np.max(y_gal) - np.min(y_gal)) >= 0.22:
                _, t_ant_map = _galactic_synchrotron_sky_map(lats)  # (641, 72)
                ra_z = (gmst_sl[:, None] + np.radians(lons)[None, :]) % (2.0 * math.pi)
                f_idx = ra_z * (72.0 / (2.0 * math.pi))
                i0_g = np.floor(f_idx).astype(np.int32) % 72
                i1_g = (i0_g + 1) % 72
                fr_g = f_idx - np.floor(f_idx)
                yg_c = y_gal - float(np.mean(y_gal))
                ss_gal_2d = np.empty((len(lats), len(lons)), dtype=np.float64)
                for r0 in range(0, len(lats), 64):
                    tm_b = t_ant_map[r0 : r0 + 64]
                    g_gb = np.log1p(0.85 * ((1.0 - fr_g)[None, :, :] * tm_b[:, i0_g] + fr_g[None, :, :] * tm_b[:, i1_g]))
                    gc_gb = g_gb - np.mean(g_gb, axis=1, keepdims=True)
                    vg_gb = np.sum(gc_gb * gc_gb, axis=1) + 1e-9
                    bh_gb = np.maximum(0.0, np.sum(yg_c[None, :, None] * gc_gb, axis=1) / vg_gb)
                    res_gb = yg_c[None, :, None] - bh_gb[:, None, :] * gc_gb
                    ss_gal_2d[r0 : r0 + 64] = np.sum(res_gb * res_gb, axis=1)
                sg_min = float(np.min(ss_gal_2d))
                sig2_g = max(0.015, sg_min / max(1.0, float(len(y_gal) - 2)))
                w_gal = 1.0 if len(valid_passes) < 2 else 0.5
                ll_gal_2d = -0.5 * w_gal * (ss_gal_2d - sg_min) / sig2_g

    lat2, lon2 = lats[:, None], lons[None, :]
    ll_tot = ll_lat_1d[:, None] + ll_j3_hemi[:, None] + ll_iono + ll_met_2d + ll_diurnal_lon[None, :] + ll_sso_2d + ll_gal_2d
    post_global = np.exp(ll_tot - np.max(ll_tot))
    # Weight by spherical surface area element cos(lat) so polar grid cells are not over-weighted
    post_global *= np.maximum(np.cos(np.radians(lat2)), 1e-4)
    post_global /= np.sum(post_global)

    conjugates = []
    for h_label, h_mask in [("N", lat2 >= 0.0), ("S", lat2 < 0.0)]:
        p_h = np.where(h_mask, post_global, 0.0)
        prob_h = float(np.sum(p_h))
        if prob_h >= 0.01:
            ll_h = np.where(h_mask, ll_tot, -1e18)
            ih, jh = np.unravel_index(int(np.argmax(ll_h)), ll_h.shape)
            la_h, lo_h = float(lats[ih]), float(lons[jh])
            dlon_h = ((lon2 - lo_h + 180.0) % 360.0) - 180.0
            b_mask = h_mask & (np.abs(lat2 - la_h) <= 25.0) & (np.abs(dlon_h) <= 45.0)
            p_b = np.where(b_mask, post_global, 0.0)
            m_b = float(np.sum(p_b))
            p_norm = p_b / max(m_b, 1e-18)
            la_m = float(np.sum(p_norm * lat2))
            lo_m = ((lo_h + float(np.sum(p_norm * dlon_h)) + 180.0) % 360.0) - 180.0
            la_s = float(np.sqrt(np.sum(p_norm * ((lat2 - la_m) ** 2))))
            lo_s = float(np.sqrt(np.sum(p_norm * (dlon_h ** 2))))
            conjugates.append({
                "hemisphere": h_label,
                "probability": round(prob_h, 4),
                "map_lat_deg": round(la_h, 2),
                "map_lon_deg": round(lo_h, 2),
                "mean_lat_deg": round(la_m, 2),
                "mean_lon_deg": round(lo_m, 2),
                "uncertainty_1sigma_deg": [round(la_s, 2), round(lo_s, 2)],
            })
    conjugates.sort(key=lambda m: m["probability"], reverse=True)
    top = conjugates[0]

    print(json.dumps({
        "no_satellites": no_satellites,
        "no_pilot": no_pilot,
        "leo_coplanar": leo_meta,
        "iono_epochs_used": len(iono_epochs),
        "meteor_50m_epochs": len(met_eps),
        "sso_137m_detections": len(sso_rows_137) + sum(1 for b, _ in sso_arcs if b == "137m"),
        "sso_436m_detections": len(sso_rows_436) + sum(1 for b, _ in sso_arcs if b == "436m"),
        "sso_137m_arcs_inverted": sso_137_inv,
        "sso_arcs_inverted": sso_all_inv,
        "galactic_dicke_epochs": len(gal_eps),
        "diurnal_1090m_epochs": (0 if natural_only else len(p1090_raw)),
        "solar_muf_scale": round(best_s_muf, 3),
        "muf_slope_db_per_hr": (round(muf_slope_db_hr, 3) if muf_slope_db_hr is not None else None),
        "map_lat_deg": top["map_lat_deg"],
        "map_lon_deg": top["map_lon_deg"],
        "posterior_mean_lat_deg": top["mean_lat_deg"],
        "posterior_mean_lon_deg": top["mean_lon_deg"],
        "uncertainty_1sigma_deg": top["uncertainty_1sigma_deg"],
        "hemisphere_probability": top["probability"],
        "conjugate_solutions": conjugates,
    }, indent=2))


def cmd_blind_clock(args: argparse.Namespace) -> None:
    """Recover absolute UTC clock offset at a known station (--lat, --lon) during a GPS/NTP blackout."""
    lat0 = float(args.lat)
    lon0 = float(args.lon)
    no_satellites = bool(getattr(args, "no_satellites", False))
    natural_only = bool(getattr(args, "natural_only", False))
    all_files = list(dict.fromkeys([args.survey_json, *(getattr(args, "passes", None) or [])]))

    iono_epochs: list[dict] = []
    for fp in all_files:
        iono_epochs.extend(_extract_iono_epochs_from_file(fp))
    iono_epochs.sort(key=lambda e: float(e.get("utc", 0.0)))
    if not iono_epochs:
        raise SystemExit("blind-clock requires at least one epoch in --survey-json")

    raw_last_utc = float(iono_epochs[-1]["utc"])
    base_shift = 0.0
    ref_date_str = (getattr(args, "reference_date", None) or "").strip()
    if ref_date_str:
        dt_ref = datetime.datetime.strptime(ref_date_str, "%Y-%m-%d").replace(hour=12, tzinfo=datetime.timezone.utc)
        med_raw = float(np.median([float(e["utc"]) for e in iono_epochs]))
        base_shift = round((dt_ref.timestamp() - med_raw) / 86400.0) * 86400.0

    eps_shifted = []
    for e in iono_epochs:
        ec = dict(e)
        ec["utc"] = float(e["utc"]) + base_shift
        eps_shifted.append(ec)

    # 720-point clock offset grid spanning [-43200, +43080] seconds (120s = 0.5 deg Earth rotation steps)
    dt_grid = np.linspace(-43200.0, 43080.0, 720)
    lon_virt = ((lon0 + 360.0 * (dt_grid / 86400.0) + 180.0) % 360.0) - 180.0
    lat_arr = np.array([lat0], dtype=np.float64)
    ll_clk = np.zeros_like(dt_grid)

    def _solar_tau_clk(ts_arr: np.ndarray, dt_vec: np.ndarray) -> np.ndarray:
        return local_solar_hour_angle(ts_arr[:, None] + dt_vec[None, :], lon0)

    # 1) 24-hour spherical Chapman ionospheric MUF cutoff clock constraint
    cl_c: list[list[dict]] = []
    for ep in eps_shifted:
        if cl_c and (float(ep["utc"]) - float(cl_c[-1][0]["utc"])) <= 5400.0:
            cl_c[-1].append(ep)
        else:
            cl_c.append([ep])
    span_clk_hr = (float(eps_shifted[-1]["utc"]) - float(eps_shifted[0]["utc"])) / 3600.0 if len(eps_shifted) >= 2 else 0.0
    all_vbs_c = [clean_monotone_hf_bands(ep) for ep in eps_shifted]
    n_open_c = sum(1 for vb in all_vbs_c if any(ex >= 2.2 for _, ex in vb))
    hf_open_c = (n_open_c >= 2) and (n_open_c >= 0.15 * max(1, len(all_vbs_c)))
    s_muf_c = 0.58 if (span_clk_hr >= 8.0 and not hf_open_c) else 1.0
    for cl in cl_c:
        w_cl = 1.0 / len(cl)
        cl_slope = None
        if len(cl) >= 2 and (float(cl[-1]["utc"]) - float(cl[0]["utc"])) >= 300.0:
            b0, b1 = dict(clean_monotone_hf_bands(cl[0])), dict(clean_monotone_hf_bands(cl[-1]))
            sh = sorted(set(b0) & set(b1))
            if sh:
                cl_slope = float(np.mean([b1[f] - b0[f] for f in sh])) / ((float(cl[-1]["utc"]) - float(cl[0]["utc"])) / 3600.0)
        for ep in cl:
            vb = clean_monotone_hf_bands(ep)
            if not vb:
                continue
            mg, dmg, _ = chapman_muf_grid(float(ep["utc"]), lat_arr, lon_virt)
            m_row = 9.5 + s_muf_c * (mg[0] - 9.5)
            dm_row = s_muf_c * dmg[0]
            opens = [fm for fm, ex in vb if ex >= 2.2]
            closeds = [fm for fm, ex in vb if ex < 2.2 and (not opens or fm > max(opens))]
            if opens and closeds:
                mu_f = 0.5 * (max(opens) + min(closeds))
                sig_f = max(1.0, 0.55 * (min(closeds) - max(opens)))
                ll_e = -0.5 * ((m_row - mu_f) / sig_f) ** 2
                if cl_slope is not None and cl_slope < -0.08:
                    ll_e += np.where(dm_row < 0.0, 0.0, -6.0)
                elif cl_slope is not None and cl_slope > +0.12:
                    ll_e += np.where(dm_row > 0.0, 0.0, -6.0)
                ll_clk += w_cl * ll_e
            elif opens:
                f_top = max(opens)
                ll_clk += w_cl * np.where(m_row < f_top, -0.5 * ((m_row - f_top) / 1.5) ** 2, 0.0)
            else:
                f_bot = min(fm for fm, _ in vb)
                ll_clk += w_cl * np.where(m_row > f_bot, -0.5 * ((m_row - f_bot) / 1.5) ** 2, 0.0)

    # 2) Meteor-scatter Earth-apex + sporadic-E clock constraint via 2h circular Voronoi slots
    met_raw_c = [(float(e["utc"]), float(e["vhf_meteor_50m"]["ping_frames_6db"]), 1.0) for e in eps_shifted if isinstance(e.get("vhf_meteor_50m"), dict)]
    if len(met_raw_c) >= 6 and (max(v for _, v, _ in met_raw_c) - min(v for _, v, _ in met_raw_c)) >= 3.0:
        ts_m, vm_sl = circular_utc_voronoi_slots(met_raw_c, 2.0)
        if len(ts_m) >= 4 and float(np.max(vm_sl) - np.min(vm_sl)) >= 0.8:
            ym = np.log1p(vm_sl)
            tau_m = _solar_tau_clk(ts_m, dt_grid)
            _, _, s_ds, s_da, *_ = j2000_solar_gmst(ts_m[:, None] + dt_grid[None, :])
            c_ds = np.sqrt(np.maximum(0.0, 1.0 - s_ds * s_ds))
            c_da = np.sqrt(np.maximum(0.0, 1.0 - s_da * s_da))
            sl0, cl0 = math.sin(math.radians(lat0)), math.cos(math.radians(lat0))
            g_m = 0.72 * np.maximum(0.0, sl0 * s_da + cl0 * c_da * np.cos(tau_m - 0.5 * math.pi)) + 0.28 * np.maximum(0.0, sl0 * s_ds + cl0 * c_ds * np.cos(tau_m - math.pi))
            ll_clk += varpro_template_ll(ym, g_m, min_sig2=0.04)

    # 3) Galactic synchrotron sidereal clock constraint via circular 15-deg GMST slots
    gal_c = [(float(e["utc"]), float(e["galactic_dicke"]["diff_db"])) for e in eps_shifted if isinstance(e.get("galactic_dicke"), dict)]
    if len(gal_c) >= 6 and (max(v for _, v in gal_c) - min(v for _, v in gal_c)) >= 0.22:
        _, t_map_c = _galactic_synchrotron_sky_map(lat_arr)
        ts_g, yg = circular_utc_voronoi_slots([(t, v, 1.0) for t, v in gal_c], 1.0)
        if len(ts_g) >= 5:
            gmst_g = j2000_solar_gmst(ts_g[:, None] + dt_grid[None, :])[0]
            lst_m = (gmst_g + math.radians(lon0)) % (2.0 * math.pi)
            f_idx = lst_m * (72.0 / (2.0 * math.pi))
            i0_c = np.floor(f_idx).astype(np.int32) % 72
            i1_c = (i0_c + 1) % 72
            fr_c = f_idx - np.floor(f_idx)
            g_gal = np.log1p(0.85 * ((1.0 - fr_c) * t_map_c[0, i0_c] + fr_c * t_map_c[0, i1_c]))
            ll_clk += varpro_template_ll(yg, g_gal, min_sig2=0.04)

    # 4) Optional 1,090 MHz 2-hour circular Voronoi diurnal rate constraint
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
                tau_a = _solar_tau_clk(ts_a, dt_grid)
                g_a = 0.80 * np.cos(tau_a - (14.0 / 12.0) * math.pi) - 0.20 * np.cos(2.0 * (tau_a - (3.25 / 12.0) * math.pi))
                ll_clk += varpro_template_ll(np.sqrt(rate_a + 0.05), g_a, min_sig2=0.04)

    # 5) Optional 137.5 / 436.75 MHz sun-synchronous 12h harmonics + S-curve node clock lock
    fitted_sso_nodes: list[tuple[str, float, float]] = []
    if not no_satellites:
        s137_c = [(float(e["utc"]), float(e["vhf_sso_137m"]["moving_tracks"])) for e in eps_shifted if isinstance(e.get("vhf_sso_137m"), dict) and int(e["vhf_sso_137m"].get("moving_tracks", 0)) >= 1 and "sso_arc" not in e["vhf_sso_137m"]]
        if s137_c:
            tau_s = _solar_tau_clk(np.array([r[0] for r in s137_c]), dt_grid)
            ws = np.array([r[1] for r in s137_c])[:, None]
            ll_s = np.sum(ws * np.cos(2.0 * (tau_s - (8.75 / 12.0) * math.pi)), axis=0)
            ll_clk += (ll_s - float(np.max(ll_s))) * (2.5 / math.sqrt(float(np.sum(ws))))
        for e in eps_shifted:
            for b_key, b_tag in [("vhf_sso_137m", "137m"), ("uhf_sso_436m", "436m")]:
                bd = e.get(b_key)
                if isinstance(bd, dict) and isinstance(bd.get("sso_arc"), dict):
                    ta_s = np.array(bd["sso_arc"]["t_utc"], dtype=np.float64) + base_shift
                    fa_s = np.array(bd["sso_arc"]["f_hz"], dtype=np.float64)
                    if len(ta_s) < 12:
                        continue
                    ok_a, _, raan_a, _, _ = invert_sso_scurve_arc(ta_s, fa_s, lat0, b_tag, check_prograde=False)
                    if ok_a:
                        fitted_sso_nodes.append((b_tag, float(ta_s[0]), raan_a))
                        tau_arc = _solar_tau_clk(np.array([float(ta_s[0])]), dt_grid)[0]
                        ltan_r = tau_arc + raan_a
                        if b_tag == "137m":
                            ll_n = np.log(0.80 * np.exp(8.0 * np.cos(ltan_r - (20.75 / 12.0) * math.pi)) + 0.20 * np.exp(5.0 * np.cos(ltan_r - (15.5 / 12.0) * math.pi)))
                        else:
                            ll_n = np.log(0.55 * np.exp(8.0 * np.cos(ltan_r - (22.0 / 12.0) * math.pi)) + 0.45 * np.exp(8.0 * np.cos(ltan_r - (10.5 / 12.0) * math.pi)))
                        ll_clk += ll_n - float(np.max(ll_n))

    j_best = int(np.argmax(ll_clk))
    dt_map = float(dt_grid[j_best])
    if 0 < j_best < len(dt_grid) - 1 and (ll_clk[j_best - 1] - 2.0 * ll_clk[j_best] + ll_clk[j_best + 1]) < -1e-9:
        dt_map += 120.0 * parabolic_peak_offset(ll_clk[j_best - 1], ll_clk[j_best], ll_clk[j_best + 1])

    p_clk = np.exp(ll_clk - np.max(ll_clk))
    p_clk /= np.sum(p_clk)
    ddt = ((dt_grid - dt_map + 43200.0) % 86400.0) - 43200.0
    win_m = np.abs(ddt) <= 10800.0
    p_w = np.where(win_m, p_clk, 0.0)
    p_w /= max(1e-18, float(np.sum(p_w)))
    dt_mean = base_shift + dt_map + float(np.sum(p_w * ddt))
    dt_sig = float(np.sqrt(np.sum(p_w * (ddt ** 2))))
    dt_map_tot = base_shift + dt_map
    rec_utc = raw_last_utc + dt_map_tot
    rec_iso = datetime.datetime.fromtimestamp(rec_utc, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(json.dumps({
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
    }, indent=2))


def cmd_blind_origin(args: argparse.Namespace) -> None:
    """Classify and geolocate an unknown signal's physical origin from a single receiver at (--lat, --lon)."""
    lat0 = float(args.lat)
    lon0 = float(args.lon)
    no_pilot = bool(getattr(args, "no_pilot", False))
    in_path = pathlib.Path(args.input_file)

    skywave_blk: dict | None = None
    ts_tr = np.zeros(0, dtype=np.float64)
    fs_tr = np.zeros(0, dtype=np.float64)
    f_nom = float(args.freq_mhz) * 1e6 if getattr(args, "freq_mhz", None) else 0.0
    multipath_delay_ms: float | None = None

    if in_path.suffix.lower() in (".iq", ".wav", ".cf32", ".fc32", ".cfile", ".cs16", ".sc16", ".s16", ".cs8", ".sc8", ".s8"):
        rate_hz = int(args.rate_hz)
        if in_path.suffix.lower() == ".wav":
            with wave.open(str(in_path), "rb") as wf_hdr:
                rate_hz = int(wf_hdr.getframerate())
        iq = load_iq_samples(in_path)
        iq = iq - np.mean(iq)
        t0_iq = in_path.stat().st_mtime - len(iq) / float(rate_hz)
        # Envelope power autocorrelation for 1-hop vs 2-hop HF skywave multipath echo [0.65 ms .. 4.5 ms]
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
        # Extract dominant narrowband carrier trajectory in 0.5s slices
        nfft_o = 32768
        step_s = 0.5
        ch_o = max(nfft_o, int(round(step_s * rate_hz)))
        n_sl = len(iq) // ch_o
        win_o = np.hanning(nfft_o).astype(np.float32)
        f_bb = np.fft.fftshift(np.fft.fftfreq(nfft_o, 1.0 / rate_hz))
        t_list, f_list = [], []
        for si in range(n_sl):
            sl = iq[si * ch_o : (si + 1) * ch_o]
            ns_o = len(sl) // nfft_o
            po = (np.abs(np.fft.fftshift(np.fft.fft(sl[: ns_o * nfft_o].reshape(ns_o, nfft_o) * win_o, axis=1), axes=1)) ** 2).mean(axis=0)
            po[nfft_o // 2 - 3 : nfft_o // 2 + 4] = np.median(po)
            pk_i = int(np.argmax(po))
            med_o = float(np.median(po)) + 1e-18
            if 10.0 * math.log10(float(po[pk_i]) / med_o + 1e-18) >= 8.0 and 1 <= pk_i < nfft_o - 1:
                dlt = parabolic_peak_offset(
                    math.log(float(po[pk_i - 1]) + 1e-18),
                    math.log(float(po[pk_i]) + 1e-18),
                    math.log(float(po[pk_i + 1]) + 1e-18),
                )
                t_list.append(t0_iq + (si + 0.5) * (ch_o / float(rate_hz)))
                f_list.append((f_nom if f_nom > 0 else 100e6) + float(f_bb[pk_i]) + dlt * (rate_hz / float(nfft_o)))
        ts_tr = np.array(t_list, dtype=np.float64)
        fs_tr = np.array(f_list, dtype=np.float64)
        if f_nom <= 0.0 and len(fs_tr):
            f_nom = round(float(np.median(fs_tr)), -3)
    else:
        data = json.loads(in_path.read_text(encoding="utf-8"))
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
            if len(ts_tr) < 6:
                arc = data.get("leo_arc") or data.get("iridium_arc") or data
                bursts = arc.get("bursts") or []
                pilots = None if no_pilot else arc.get("pilots")
                if no_pilot:
                    bursts = [{k: v for k, v in b.items() if k != "f_corr_hz"} for b in bursts]
                if bursts:
                    pts, f_ref_b = _normalize_burst_channels(bursts, pilots)
                    t0_b = float(bursts[0]["t"])
                    ts_tr = np.array([t0_b + p[1] for p in pts], dtype=np.float64)
                    fs_tr = np.array([p[2] for p in pts], dtype=np.float64)
                    f_nom = f_ref_b

    # Regime A: Over-the-horizon shortwave skywave emitter (f <= 36 MHz with skywave epochs or 1-to-2 hop echo delay)
    if (f_nom > 0.0 and f_nom <= 36.5e6) and (skywave_blk is not None or multipath_delay_ms is not None):
        f_mhz_sw = f_nom / 1e6
        r_e = MEAN_EARTH_R_KM
        r_ion = MEAN_EARTH_R_KM + F2_PEAK_KM
        d_grid = np.linspace(250.0, 3800.0, 711)
        th_g = d_grid / r_e
        s1_g = np.sqrt(r_e * r_e + r_ion * r_ion - 2.0 * r_e * r_ion * np.cos(0.5 * th_g))
        s2_g = np.sqrt(r_e * r_e + r_ion * r_ion - 2.0 * r_e * r_ion * np.cos(0.25 * th_g))
        dtau_ms_g = ((4.0 * s2_g - 2.0 * s1_g) / C_KMS) * 1000.0

        if multipath_delay_ms is not None:
            d_est_km = float(d_grid[int(np.argmin(np.abs(dtau_ms_g - multipath_delay_ms)))])
            d_cands = np.linspace(max(250.0, d_est_km - 220.0), min(3800.0, d_est_km + 220.0), 19)
        else:
            d_est_km = 1600.0
            d_cands = np.linspace(500.0, 3500.0, 25)

        az_grid = np.linspace(0.0, 358.0, 180)
        mid_lats, mid_lons = great_circle_destination(lat0, lon0, (0.5 * d_cands)[:, None], az_grid[None, :])
        tx_lats, tx_lons = great_circle_destination(lat0, lon0, d_cands[:, None], az_grid[None, :])

        # Exact spherical Law of Sines obliquity factor sec(theta_inc(D)) / sec(theta_inc_ref)
        th_c = d_cands / r_e
        s1_c = np.sqrt(r_e * r_e + r_ion * r_ion - 2.0 * r_e * r_ion * np.cos(0.5 * th_c))
        sin_inc = (r_e * np.sin(0.5 * th_c)) / s1_c
        sec_inc = 1.0 / np.sqrt(np.maximum(0.06, 1.0 - sin_inc * sin_inc))
        sin_ref = (r_e * math.cos(math.radians(12.0))) / r_ion
        sec_ref = 1.0 / math.sqrt(1.0 - sin_ref * sin_ref)
        obliq_scale = (sec_inc / sec_ref)[:, None]  # (n_d, 1)

        ll_sw = np.zeros((len(d_cands), len(az_grid)), dtype=np.float64)
        if multipath_delay_ms is not None:
            ll_sw += -0.5 * (((d_cands - d_est_km) / 95.0) ** 2)[:, None]

        sw_epochs = (skywave_blk or {}).get("epochs") or []
        lat_l = np.linspace(-80.0, 80.0, 161)
        lon_l = np.linspace(-180.0, 179.0, 360)
        i_ml = np.clip(np.round((mid_lats + 80.0) / 1.0).astype(int), 0, 160)
        j_ml = np.clip(np.round((mid_lons + 180.0) / 1.0).astype(int), 0, 359)
        for ep_s in sw_epochs:
            mg_s, _, _ = chapman_muf_grid(float(ep_s["utc"]), lat_l, lon_l)
            muf_mid = mg_s[i_ml, j_ml] * obliq_scale
            is_open = bool(ep_s.get("open", float(ep_s.get("snr_db", 10.0)) >= 6.0))
            if is_open:
                # Signal reflected off F2 midpoint without skip-zone dropout: muf_mid >= f_mhz_sw
                ll_sw += np.where(muf_mid >= f_mhz_sw, -0.15 * ((muf_mid - f_mhz_sw) / 4.5) ** 2, -0.5 * ((f_mhz_sw - muf_mid) / 0.85) ** 2)
            else:
                ll_sw += np.where(muf_mid < f_mhz_sw, 0.0, -0.5 * ((muf_mid - f_mhz_sw) / 0.85) ** 2)

        id_b, ia_b = np.unravel_index(int(np.argmax(ll_sw)), ll_sw.shape)
        p_sw = np.exp(ll_sw - np.max(ll_sw))
        p_sw /= np.sum(p_sw)
        print(json.dumps({
            "classification": "SKYWAVE_OTH_TERRESTRIAL",
            "carrier_mhz": round(f_mhz_sw, 4),
            "multipath_delay_ms": (round(multipath_delay_ms, 4) if multipath_delay_ms is not None else None),
            "estimated_range_km": round(float(d_cands[id_b]), 1),
            "estimated_azimuth_deg": round(float(az_grid[ia_b]), 1),
            "estimated_origin_lat_deg": round(float(tx_lats[id_b, ia_b]), 2),
            "estimated_origin_lon_deg": round(float(tx_lons[id_b, ia_b]), 2),
        }, indent=2))
        return

    if len(ts_tr) < 6:
        raise SystemExit("blind-origin requires at least 6 carrier measurements or an HF skywave observation")

    t_r = ts_tr - ts_tr[0]
    span_s = float(t_r[-1])
    t_mid = 0.5 * span_s
    c_lin = np.polyfit(t_r - t_mid, fs_tr, deg=1)
    res_lin = fs_tr - np.polyval(c_lin, t_r - t_mid)
    rms_lin = float(np.sqrt(np.mean(res_lin ** 2)))
    slope_hz_s = float(c_lin[0])

    # Regime B1: Stationary local line-of-sight emitter (zero geometric Doppler curvature)
    if abs(slope_hz_s) <= 0.45 and rms_lin <= 10.0 and span_s < 900.0:
        print(json.dumps({
            "classification": "STATIONARY_TERRESTRIAL",
            "carrier_mhz": round(f_nom / 1e6, 6),
            "span_seconds": round(span_s, 2),
            "drift_hz_per_s": round(slope_hz_s, 4),
            "residual_rms_hz": round(rms_lin, 2),
        }, indent=2))
        return

    # Regime B2: Sidereal / extrasolar fixed celestial source (long baseline >= 900s matching Earth-spin sinusoid)
    if span_s >= 900.0:
        gmst_s = j2000_solar_gmst(ts_tr)[0]
        lst_s = gmst_s + math.radians(lon0)
        v_eq = (OMEGA_EARTH * WGS84_A * math.cos(math.radians(lat0))) * (f_nom / C_MPS)
        x_sid = np.column_stack([np.ones_like(lst_s), v_eq * np.sin(lst_s), -v_eq * np.cos(lst_s)])
        b_sid = np.linalg.lstsq(x_sid, fs_tr, rcond=None)[0]
        rms_sid = float(np.sqrt(np.mean((fs_tr - x_sid @ b_sid) ** 2)))
        cos_dec_est = math.hypot(float(b_sid[1]), float(b_sid[2]))
        if rms_sid <= 12.0 and rms_sid < 0.55 * rms_lin and 0.05 <= cos_dec_est <= 1.08:
            ra_est = math.degrees(math.atan2(float(b_sid[2]), float(b_sid[1]))) % 360.0
            dec_est = math.degrees(math.acos(min(1.0, cos_dec_est)))
            print(json.dumps({
                "classification": "SIDEREAL_EXTRASOLAR",
                "carrier_mhz": round(f_nom / 1e6, 6),
                "estimated_ra_deg": round(ra_est, 3),
                "estimated_abs_dec_deg": round(dec_est, 3),
                "residual_rms_hz": round(rms_sid, 2),
            }, indent=2))
            return

    # Regime B3 vs B4: Suborbital airborne mover vs Keplerian/oblate spaceborne orbit
    def _air_res(pa: np.ndarray) -> np.ndarray:
        dt_a = t_r - float(pa[0])
        v_a, d_a, df_a = float(pa[1]), float(pa[2]), float(pa[3])
        rdot_a = (v_a * v_a * dt_a) / np.sqrt(d_a * d_a + (v_a * dt_a) ** 2)
        ftx_a = f_nom + df_a
        return (ftx_a - ftx_a * (rdot_a / C_MPS)) - fs_tr

    sol_air = solve_nls(
        _air_res,
        np.array([t_mid, 240.0, 8000.0, float(np.median(fs_tr) - f_nom)]),
        [-120.0, 25.0, 200.0, -120000.0],
        [span_s + 120.0, 950.0, 80000.0, 120000.0],
        max_nfev=80,
    )
    rms_air = float(np.sqrt(np.mean(sol_air.fun ** 2)))

    # Estimate spherical shell altitude & closest-approach time t_tca_0 first to seed full oblate ECI state
    r_e_loc = local_earth_radius_m(lat0)

    def _sph_o_init(ps: np.ndarray) -> np.ndarray:
        ro = r_e_loc + float(ps[2]) * 1000.0
        om = math.sqrt(GM_EARTH / (ro ** 3))
        dt_s = t_r - float(ps[0])
        cpsi = math.cos(float(ps[1])) * np.cos(om * dt_s)
        rho = np.sqrt(r_e_loc ** 2 + ro ** 2 - 2.0 * r_e_loc * ro * cpsi)
        rdot = (r_e_loc * ro * math.cos(float(ps[1])) * om * np.sin(om * dt_s)) / rho
        ftx = f_nom + float(ps[3])
        return _project_pass_nuisance(t_r, (ftx - ftx * (rdot / C_MPS)) - fs_tr, no_pilot)

    sol_sph0 = solve_nls(
        _sph_o_init,
        np.array([t_mid, 0.05, 750.0, float(np.median(fs_tr) - f_nom)]),
        [-220.0, 1e-4, 340.0, -120000.0],
        [span_s + 220.0, 0.50, 1600.0, 120000.0],
        soft_scale=30.0,
    )
    t_tca_0 = float(sol_sph0.x[0])
    h_sph_0 = float(np.clip(sol_sph0.x[2], 360.0, 1550.0))

    lr0 = math.radians(lat0)
    best_orb = None
    for inc_seed, i_lo, i_hi in [
        (86.4, 74.0, 92.0),
        (98.2, 95.5, 102.5),
        (53.0, 28.0, 73.5),
    ]:
        h_seed_o = h_sph_0
        om_seed_o = math.sqrt(GM_EARTH / ((WGS84_A + h_seed_o * 1000.0) ** 3))
        ir0 = math.radians(inc_seed)
        if abs(math.tan(ir0)) > 0.1 and abs(math.tan(lr0) / math.tan(ir0)) > 0.98:
            continue
        lam_o = math.asin(float(np.clip(math.tan(lr0) / math.tan(ir0), -0.96, 0.96)))
        u0_tca = math.atan2(math.cos(lr0) * math.cos(ir0) * math.sin(lam_o) + math.sin(lr0) * math.sin(ir0), math.cos(lr0) * math.cos(lam_o))
        for br_o in (0, 1):
            for s_off in (-0.08, +0.08):
                rc_o = (-lam_o if br_o == 0 else math.pi + lam_o) + s_off
                us_o = (u0_tca if br_o == 0 else math.pi - u0_tca) - om_seed_o * t_tca_0

                def _orb_res(po: np.ndarray) -> np.ndarray:
                    fp_o = eci_rotating_doppler(t_r, float(po[1]), float(po[0]), float(po[2]), 0.0, f_nom, lat0, inc_deg=float(po[3]))[0]
                    return _project_pass_nuisance(t_r, fp_o - fs_tr, no_pilot)

                sol_o = solve_nls(
                    _orb_res,
                    np.array([rc_o, us_o, h_seed_o, inc_seed]),
                    [rc_o - 0.55, -2.0 * np.pi, max(340.0, h_seed_o - 180.0), i_lo],
                    [rc_o + 0.55, 2.0 * np.pi, min(1650.0, h_seed_o + 180.0), i_hi],
                    max_nfev=75,
                )
                rms_o = float(np.sqrt(np.mean(sol_o.fun ** 2)))
                a_cand = WGS84_A + float(sol_o.x[2]) * 1000.0
                rd_cand = -1.5 * WGS84_J2 * ((WGS84_A / a_cand) ** 2) * math.sqrt(GM_EARTH / (a_cand ** 3)) * math.cos(math.radians(float(sol_o.x[3])))
                sun_r = 2.0 * math.pi / (365.24219 * 86400.0)
                sso_bonus = 0.97 if abs(rd_cand - sun_r) / sun_r <= 0.15 else 1.0
                eff_rms = rms_o * sso_bonus
                if best_orb is None or eff_rms < best_orb[0]:
                    best_orb = (eff_rms, rms_o, br_o, float(sol_o.x[0]), float(sol_o.x[1]), float(sol_o.x[2]), float(sol_o.x[3]))

    if best_orb is None or (rms_air < 0.70 * best_orb[1] and float(sol_air.x[1]) < 900.0):
        print(json.dumps({
            "classification": "AIRBORNE_SUBORBITAL",
            "carrier_mhz": round(f_nom / 1e6, 6),
            "estimated_speed_mps": round(float(sol_air.x[1]), 1),
            "slant_range_min_km": round(float(sol_air.x[2]) / 1000.0, 2),
            "residual_rms_hz": round(rms_air, 2),
        }, indent=2))
        return

    _, rms_f, br_f, raan_rel_f, u0_f, h_f, inc_f = best_orb
    a_f = WGS84_A + h_f * 1000.0
    n_f = math.sqrt(GM_EARTH / (a_f ** 3))
    gam_f = 0.5 * WGS84_J2 * ((WGS84_A / a_f) ** 2)
    ci_f, si_f = math.cos(math.radians(inc_f)), math.sin(math.radians(inc_f))
    raan_dot_f = -3.0 * gam_f * n_f * ci_f
    om_u_f = n_f * (1.0 + 3.0 * gam_f * (4.0 * ci_f * ci_f - 1.0))
    sun_mean_rate = 2.0 * math.pi / (365.24219 * 86400.0)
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
    t_tca = float(t_fine[i_tca])
    rho_min = float(rho_fine[i_tca])
    r_earth_loc = local_earth_radius_m(lat0)
    sin_el = (a_f * a_f - r_earth_loc * r_earth_loc - rho_min * rho_min) / (2.0 * r_earth_loc * rho_min)
    el_max = math.degrees(math.asin(float(np.clip(sin_el, -1.0, 1.0))))

    # Sub-satellite WGS84 coordinates at closest approach t_TCA
    u_tca = u0_f + om_u_f * t_tca
    rn_tca = raan_rel_f + raan_dot_f * t_tca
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

    print(json.dumps({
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
    }, indent=2))


def _http_get_bytes(url: str, timeout: float = 20.0) -> bytes:
    """Fetch public radio observation payloads with generic headers and zero operator identifiers."""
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
) -> tuple[np.ndarray, float, float] | tuple[np.ndarray, float, float, bool]:
    """Stream GPSDO-nanosecond-aligned 12 kHz complex IQ directly from a public KiwiSDR WebSocket endpoint."""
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
    if len(pkt_gps) >= 8:
        ks_p = np.array([p[0] for p in pkt_gps], dtype=np.float64)
        ts_p = np.array([p[1] for p in pkt_gps], dtype=np.float64)
        slp, t_gps0 = np.polyfit(ks_p, ts_p, 1)
        sr_gps = 1.0 / float(slp)
        if 11980.0 <= sr_gps <= 12020.0:
            # Convert GPS seconds-of-week to Unix UTC (GPS epoch 315964800 + integer week - 18s leap offset)
            gps_now = time.time() - 315_964_800.0 + 18.0
            week_base_unix = math.floor((gps_now - float(t_gps0)) / 604_800.0 + 0.5) * 604_800.0 + 315_964_800.0 - 18.0
            t_utc0 = week_base_unix + float(t_gps0)
            n_out = min(int(round(seconds * rate_nom)), int(math.floor((len(iq_raw) - 1) * (rate_nom / sr_gps))))
            idx_f = (np.arange(n_out, dtype=np.float64) / rate_nom) * sr_gps
            x_idx = np.arange(len(iq_raw), dtype=np.float64)
            iq_sync = np.interp(idx_f, x_idx, np.real(iq_raw)) + 1j * np.interp(idx_f, x_idx, np.imag(iq_raw))
            if return_gps_flag:
                return iq_sync.astype(np.complex64), rate_nom, t_utc0, True
            return iq_sync.astype(np.complex64), rate_nom, t_utc0
    sr_use = sr_exact if sr_exact is not None else rate_nom
    iq_trim = iq_raw[: int(round(seconds * sr_use))].astype(np.complex64)
    if return_gps_flag:
        return iq_trim, sr_use, t_wall_start, False
    return iq_trim, sr_use, t_wall_start


def capture_spyserver_iq(host: str, port: int, freq_hz: int, seconds: float) -> tuple[np.ndarray, float, float]:
    """Stream raw Int16 complex IQ from a public Airspy SpyServer TCP node."""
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
            if (msg_type & 0xFFFF) == 0 and body_len >= 48:
                max_sr = struct.unpack("<I", body[8:12])[0]
                min_dec = struct.unpack("<I", body[16:20])[0]
                if max_sr > 0:
                    rate_hz = float(max_sr >> min_dec)
            elif (msg_type & 0xFFFF) == 101 and body_len >= 4:
                s16 = np.frombuffer(body[: (body_len // 4) * 4], dtype="<i2").astype(np.float32)
                chunks.append(s16[0::2] + 1j * s16[1::2])
    if not chunks:
        raise RuntimeError(f"No Int16 IQ blocks received from SpyServer {host}:{port}")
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


def discover_global_receivers(
    freq_hz: float,
    seconds: float = 8.0,
    network: str = "all",
    max_stations: int = 0,
    min_spacing_km: float = 0.0,
    require_gps: bool = False,
) -> list[dict]:
    """Discover all online open-channel public KiwiSDR (0-32 MHz) and Airspy SpyServer (VHF/UHF/L-band) receivers."""
    net_m = network.strip().lower()
    f_hz = float(freq_hz)
    dur_s = float(seconds)
    pool_out: list[dict] = []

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
                    if abs(lat) < 0.01 and abs(lon) < 0.01:
                        continue
                    b_str = str(nd.get("bands", "0-30000000"))
                    m_b = re.match(r"(\d+)-(\d+)", b_str)
                    if m_b and not (float(m_b.group(1)) <= f_hz <= float(m_b.group(2))):
                        continue
                    m_u = re.match(r"https?://([^/:]+)(?::(\d+))?", str(nd.get("url", "")))
                    if not m_u:
                        continue
                    host, port = m_u.group(1), int(m_u.group(2) or 8073)
                    snr_tok = str(nd.get("snr", "0,0")).split(",")[0]
                    snr_v = int(snr_tok) if snr_tok.isdigit() else 0
                    uri = f"kiwi://{host}:{port}/{f_khz:.3f}/{dur_s:.1f}"
                    pool_out.append({
                        "net": "kiwi",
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

    if net_m in ("all", "spyserver") and not require_gps:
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
                if abs(lat) < 0.01 and abs(lon) < 0.01:
                    continue
                host, port = str(s["streamingHost"]), int(s.get("streamingPort", 5555))
                uri = f"spyserver://{host}:{port}/{int(round(f_hz))}/{dur_s:.1f}"
                pool_out.append({
                    "net": "spyserver",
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

    # Rank GPSDO-disciplined high-SNR multi-slot nodes first so wave anchors sit at the front of the list
    pool_out.sort(key=lambda x: (1 if x["has_gps"] else 0, min(3, x["free_slots"]), x["snr_db"], x["fixes_min"]), reverse=True)
    if min_spacing_km > 0.0:
        dedup: list[dict] = []
        for c in pool_out:
            if all(geodesic_distance_km(c["lat"], c["lon"], k["lat"], k["lon"]) >= min_spacing_km for k in dedup):
                dedup.append(c)
        pool_out = dedup
    if int(max_stations) > 0:
        pool_out = pool_out[: int(max_stations)]
    return pool_out


def deskew_unlocked_streams(records: list[dict]) -> list[dict]:
    """Parasitically discipline crystal-drifting / buffer-jittered streams onto GPSDO-locked anchors via in-band carriers & HBT sferics."""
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
                dlt = parabolic_peak_offset(math.log(float(sp_a[ipk - 1]) + 1e-18), math.log(float(sp_a[ipk]) + 1e-18), math.log(float(sp_a[ipk + 1]) + 1e-18))
                f_ref_a = float(fg_a[ipk]) + dlt * (fs_a / float(n_a))
        dec_e = max(1, int(round(fs_a / 1000.0)))
        fs_e = fs_a / float(dec_e)
        ne = n_a // dec_e
        env_a = (np.abs(iq_a[: ne * dec_e]) ** 2).reshape(ne, dec_e).mean(axis=1)
        env_a = (env_a - float(np.mean(env_a))) / (float(np.std(env_a)) + 1e-12)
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
            n_out = int(math.floor((len(iq_u) - 1) * (fs_target / fs_u)))
            idx_f = (np.arange(n_out, dtype=np.float64) / fs_target) * fs_u
            xi = np.arange(len(iq_u), dtype=np.float64)
            iq_u = np.interp(idx_f, xi, np.real(iq_u)) + 1j * np.interp(idx_f, xi, np.imag(iq_u))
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
                    dlt_u = parabolic_peak_offset(math.log(float(sp_u[jpk - 1]) + 1e-18), math.log(float(sp_u[jpk]) + 1e-18), math.log(float(sp_u[jpk + 1]) + 1e-18))
                    f_meas_u = float(fg_u[jpk]) + dlt_u * (fs_u / float(n_u))
                    df_corr = f_meas_u - f_ref_a
                    tv_u = np.arange(n_u, dtype=np.float64) / fs_u
                    iq_u *= np.exp(-2j * math.pi * df_corr * tv_u)

        dec_u = max(1, int(round(fs_u / fs_e)))
        nu_e = len(iq_u) // dec_u
        dt_corr = 0.0
        if nu_e >= 64 and len(env_a) >= 64:
            env_u = (np.abs(iq_u[: nu_e * dec_u]) ** 2).reshape(nu_e, dec_u).mean(axis=1)
            env_u = (env_u - float(np.mean(env_u))) / (float(np.std(env_u)) + 1e-12)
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
                    # lag_s > 0 means feature appears at larger sample index in u -> u started EARLIER by lag_s!
                    u["t0"] = float(anc_r["t0"]) - lag_s
                    u["has_utc"] = True
                    dt_corr = float(anc_r["t0"]) - lag_s
        u["iq"] = iq_u
        u["deskew_hz"] = round(df_corr, 4)
        u["deskewed_t0"] = round(dt_corr, 6) if dt_corr != 0.0 else None
    return records


def resolve_station_specs(args: argparse.Namespace, default_freq_hz: float, default_seconds: float = 8.0) -> list[str]:
    """Merge explicit --stations, --stations-file, and --auto-global directory discovery (max_stations=0 uses all online nodes)."""
    specs: list[str] = list(getattr(args, "stations", None) or [])
    if getattr(args, "stations_file", None):
        for ln in pathlib.Path(args.stations_file).read_text(encoding="utf-8-sig").splitlines():
            s_ln = ln.strip()
            if s_ln and not s_ln.startswith("#"):
                specs.append(s_ln)
    if getattr(args, "auto_global", False):
        net_s = str(getattr(args, "network", "all"))
        max_st = int(getattr(args, "max_stations", 0))
        dur_s = float(getattr(args, "seconds", default_seconds))
        min_sp = float(getattr(args, "min_spacing_km", 0.0))
        disc = discover_global_receivers(default_freq_hz, seconds=dur_s, network=net_s, max_stations=max_st, min_spacing_km=min_sp)
        specs.extend(d["spec"] for d in disc)
    return specs


def cmd_blind_harvest(args: argparse.Namespace) -> None:
    """Harvest the maximum reachable global pool of KiwiSDR + SpyServer streams in bounded-concurrency waves with crystal deskewing."""
    f_hz = float(args.freq_khz) * 1000.0 if getattr(args, "freq_khz", None) is not None else float(args.freq_mhz) * 1.0e6
    dur_s = float(args.seconds)
    max_par = max(2, int(args.max_parallel))
    cands = discover_global_receivers(
        f_hz,
        seconds=dur_s,
        network=str(args.network),
        max_stations=int(args.max_stations),
        min_spacing_km=float(args.min_spacing_km),
        require_gps=bool(args.gps_only),
    )
    if not cands:
        raise SystemExit(f"No reachable online public receivers found covering {f_hz / 1e3:.1f} kHz")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep up to 3 multi-slot GPSDO anchors across waves when harvesting more than max_parallel stations
    anchors_pool = [c for c in cands if c["has_gps"] and c["free_slots"] >= 2][:3]
    rest_pool = [c for c in cands if c not in anchors_pool]
    waves: list[list[dict]] = []
    if len(cands) <= max_par or not anchors_pool:
        for i in range(0, len(cands), max_par):
            waves.append(cands[i : i + max_par])
    else:
        step_w = max(1, max_par - len(anchors_pool))
        for i in range(0, len(rest_pool), step_w):
            waves.append(anchors_pool + rest_pool[i : i + step_w])

    def _cap_cand(c: dict) -> dict | None:
        try:
            if c["net"] == "kiwi":
                iq_v, fs_v, t0_v, gps_ok = capture_kiwisdr_iq(c["host"], c["port"], f_hz / 1000.0, dur_s, return_gps_flag=True)  # type: ignore[misc]
                return {**c, "iq": iq_v.astype(np.complex128), "fs": float(fs_v), "t0": float(t0_v), "has_gps": bool(gps_ok), "has_utc": bool(gps_ok)}
            iq_v, fs_v, t0_v, _ = load_iq_source(c["uri"], default_rate_hz=48_000.0)
            return {**c, "iq": iq_v.astype(np.complex128), "fs": float(fs_v), "t0": float(t0_v), "has_gps": False, "has_utc": False}
        except Exception:
            return None

    saved_specs: list[str] = []
    manifest_nodes: list[dict] = []
    seen_hosts: set[tuple[str, int]] = set()
    for w_idx, w_cands in enumerate(waves):
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_par, len(w_cands))) as pool:
            got_w = [r for r in pool.map(_cap_cand, w_cands) if r is not None]
        if not got_w:
            continue
        deskew_unlocked_streams(got_w)
        # Align simultaneous wave onto overlapping UTC window when timestamps are available
        utc_r = [r for r in got_w if r.get("has_utc")]
        if len(utc_r) >= 2:
            t0_arr = np.array([r["t0"] for r in utc_r])
            t1_arr = np.array([r["t0"] + len(r["iq"]) / r["fs"] for r in utc_r])
            tw0 = float(np.percentile(t0_arr, 80))
            tw1 = float(np.percentile(t1_arr, 20))
            if tw1 - tw0 >= 3.0:
                for r in got_w:
                    if r.get("has_utc") and r["t0"] <= tw0 and (r["t0"] + len(r["iq"]) / r["fs"]) >= tw1:
                        i0 = max(0, int(round((tw0 - r["t0"]) * r["fs"])))
                        nc = int(round((tw1 - tw0) * r["fs"]))
                        r["iq"] = r["iq"][i0 : i0 + nc]
                        r["t0"] = tw0
        for r in got_w:
            hk = (r["host"], int(r["port"]))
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
                "lat": r["lat"],
                "lon": r["lon"],
                "fs_hz": r["fs"],
                "t0_utc": round(float(r["t0"]), 6),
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
        "crystal_deskewed_count": sum(1 for m in manifest_nodes if not m["gps_locked"]),
        "stations_file": str(st_txt),
        "manifest_file": str(mf_path),
    }
    mf_path.write_text(json.dumps({**summary, "stations": manifest_nodes}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def load_iq_source(src: str, default_rate_hz: float = 48_000.0) -> tuple[np.ndarray, float, float, float | None]:
    """Load complex IQ samples, sample rate (Hz), start UTC, and optional carrier MHz from a file or live URI."""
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
    """Parse 'lat,lon,path_or_uri' into normalized station coordinates, IQ/envelope stream, or Doppler track."""
    parts = spec.split(",", 2)
    if len(parts) != 3:
        raise SystemExit(f"Station spec must be 'lat,lon,path_or_uri': {spec}")
    s_lat, s_lon, src = float(parts[0]), float(parts[1]), parts[2].strip()
    if not (src.startswith("kiwi://") or src.startswith("spyserver://") or src.startswith("http://") or src.startswith("https://")):
        p = pathlib.Path(src)
        if p.suffix.lower() == ".json":
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d.get("envelope"), list):
                return {
                    "lat": s_lat,
                    "lon": s_lon,
                    "env": np.array(d["envelope"], dtype=np.float64),
                    "rate_hz": float(d.get("rate_hz", default_rate_hz)),
                    "t0": float(d.get("t0_utc", 1_704_320_000.0)),
                }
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
    iq, fs, t0_f, f_mhz = load_iq_source(src, default_rate_hz=default_rate_hz)
    return {"lat": s_lat, "lon": s_lon, "iq": iq, "rate_hz": fs, "t0": t0_f, "f_mhz": f_mhz}


def cmd_blind_array(args: argparse.Namespace) -> None:
    """Aggregate uncontrolled multi-station streams via HBT intensity interferometry (parallax sieve + TDOA)
    or multi-station differential Doppler (6-DOF state vector + mid-pass thruster maneuver detection).
    """
    f_def_hz = (float(args.freq_mhz) * 1.0e6) if getattr(args, "freq_mhz", None) else 14_074_000.0
    spec_list = resolve_station_specs(args, default_freq_hz=f_def_hz, default_seconds=8.0)
    if getattr(args, "satnogs_obs", None):
        meta = fetch_satnogs_observations([int(x) for x in args.satnogs_obs])
        if not spec_list:
            print(json.dumps({"satnogs_observations": meta}, indent=2))
            return

    max_par = max(1, int(getattr(args, "max_parallel", 28)))

    def _safe_uncontrolled(sp_s: str) -> dict | None:
        s_clean = sp_s.lstrip("\ufeff")
        is_live = any(u in s_clean for u in ("kiwi://", "spyserver://", "http://", "https://"))
        try:
            return _load_uncontrolled_station(s_clean, default_rate_hz=float(args.rate_hz))
        except Exception:
            if is_live:
                return None
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_par, max(1, len(spec_list)))) as pool:
        stations = [s for s in pool.map(_safe_uncontrolled, spec_list) if s is not None]
    if len(stations) < 3:
        raise SystemExit("blind-array requires at least 3 uncontrolled stations for wavefront parallax or 6-DOF state inversion")

    r_st = np.array([wgs84_ecef(st["lat"], st["lon"]) for st in stations], dtype=np.float64)  # (K, 3)

    # Branch 1: Multi-station Doppler tracks -> 6-DOF instantaneous state vector + orbital thruster maneuver test
    if all("t_track" in st for st in stations):
        t0_c = max(float(st["t_track"][0]) for st in stations)
        t1_c = min(float(st["t_track"][-1]) for st in stations)
        t_mid = 0.5 * (t0_c + t1_c)
        f_nom_a = float(args.freq_mhz) * 1e6 if getattr(args, "freq_mhz", None) else float(stations[0]["f_nom"])

        # Convert station ECEF at each station's timestamps to inertial ECI relative to t_mid
        st_eci = []
        for k, st in enumerate(stations):
            tk = st["t_track"]
            fk = st["f_track"]
            tau = tk - t_mid
            th = OMEGA_EARTH * tau
            ct, st_a = np.cos(th), np.sin(th)
            rk0 = r_st[k]
            rx = rk0[0] * ct - rk0[1] * st_a
            ry = rk0[0] * st_a + rk0[1] * ct
            rz = np.full_like(tau, rk0[2])
            vx = -OMEGA_EARTH * ry
            vy = OMEGA_EARTH * rx
            vz = np.zeros_like(tau)
            st_eci.append((tau, fk, np.stack([rx, ry, rz], axis=1), np.stack([vx, vy, vz], axis=1)))

        lat_mean = float(np.mean([st["lat"] for st in stations]))
        lon_mean = float(np.mean([st["lon"] for st in stations]))
        u_up = wgs84_ecef(lat_mean, lon_mean)
        u_up /= np.linalg.norm(u_up)
        u_east = np.array([-math.sin(math.radians(lon_mean)), math.cos(math.radians(lon_mean)), 0.0])
        u_north = np.cross(u_up, u_east)

        def _fdoa_res(x: np.ndarray, with_burn: bool) -> np.ndarray:
            r0 = x[0:3] * 1000.0
            v0 = x[3:6] * 1000.0
            dv_burn = x[6:9] if with_burn else np.zeros(3)  # m/s mid-pass delta-v burn vector
            rmag = max(float(np.linalg.norm(r0)), WGS84_A + 100e3)
            z2_r2 = (r0[2] / rmag) ** 2
            j2_fac = 1.5 * WGS84_J2 * ((WGS84_A / rmag) ** 2)
            g_grav = -(GM_EARTH / (rmag ** 3)) * np.array([
                r0[0] * (1.0 + j2_fac * (1.0 - 5.0 * z2_r2)),
                r0[1] * (1.0 + j2_fac * (1.0 - 5.0 * z2_r2)),
                r0[2] * (1.0 + j2_fac * (3.0 - 5.0 * z2_r2)),
            ])
            rv_dot = float(np.dot(r0, v0))
            j_grav = -(GM_EARTH / (rmag ** 3)) * (v0 - 3.0 * (rv_dot / (rmag * rmag)) * r0)
            chunks = []
            for tau, fk, r_obs, v_obs in st_eci:
                t_col = tau[:, None]
                r_sat = r0[None, :] + v0[None, :] * t_col + 0.5 * g_grav[None, :] * (t_col ** 2) + (1.0 / 6.0) * j_grav[None, :] * (t_col ** 3)
                v_sat = v0[None, :] + g_grav[None, :] * t_col + 0.5 * j_grav[None, :] * (t_col ** 2)
                if with_burn:
                    # Smooth 8-second finite-burn ramp centered at t_mid: v_burn(tau) = 0.5*(1 + tanh(tau/4))*dv, r_burn(tau) = integral(v_burn)
                    w_v = 0.5 * (1.0 + np.tanh(t_col / 4.0))
                    w_r = 0.5 * (t_col + 4.0 * np.log(np.cosh(np.clip(t_col / 4.0, -20.0, 20.0))) - 4.0 * math.log(1.0))
                    r_sat = r_sat + w_r * dv_burn[None, :]
                    v_sat = v_sat + w_v * dv_burn[None, :]
                dr = r_sat - r_obs
                dv = v_sat - v_obs
                rho = np.linalg.norm(dr, axis=1) + 1e-6
                rdot = np.sum(dr * dv, axis=1) / rho
                fp = f_nom_a * (1.0 - rdot / C_MPS)
                d = fp - fk
                chunks.append(d - np.mean(d))
            return np.concatenate(chunks)

        best_bal = None
        for h_s in (550.0, 800.0):
            r_seed_km = ((WGS84_A + h_s * 1000.0) * u_up) / 1000.0
            v_mag_kms = math.sqrt(GM_EARTH / (WGS84_A + h_s * 1000.0)) / 1000.0
            for az_v in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                v_seed_kms = v_mag_kms * (math.cos(az_v) * u_north + math.sin(az_v) * u_east)
                sol_b = solve_nls(
                    lambda p: _fdoa_res(p, False),
                    np.concatenate([r_seed_km, v_seed_kms]),
                    [-45000.0] * 3 + [-12.0] * 3,
                    [45000.0] * 3 + [12.0] * 3,
                    max_nfev=120,
                )
                rms_b = float(np.sqrt(np.mean(sol_b.fun ** 2)))
                if best_bal is None or rms_b < best_bal[0]:
                    best_bal = (rms_b, sol_b.x)

        rms_bal, x_bal = best_bal
        sol_th = solve_nls(
            lambda p: _fdoa_res(p, True),
            np.concatenate([x_bal, np.zeros(3)]),
            [-45000.0] * 3 + [-12.0] * 3 + [-250.0] * 3,
            [45000.0] * 3 + [12.0] * 3 + [250.0] * 3,
            max_nfev=140,
        )
        rms_th = float(np.sqrt(np.mean(sol_th.fun ** 2)))
        dv_vec = sol_th.x[6:9]
        dv_mag = float(np.linalg.norm(dv_vec))
        maneuver = bool((rms_th < 0.60 * rms_bal) and (dv_mag >= 0.4))
        x_win = sol_th.x if maneuver else x_bal
        r_fit_m = x_win[0:3] * 1000.0
        v_fit_kms = x_win[3:6]
        sub_lon = math.degrees(math.atan2(float(r_fit_m[1]), float(r_fit_m[0])))
        sub_lat = math.degrees(math.atan2(float(r_fit_m[2]), (1.0 - WGS84_E2) * math.hypot(float(r_fit_m[0]), float(r_fit_m[1]))))
        alt_km = (float(np.linalg.norm(r_fit_m)) - local_earth_radius_m(sub_lat)) / 1000.0

        print(json.dumps({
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
        }, indent=2))
        return

    # Branch 2: Hanbury Brown-Twiss unlocked intensity interferometry (wavefront parallax sieve + TDOA multilateration)
    fs_common = min(float(st["rate_hz"]) for st in stations)
    t0_ref = float(stations[0].get("t0", 1_704_320_000.0))
    envs = []
    for st in stations:
        if "env" in st:
            ev = st["env"].astype(np.float64)
        else:
            iq_s = st["iq"]
            dec = max(1, int(round(float(st["rate_hz"]) / fs_common)))
            n_d = len(iq_s) // dec
            ev = (np.abs(iq_s[: n_d * dec]) ** 2).reshape(n_d, dec).mean(axis=1).astype(np.float64)
        ev = (ev - float(np.mean(ev))) / (float(np.std(ev)) + 1e-12)
        envs.append(ev)
    n_min = min(len(e) for e in envs)
    envs = [e[:n_min] for e in envs]
    n_fft_c = 1 << int(math.ceil(math.log2(2 * n_min)))
    f_envs = [np.fft.rfft(e, n=n_fft_c) for e in envs]

    max_base_m = max(float(np.linalg.norm(r_st[i] - r_st[j])) for i in range(len(stations)) for j in range(i + 1, len(stations)))
    max_lag_samp = min(n_min // 2 - 2, int(math.ceil((max_base_m / C_MPS + 0.008) * fs_common)) + 4)

    def _pair_delay(i: int, j: int) -> tuple[float, float]:
        return hbt_cross_correlate_delay(f_envs[i], f_envs[j], n_min, n_fft_c, max_lag_samp, fs_common)

    pairs = []
    for i in range(len(stations)):
        for j in range(i + 1, len(stations)):
            dt_ij, snr_ij = _pair_delay(i, j)
            pairs.append((i, j, dt_ij, snr_ij))
    dt_obs = np.array([p[2] for p in pairs], dtype=np.float64)
    b_vecs = np.array([r_st[j] - r_st[i] for i, j, _, _ in pairs], dtype=np.float64)
    min_snr_z = min(p[3] for p in pairs)

    # Model A: Infinite-range Euclidean plane wave (dt_ij = -(r_j - r_i) . s_hat / c)
    s_lst = np.linalg.lstsq(-b_vecs / C_MPS, dt_obs, rcond=None)[0]
    s_norm = max(1e-9, float(np.linalg.norm(s_lst)))
    s_init = s_lst / s_norm
    dec_0 = math.asin(float(np.clip(s_init[2], -1.0, 1.0)))
    lon_0_s = math.atan2(float(s_init[1]), float(s_init[0]))

    def _pw_res(ang: np.ndarray) -> np.ndarray:
        dc, ln = float(ang[0]), float(ang[1])
        sh = np.array([math.cos(dc) * math.cos(ln), math.cos(dc) * math.sin(ln), math.sin(dc)])
        return (-(b_vecs @ sh) / C_MPS) - dt_obs

    sol_pw = solve_nls(_pw_res, np.array([dec_0, lon_0_s]), [-0.5 * math.pi, -2.0 * math.pi], [0.5 * math.pi, 2.0 * math.pi])
    rms_plane_us = float(np.sqrt(np.mean(sol_pw.fun ** 2))) * 1e6
    dec_ece, lon_ece = float(sol_pw.x[0]), float(sol_pw.x[1])
    gmst_deg_a = math.degrees(float(j2000_solar_gmst(t0_ref)[0])) % 360.0
    ra_j2000 = (gmst_deg_a + math.degrees(lon_ece)) % 360.0
    dec_j2000 = math.degrees(dec_ece)

    # Model B: Curved spherical wavefront on WGS84 Earth surface (h = 0) & general 3D finite-range space
    lats_g = np.linspace(-78.0, 78.0, 53)
    lons_g = np.linspace(-180.0, 177.0, 120)
    pts_surf = wgs84_surface_grid_ecef(lats_g, lons_g)
    dists_k = np.linalg.norm(r_st[:, None, :] - pts_surf[None, :, :], axis=2)  # (K, 6360)
    ss_surf = np.zeros(len(pts_surf), dtype=np.float64)
    for idx_p, (i, j, dt_ij, _) in enumerate(pairs):
        ss_surf += (((dists_k[j] - dists_k[i]) / C_MPS) - dt_ij) ** 2
    best_g = int(np.argmin(ss_surf))
    lat_s0 = float(lats_g[best_g // len(lons_g)])
    lon_s0 = float(lons_g[best_g % len(lons_g)])

    def _surf_res(x: np.ndarray) -> np.ndarray:
        ps = wgs84_ecef(float(x[0]), float(x[1]), 0.0)
        dk = np.linalg.norm(r_st - ps[None, :], axis=1)
        return np.array([(dk[j] - dk[i]) / C_MPS - dt_ij for i, j, dt_ij, _ in pairs])

    sol_surf = solve_nls(_surf_res, np.array([lat_s0, lon_s0]), [-85.0, -360.0], [85.0, 360.0], max_nfev=90)
    rms_surf_us = float(np.sqrt(np.mean(sol_surf.fun ** 2))) * 1e6

    # Also test elevated finite-range 3D source (LEO / GEO / Cislunar parallax)
    best_3d = (rms_surf_us, float(sol_surf.x[0]), ((float(sol_surf.x[1]) + 180.0) % 360.0) - 180.0, 0.0)
    for log10_h in (2.8, 4.55, 5.58):
        def _sp3_res(x: np.ndarray) -> np.ndarray:
            ps = wgs84_ecef(float(x[0]), float(x[1]), (10.0 ** float(x[2])) * 1000.0)
            dk = np.linalg.norm(r_st - ps[None, :], axis=1)
            return np.array([(dk[j] - dk[i]) / C_MPS - dt_ij for i, j, dt_ij, _ in pairs])

        s3 = solve_nls(_sp3_res, np.array([dec_j2000 if abs(dec_j2000) < 80 else 0.0, math.degrees(lon_ece), log10_h]), [-85.0, -360.0, 0.5], [85.0, 360.0, 6.2], max_nfev=90)
        r3_us = float(np.sqrt(np.mean(s3.fun ** 2))) * 1e6
        if r3_us < best_3d[0]:
            best_3d = (r3_us, float(s3.x[0]), ((float(s3.x[1]) + 180.0) % 360.0) - 180.0, 10.0 ** float(s3.x[2]))

    rms_curv_us, lat_c, lon_c, alt_c_km = best_3d
    if rms_plane_us <= max(1.25 * rms_curv_us, 0.45e6 / fs_common) or alt_c_km > 800_000.0:
        print(json.dumps({
            "mode": "HBT_INTENSITY_INTERFEROMETER",
            "wavefront_regime": "EXTRASOLAR_PLANE_WAVE",
            "stations_used": len(stations),
            "min_coincidence_sigma": round(min_snr_z, 2),
            "ra_j2000_deg": round(ra_j2000, 3),
            "dec_j2000_deg": round(dec_j2000, 3),
            "plane_wave_rms_us": round(rms_plane_us, 2),
            "curved_wave_rms_us": round(rms_curv_us, 2),
        }, indent=2))
    else:
        if rms_surf_us <= max(1.20 * rms_curv_us, 0.45e6 / fs_common) or alt_c_km <= 25.0:
            reg_lbl = "TERRESTRIAL_EMITTER"
            lat_c = float(sol_surf.x[0])
            lon_c = ((float(sol_surf.x[1]) + 180.0) % 360.0) - 180.0
            alt_c_km = 0.0
            rms_curv_us = rms_surf_us
        elif alt_c_km <= 25_000.0:
            reg_lbl = "LEO_OR_MEO_SPACECRAFT"
        elif alt_c_km <= 50_000.0:
            reg_lbl = "GEOSTATIONARY_BELT"
        else:
            reg_lbl = "CISLUNAR_SPACE"
        print(json.dumps({
            "mode": "HBT_INTENSITY_INTERFEROMETER",
            "wavefront_regime": reg_lbl,
            "stations_used": len(stations),
            "min_coincidence_sigma": round(min_snr_z, 2),
            "origin_lat_deg": round(lat_c, 3),
            "origin_lon_deg": round(lon_c, 3),
            "origin_alt_km": round(alt_c_km, 2),
            "curved_wave_rms_us": round(rms_curv_us, 2),
            "plane_wave_rms_us": round(rms_plane_us, 2),
        }, indent=2))


def cmd_blind_audit(args: argparse.Namespace) -> None:
    """Audit an untrusted or public receiver's claimed coordinates and UTC clock against natural sky physics."""
    b_pos = io.StringIO()
    with contextlib.redirect_stdout(b_pos):
        cmd_blind_coldstart(argparse.Namespace(
            survey_json=args.survey_json,
            passes=list(args.passes or []),
            no_satellites=bool(args.no_satellites),
            no_pilot=bool(args.no_pilot),
            natural_only=bool(args.natural_only),
        ))
    sol_pos = json.loads(b_pos.getvalue())
    phys_lat = float(sol_pos["map_lat_deg"])
    phys_lon = float(sol_pos["map_lon_deg"])

    b_clk = io.StringIO()
    with contextlib.redirect_stdout(b_clk):
        cmd_blind_clock(argparse.Namespace(
            survey_json=args.survey_json,
            passes=list(args.passes or []),
            lat=float(args.claimed_lat),
            lon=float(args.claimed_lon),
            reference_date="",
            no_satellites=bool(args.no_satellites),
            natural_only=bool(args.natural_only),
        ))
    sol_clk = json.loads(b_clk.getvalue())
    clk_off_s = float(sol_clk["map_clock_offset_seconds"])

    dist_km = geodesic_distance_km(float(args.claimed_lat), float(args.claimed_lon), phys_lat, phys_lon)

    print(json.dumps({
        "claimed_lat_lon": [float(args.claimed_lat), float(args.claimed_lon)],
        "physical_lat_lon": [phys_lat, phys_lon],
        "position_discrepancy_km": round(dist_km, 2),
        "clock_discrepancy_seconds": round(clk_off_s, 2),
        "location_spoof_flagged": bool(dist_km > float(args.pos_tol_km)),
        "clock_tamper_flagged": bool(abs(clk_off_s) > float(args.clock_tol_s)),
    }, indent=2))


def cmd_blind_sense(args: argparse.Namespace) -> None:
    """Passive geophysical sensing: HF Bragg ocean-current spectroscopy, solar X-ray flare SWF, or N-wave shockwaves."""
    if getattr(args, "flare_stations", None):
        f_specs = list(args.flare_stations)
        if len(f_specs) < 4:
            raise SystemExit("--flare-stations requires at least 4 station shortwave power series or IQ/URI streams")
        fl_obs = []
        t_drops = []
        default_fm = float(args.freq_mhz) if getattr(args, "freq_mhz", None) else 14.0
        for sp in f_specs:
            parts = sp.split(",")
            sla, slo = float(parts[0]), float(parts[1])
            if len(parts) >= 4 and not parts[2].strip().endswith((".json", ".wav", ".iq", ".cf32")):
                fm_in = float(parts[2])
                src_fl = ",".join(parts[3:]).strip()
            else:
                fm_in = default_fm
                src_fl = ",".join(parts[2:]).strip()
            if (not src_fl.startswith(("kiwi://", "spyserver://", "http://", "https://"))) and pathlib.Path(src_fl).suffix.lower() == ".json":
                d_fl = json.loads(pathlib.Path(src_fl).read_text(encoding="utf-8"))
                fm = float(d_fl.get("f_mhz", fm_in))
                ts = np.array([float(x["t"]) for x in d_fl["samples"]], dtype=np.float64)
                pwr = np.array([float(x["floor_db"]) for x in d_fl["samples"]], dtype=np.float64)
            else:
                iq_fl, fs_fl, t0_fl, uri_mhz = load_iq_source(src_fl, default_rate_hz=float(args.rate_hz))
                fm = float(uri_mhz) if uri_mhz is not None else fm_in
                blk = max(64, int(round(fs_fl)))
                n_b = len(iq_fl) // blk
                if n_b < 8:
                    blk = max(16, len(iq_fl) // 16)
                    n_b = len(iq_fl) // blk
                segs = (np.abs(iq_fl[: n_b * blk]) ** 2).reshape(n_b, blk)
                pwr = 10.0 * np.log10(np.mean(segs, axis=1) + 1e-18)
                ts = t0_fl + (np.arange(n_b, dtype=np.float64) + 0.5) * (blk / fs_fl)

            w_h = max(2, min(8, len(pwr) // 8))
            cs = np.pad(np.cumsum(pwr), (1, 0))
            pre = (cs[w_h : len(cs) - w_h] - cs[: len(cs) - 2 * w_h]) / float(w_h)
            post = (cs[2 * w_h :] - cs[w_h : len(cs) - w_h]) / float(w_h)
            drops = pre - post
            i_pk = int(np.argmax(drops))
            drop_db = max(0.0, float(drops[i_pk]))
            if drop_db >= 1.5:
                dlt_fl = 0.0
                if 0 < i_pk < len(drops) - 1 and (drops[i_pk - 1] - 2.0 * drops[i_pk] + drops[i_pk + 1]) < -1e-12:
                    dlt_fl = parabolic_peak_offset(drops[i_pk - 1], drops[i_pk], drops[i_pk + 1])
                dt_fl_step = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
                t_drops.append(float(ts[w_h + i_pk]) + dlt_fl * dt_fl_step)
            fl_obs.append((sla, slo, fm, ts, pwr, drop_db))

        t_onset = float(np.median(t_drops)) if t_drops else float(fl_obs[0][3][len(fl_obs[0][3]) // 2])
        d10_meas = []
        u_sts = []
        decay_taus = []
        for sla, slo, fm, ts, pwr, _ in fl_obs:
            dt_med = float(np.median(np.diff(ts))) if len(ts) > 1 else 10.0
            pre_m = (ts >= t_onset - max(60.0, 40.0 * dt_med)) & (ts < t_onset - 1.5 * dt_med)
            post_m = (ts >= t_onset) & (ts <= t_onset + max(30.0, 25.0 * dt_med))
            base_fl = float(np.median(pwr[pre_m])) if np.any(pre_m) else float(np.percentile(pwr, 85))
            drop_k = max(0.0, base_fl - float(np.min(pwr[post_m]))) if np.any(post_m) else 0.0
            d10_meas.append(drop_k * ((fm / 10.0) ** 2))
            if drop_k >= 2.0:
                tail_m = ts >= t_onset
                t_tl = ts[tail_m] - t_onset
                y_tl = np.maximum(0.0, base_fl - pwr[tail_m])
                if len(t_tl) >= 5:
                    i_pk_t = int(np.argmax(y_tl))
                    t_fit, y_fit = t_tl[i_pk_t:] - t_tl[i_pk_t], y_tl[i_pk_t:]
                    if len(t_fit) >= 4 and float(y_fit[0]) >= 1.5:
                        s_dc = solve_nls(
                            lambda q: q[0] * np.exp(-t_fit / q[1]) - y_fit,
                            np.array([float(y_fit[0]), max(10.0, 0.5 * float(t_fit[-1]))]),
                            [0.1, 1.0],
                            [200.0, 7200.0],
                            max_nfev=60,
                        )
                        decay_taus.append(float(s_dc.x[1]))
            lr, lor = math.radians(sla), math.radians(slo)
            u_sts.append([math.cos(lr) * math.cos(lor), math.cos(lr) * math.sin(lor), math.sin(lr)])
        d10_arr = np.array(d10_meas, dtype=np.float64)
        u_mat = np.array(u_sts, dtype=np.float64)

        # Vectorized global sub-solar zenith scan (37 x 72) + nonlinear refinement
        decs_g = np.radians(np.linspace(-24.0, 24.0, 37))[:, None]
        lons_g = np.radians(np.linspace(-180.0, 175.0, 72))[None, :]
        s_grid = np.stack([
            (np.cos(decs_g) * np.cos(lons_g)).ravel(),
            (np.cos(decs_g) * np.sin(lons_g)).ravel(),
            np.broadcast_to(np.sin(decs_g), (37, 72)).ravel(),
        ], axis=0)  # (3, 2664)
        cz_mat = np.maximum(0.0, u_mat @ s_grid) ** 0.75  # (K, 2664)
        cz_norm2 = np.sum(cz_mat * cz_mat, axis=0)
        a10_grid = np.where(cz_norm2 > 1e-6, np.maximum(0.0, (d10_arr @ cz_mat) / np.maximum(1e-9, cz_norm2)), 0.0)
        ss_grid = np.sum((d10_arr[:, None] - a10_grid[None, :] * cz_mat) ** 2, axis=0)
        ss_grid = np.where(cz_norm2 > 1e-6, ss_grid, 1e18)
        ib_fl = int(np.argmin(ss_grid))
        dec_init = float(np.linspace(-24.0, 24.0, 37)[ib_fl // 72])
        lon_init_f = float(np.linspace(-180.0, 175.0, 72)[ib_fl % 72])
        a10_init = float(a10_grid[ib_fl])

        def _fl_res(p: np.ndarray) -> np.ndarray:
            dr, lnr, a10 = math.radians(float(p[0])), math.radians(float(p[1])), float(p[2])
            sv = np.array([math.cos(dr) * math.cos(lnr), math.cos(dr) * math.sin(lnr), math.sin(dr)])
            return a10 * (np.maximum(0.0, u_mat @ sv) ** 0.75) - d10_arr

        sol_fl = solve_nls(_fl_res, np.array([dec_init, lon_init_f, a10_init]), [-30.0, -360.0, 0.0], [30.0, 360.0, 150.0])
        sub_lat_f = float(sol_fl.x[0])
        sub_lon_f = ((float(sol_fl.x[1]) + 180.0) % 360.0) - 180.0
        a10_peak = float(sol_fl.x[2])
        goes_wm2 = (a10_peak / 11500.0) ** 2
        if goes_wm2 >= 1e-4:
            g_cls = f"X{goes_wm2 / 1e-4:.1f}"
        elif goes_wm2 >= 1e-5:
            g_cls = f"M{goes_wm2 / 1e-5:.1f}"
        else:
            g_cls = f"C{max(0.1, goes_wm2 / 1e-6):.1f}"

        # Independent astronomical cross-check against J2000 sub-solar zenith at t_onset
        gmst_f, ra_sf, s_decf, *_ = j2000_solar_gmst(t_onset)
        eph_lat = math.degrees(math.asin(float(np.clip(s_decf, -1.0, 1.0))))
        eph_lon = ((math.degrees(float(ra_sf) - float(gmst_f)) + 180.0) % 360.0) - 180.0
        sun_off_km = geodesic_distance_km(sub_lat_f, sub_lon_f, eph_lat, eph_lon)

        print(json.dumps({
            "mode": "SOLAR_XRAY_FLARE_SWF",
            "stations_used": len(fl_obs),
            "flare_onset_utc": round(t_onset, 2),
            "subsolar_lat_deg": round(sub_lat_f, 2),
            "subsolar_lon_deg": round(sub_lon_f, 2),
            "ephemeris_sun_offset_km": round(sun_off_km, 1),
            "peak_10mhz_absorption_db": round(a10_peak, 2),
            "flare_decay_tau_seconds": round(float(np.median(decay_taus)) if decay_taus else 0.0, 1),
            "estimated_goes_flux_wm2": float(f"{goes_wm2:.3e}"),
            "estimated_goes_class": g_cls,
        }, indent=2))
        return

    if getattr(args, "shock_stations", None):
        specs = list(args.shock_stations)
        if len(specs) < 3:
            raise SystemExit("--shock-stations requires at least 3 station carrier tracks or IQ/URI streams")
        obs_arr: list[tuple[float, float, float]] = []
        for sp in specs:
            st = _load_uncontrolled_station(sp, default_rate_hz=float(args.rate_hz))
            if "t_track" in st:
                tk, fk = st["t_track"], st["f_track"]
            else:
                iq_sh = st["iq"]
                fs_sh = float(st["rate_hz"])
                t0_sh = float(st.get("t0", 0.0))
                blk_s = max(256, int(round(fs_sh)))
                n_sl = len(iq_sh) // blk_s
                win_sh = np.hanning(blk_s)
                f_ax = np.fft.fftshift(np.fft.fftfreq(blk_s, 1.0 / fs_sh))
                df_b = fs_sh / float(blk_s)
                tk_l, fk_l = [], []
                for si in range(n_sl):
                    sp_s = np.abs(np.fft.fftshift(np.fft.fft(iq_sh[si * blk_s : (si + 1) * blk_s] * win_sh))) ** 2
                    pk_s = int(np.argmax(sp_s))
                    dlt_s = 0.0
                    if 0 < pk_s < blk_s - 1:
                        dlt_s = parabolic_peak_offset(
                            math.log(float(sp_s[pk_s - 1]) + 1e-18),
                            math.log(float(sp_s[pk_s]) + 1e-18),
                            math.log(float(sp_s[pk_s + 1]) + 1e-18),
                        )
                    tk_l.append(t0_sh + (si + 0.5) * (blk_s / fs_sh))
                    fk_l.append(float(f_ax[pk_s]) + dlt_s * df_b)
                tk = np.array(tk_l, dtype=np.float64)
                fk = np.array(fk_l, dtype=np.float64)
            dt_s = float(np.median(np.diff(tk))) if len(tk) > 1 else 1.0
            df_det = fk - np.polyval(np.polyfit(tk - tk[0], fk, 1), tk - tk[0])
            hw = max(3, int(round(35.0 / max(0.1, dt_s))))
            u_k = np.linspace(-2.5, 2.5, 2 * hw + 1)
            kern = -u_k * np.exp(-0.5 * u_k * u_k)
            kern /= np.linalg.norm(kern)
            mf = np.abs(np.convolve(df_det, kern[::-1], mode="same"))
            i_pk = int(np.argmax(mf))
            dlt_m = 0.0
            if 0 < i_pk < len(mf) - 1 and (mf[i_pk - 1] - 2.0 * mf[i_pk] + mf[i_pk + 1]) < -1e-12:
                dlt_m = parabolic_peak_offset(mf[i_pk - 1], mf[i_pk], mf[i_pk + 1])
            obs_arr.append((st["lat"], st["lon"], float(tk[i_pk]) + dlt_m * dt_s))

        t_min = min(x[2] for x in obs_arr)
        dt_obs_sh = [x[2] - t_min for x in obs_arr]
        lat_init = float(np.mean([x[0] for x in obs_arr]))
        lon_init = float(np.mean([x[1] for x in obs_arr]))
        h_ion_km = 250.0

        def _agw_res(p: np.ndarray) -> np.ndarray:
            la_e, lo_e, dt_org, v_kms = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            res = []
            for (s_la, s_lo, _), dt_a in zip(obs_arr, dt_obs_sh):
                d_gc = geodesic_distance_km(la_e, lo_e, s_la, s_lo)
                slant_km = math.hypot(d_gc, h_ion_km)
                res.append((dt_org + slant_km / v_kms) - dt_a)
            return np.array(res, dtype=np.float64)

        best_sh = None
        for dlat_s in (-4.0, 0.0, 4.0):
            for dlon_s in (-4.0, 0.0, 4.0):
                s_h = solve_nls(
                    _agw_res,
                    np.array([np.clip(lat_init + dlat_s, -80, 80), lon_init + dlon_s, -900.0, 0.55]),
                    [-85.0, -360.0, -14400.0, 0.22],
                    [85.0, 360.0, 0.0, 1.15],
                    soft_scale=5.0,
                    max_nfev=90,
                )
                sol_sh = solve_nls(_agw_res, s_h.x, [-85.0, -360.0, -14400.0, 0.22], [85.0, 360.0, 0.0, 1.15], max_nfev=90)
                rms_s = float(np.sqrt(np.mean(sol_sh.fun ** 2)))
                if best_sh is None or rms_s < best_sh[0]:
                    best_sh = (rms_s, sol_sh.x)
        rms_agw, x_agw = best_sh
        print(json.dumps({
            "mode": "IONOSPHERIC_NWAVE_SHOCKWAVE",
            "stations_used": len(obs_arr),
            "epicenter_lat_deg": round(float(x_agw[0]), 3),
            "epicenter_lon_deg": round(((float(x_agw[1]) + 180.0) % 360.0) - 180.0, 3),
            "origin_utc": round(t_min + float(x_agw[2]), 2),
            "propagation_speed_mps": round(float(x_agw[3]) * 1000.0, 1),
            "arrival_rms_seconds": round(rms_agw, 3),
        }, indent=2))
        return

    if not getattr(args, "iq_file", None):
        raise SystemExit("blind-sense requires --flare-stations, --shock-stations, or (--iq-file <path_or_uri> --freq-mhz <MHz>)")

    iq_raw, fs, _, uri_f_mhz = load_iq_source(str(args.iq_file), default_rate_hz=float(args.rate_hz))
    f_mhz_eff = float(args.freq_mhz) if getattr(args, "freq_mhz", None) else (uri_f_mhz or 0.0)
    if f_mhz_eff <= 0.0:
        raise SystemExit("blind-sense Bragg mode requires --freq-mhz <MHz> when carrier frequency is not encoded in URI")
    f_hz = f_mhz_eff * 1e6
    iq = iq_raw.astype(np.complex128)
    iq -= np.mean(iq)

    # Decimate heavily around dominant carrier peak for sub-0.01 Hz Bragg Doppler spectroscopy
    n_tot = len(iq)
    f_grid0 = np.fft.fftshift(np.fft.fftfreq(min(n_tot, 65536), 1.0 / fs))
    sp0 = np.abs(np.fft.fftshift(np.fft.fft(iq[: len(f_grid0)]))) ** 2
    f_car = float(f_grid0[int(np.argmax(sp0))])
    t_v = np.arange(n_tot, dtype=np.float64) / fs
    bb = iq * np.exp(-2j * math.pi * f_car * t_v)
    dec_b = max(1, int(fs // 20.0))
    fs_b = fs / float(dec_b)
    nb = len(bb) // dec_b
    bb_low = bb[: nb * dec_b].reshape(nb, dec_b).mean(axis=1)
    n_pad = max(4096, 1 << int(math.ceil(math.log2(4 * len(bb_low)))))
    win_b = np.hanning(len(bb_low))
    sp_b = np.abs(np.fft.fftshift(np.fft.fft(bb_low * win_b, n=n_pad))) ** 2
    fg_b = np.fft.fftshift(np.fft.fftfreq(n_pad, 1.0 / fs_b))
    c_mask = np.abs(fg_b) <= 0.12
    c_idx = np.where(c_mask)[0]
    ic_pk = int(c_idx[int(np.argmax(sp_b[c_idx]))])
    dlt_c = parabolic_peak_offset(math.log(float(sp_b[ic_pk - 1]) + 1e-18), math.log(float(sp_b[ic_pk]) + 1e-18), math.log(float(sp_b[ic_pk + 1]) + 1e-18)) if 0 < ic_pk < n_pad - 1 else 0.0
    f_fine = float(fg_b[ic_pk]) + dlt_c * (fs_b / float(n_pad))
    fg_rel = fg_b - f_fine

    # Exact deep-water gravity-wave Bragg frequency: f_B = sqrt(g * f_RF / (pi * c))
    f_bragg = math.sqrt(9.80665 * f_hz / (math.pi * C_MPS))
    max_curr_df = 0.42 * f_bragg
    df_cands = np.linspace(-max_curr_df, max_curr_df, 241)
    df_step = float(df_cands[1] - df_cands[0])
    p_plus = np.interp(f_bragg + df_cands, fg_rel, sp_b)
    p_minus = np.interp(-f_bragg + df_cands, fg_rel, sp_b)
    score_d = np.log(p_plus + 1e-18) + np.log(p_minus + 1e-18)
    i_best = int(np.argmax(score_d))
    dlt_df = 0.0
    if 0 < i_best < len(score_d) - 1 and (score_d[i_best - 1] - 2.0 * score_d[i_best] + score_d[i_best + 1]) < -1e-12:
        dlt_df = parabolic_peak_offset(score_d[i_best - 1], score_d[i_best], score_d[i_best + 1])
    df_curr = float(df_cands[i_best]) + dlt_df * df_step
    v_curr_mps = (C_MPS * df_curr) / (2.0 * f_hz)
    pk_p = float(np.interp(f_bragg + df_curr, fg_rel, sp_b))
    pk_m = float(np.interp(-f_bragg + df_curr, fg_rel, sp_b))
    wind_ratio_db = 10.0 * math.log10((pk_p + 1e-18) / (pk_m + 1e-18))

    # Barrick second-order continuum-to-first-order ratio for significant wave height Hs
    m_2nd = ((np.abs(fg_rel - df_curr) >= 1.25 * f_bragg) & (np.abs(fg_rel - df_curr) <= 1.75 * f_bragg))
    e_2nd = float(np.mean(sp_b[m_2nd])) if np.any(m_2nd) else 0.0
    r_21 = e_2nd / max(1e-18, 0.5 * (pk_p + pk_m))
    k0 = 2.0 * math.pi * f_hz / C_MPS
    hs_m = min(15.0, math.sqrt(max(0.0, r_21)) / max(1e-6, 0.45 * k0))

    print(json.dumps({
        "mode": "HF_BRAGG_OCEAN_SCATTER",
        "carrier_mhz": round(f_hz / 1e6, 4),
        "theoretical_bragg_hz": round(f_bragg, 4),
        "measured_current_shift_hz": round(df_curr, 4),
        "radial_ocean_current_mps": round(v_curr_mps, 3),
        "approaching_to_receding_db": round(wind_ratio_db, 2),
        "estimated_wave_height_m": round(hs_m, 2),
    }, indent=2))


def wgs84_surface_grid_ecef(lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Vectorized (len(lats)*len(lons), 3) WGS84 surface ECEF grid in meters."""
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
    """Sub-sample HBT power-envelope delay (t_target - t_ref in seconds) and MAD-robust z-score."""
    cc = np.fft.irfft(np.conj(f_ref_rfft) * f_target_rfft, n=n_fft) / float(n_len)
    win = np.concatenate([cc[n_fft - max_lag_samp :], cc[: max_lag_samp + 1]])
    lags = np.arange(-max_lag_samp, max_lag_samp + 1, dtype=np.float64)
    pk = int(np.argmax(win))
    med_w = float(np.median(win))
    mad_w = float(np.median(np.abs(win - med_w))) * 1.4826 + 1e-9
    snr_z = (float(win[pk]) - med_w) / mad_w
    dlt = 0.0
    if 0 < pk < len(win) - 1 and (win[pk - 1] - 2.0 * win[pk] + win[pk + 1]) < -1e-12:
        dlt = parabolic_peak_offset(win[pk - 1], win[pk], win[pk + 1])
    return float(lags[pk] + dlt) / fs_hz, snr_z


def cmd_blind_slam(args: argparse.Namespace) -> None:
    """Location-blind parasitic assimilation & joint zero-bit radio SLAM across anonymous, clock-skewed receivers."""
    node_paths = list(args.nodes)
    if len(node_paths) < 4:
        raise SystemExit("blind-slam requires at least 4 anonymous station JSON files for joint receiver-emitter bundle adjustment")

    # Stage 1: Autonomous per-node sky cold-start (deduce coarse station (lat, lon) + posterior 1-sigma from sky alone)
    nodes_raw = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in node_paths]
    sky_seeds: list[tuple[float, float]] = []
    sky_sigs: list[tuple[float, float]] = []
    for p_str, nd_obj in zip(node_paths, nodes_raw):
        has_leo = bool(nd_obj.get("leo_arc") or nd_obj.get("bursts") or nd_obj.get("pass_files"))
        b_cs = io.StringIO()
        with contextlib.redirect_stdout(b_cs):
            cmd_blind_coldstart(argparse.Namespace(
                survey_json=p_str,
                passes=list(nd_obj.get("pass_files", [])),
                no_satellites=(not has_leo),
                no_pilot=True,
                natural_only=bool(getattr(args, "natural_only", False)),
            ))
        cs_sol = json.loads(b_cs.getvalue())
        sky_seeds.append((float(cs_sol["map_lat_deg"]), float(cs_sol["map_lon_deg"])))
        u_sig = cs_sol.get("uncertainty_1sigma_deg") or [3.5, 4.5]
        sky_sigs.append((float(np.clip(u_sig[0], 0.35, 6.0)), float(np.clip(u_sig[1], 0.50, 8.0))))

    # Stage 2: Extract unlocked HBT cross-correlation arrival-time differences from envelopes or raw IQ/WAV/URIs
    n_nodes = len(nodes_raw)
    ev_lists = [nd["events"] for nd in nodes_raw]
    n_events = min(len(ev) for ev in ev_lists)
    if n_events < 4:
        raise SystemExit("blind-slam requires at least 4 shared transient events across the anonymous nodes")

    def _event_envelope(ev_item: dict, target_fs: float | None = None) -> tuple[np.ndarray, float, float]:
        if "envelope" in ev_item:
            fs_e = float(ev_item.get("rate_hz", 20_000.0))
            env_e = np.asarray(ev_item["envelope"], dtype=np.float64)
            t0_e = float(ev_item.get("t0_raw", 0.0))
        else:
            src_e = str(ev_item.get("iq_file") or ev_item.get("uri") or "")
            iq_e, fs_raw, t0_f, _ = load_iq_source(src_e, default_rate_hz=float(ev_item.get("rate_hz", 48_000.0)))
            t0_e = float(ev_item.get("t0_raw", t0_f))
            dec = max(1, int(round(fs_raw / (target_fs or min(fs_raw, 24_000.0)))))
            fs_e = fs_raw / float(dec)
            n_d = len(iq_e) // dec
            env_e = (np.abs(iq_e[: n_d * dec]) ** 2).reshape(n_d, dec).mean(axis=1).astype(np.float64)
        env_e = (env_e - float(np.mean(env_e))) / (float(np.std(env_e)) + 1e-12)
        return env_e, fs_e, t0_e

    dt_meas = np.zeros((n_nodes, n_events), dtype=np.float64)
    t_events = np.zeros(n_events, dtype=np.float64)
    min_snr_slam = 1e9
    for m in range(n_events):
        e0, fs_m, t0_0 = _event_envelope(ev_lists[0][m])
        t_events[m] = t0_0
        n_len = len(e0)
        n_fft = 1 << int(math.ceil(math.log2(2 * n_len)))
        f0 = np.fft.rfft(e0, n=n_fft)
        half_w = n_len // 2 - 2
        for k in range(1, n_nodes):
            ek, _, t0_k = _event_envelope(ev_lists[k][m], target_fs=fs_m)
            ek = ek[:n_len]
            if len(ek) < n_len:
                ek = np.pad(ek, (0, n_len - len(ek)))
            lag_s, snr_z = hbt_cross_correlate_delay(f0, np.fft.rfft(ek, n=n_fft), n_len, n_fft, half_w, fs_m)
            min_snr_slam = min(min_snr_slam, snr_z)
            dt_meas[k, m] = (t0_k - t0_0) + lag_s

    span_ev_s = float(np.max(t_events) - np.min(t_events))
    solve_clk_drift = bool(n_events >= 6 and span_ev_s >= 120.0)
    t_ev_centered = t_events - float(np.mean(t_events))
    t_ev_norm = t_ev_centered / max(1.0, float(np.sqrt(np.sum(t_ev_centered ** 2))))

    def _project_clock_nuisance(raw_diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clk_0 = np.mean(raw_diff, axis=1, keepdims=True)
        resid = raw_diff - clk_0
        if solve_clk_drift:
            # Closed-form linear clock-drift slope projection along orthonormalized t_ev_norm
            slp = resid @ t_ev_norm  # (K,)
            resid = resid - slp[:, None] * t_ev_norm[None, :]
            drift_s_per_s = slp / max(1.0, float(np.sqrt(np.sum(t_ev_centered ** 2))))
        else:
            drift_s_per_s = np.zeros(n_nodes, dtype=np.float64)
        clk_0[0, 0] = 0.0
        drift_s_per_s[0] = 0.0
        return resid, clk_0[:, 0], drift_s_per_s

    anchor_idx = int(args.anchor_node) if getattr(args, "anchor_node", None) is not None else -1
    anchor_ll = (float(args.anchor_lat), float(args.anchor_lon)) if (anchor_idx >= 0 and args.anchor_lat is not None and args.anchor_lon is not None) else None
    allow_3d = bool(getattr(args, "allow_3d_emitters", False)) or any(bool(nd.get("allow_3d_emitters", False)) for nd in nodes_raw)

    # Centroid-debiased alternating clock-and-emitter initialization on the sky-seeded constellation
    seed_nodes_ll = [anchor_ll if (k == anchor_idx and anchor_ll is not None) else sky_seeds[k] for k in range(n_nodes)]
    r_seed = np.array([wgs84_ecef(la, lo) for la, lo in seed_nodes_ll], dtype=np.float64)
    lat_c0 = float(np.mean([la for la, _ in seed_nodes_ll]))
    lon_c0 = float(np.mean([lo for _, lo in seed_nodes_ll]))
    g_lats = np.linspace(max(-78.0, lat_c0 - 34.0), min(78.0, lat_c0 + 34.0), 59)
    g_lons = np.linspace(lon_c0 - 50.0, lon_c0 + 50.0, 89)
    gpts = wgs84_surface_grid_ecef(g_lats, g_lons)
    d_grid_st = np.linalg.norm(r_seed[:, None, :] - gpts[None, :, :], axis=2) / C_MPS
    dd_grid = d_grid_st - d_grid_st[0:1, :]
    r_center_surf = wgs84_ecef(lat_c0, lon_c0)
    geom_center = (np.linalg.norm(r_seed - r_center_surf[None, :], axis=1) - float(np.linalg.norm(r_seed[0] - r_center_surf))) / C_MPS
    _, c_v0, d_v0 = _project_clock_nuisance(dt_meas - geom_center[:, None])
    clk_cur = c_v0[:, None]
    drift_cur = d_v0[:, None]
    ev_seeds: list[tuple[float, float]] = [(lat_c0, lon_c0)] * n_events
    for _ in range(6):
        dt_deb = dt_meas - clk_cur - drift_cur * t_ev_centered[None, :]
        ev_seeds = [
            (float(g_lats[ib // len(g_lons)]), float(g_lons[ib % len(g_lons)]))
            for m in range(n_events)
            for ib in [int(np.argmin(np.sum((dd_grid[1:] - dt_deb[1:, m : m + 1]) ** 2, axis=0)))]
        ]
        r_ev_c = np.array([wgs84_ecef(la, lo) for la, lo in ev_seeds], dtype=np.float64)
        d_c = np.linalg.norm(r_seed[:, None, :] - r_ev_c[None, :, :], axis=2) / C_MPS
        _, c_v, d_v = _project_clock_nuisance(dt_meas - (d_c - d_c[0:1, :]))
        clk_cur = c_v[:, None]
        drift_cur = d_v[:, None]

    # Stage 3: Two-stage Huber-IRLS -> L2 joint nonlinear bundle adjustment over K stations + M emitters
    ev_stride = 3 if allow_3d else 2
    x0_slam: list[float] = []
    lo_slam: list[float] = []
    hi_slam: list[float] = []
    for la_s, lo_s in seed_nodes_ll:
        x0_slam.extend([la_s, lo_s])
        lo_slam.extend([max(-84.0, la_s - 12.0), lo_s - 18.0])
        hi_slam.extend([min(84.0, la_s + 12.0), lo_s + 18.0])
    for la_e, lo_e in ev_seeds:
        if allow_3d:
            x0_slam.extend([la_e, lo_e, 1.5])
            lo_slam.extend([-84.0, lon_c0 - 65.0, -2.0])
            hi_slam.extend([84.0, lon_c0 + 65.0, 4.6])
        else:
            x0_slam.extend([la_e, lo_e])
            lo_slam.extend([-84.0, lon_c0 - 65.0])
            hi_slam.extend([84.0, lon_c0 + 65.0])

    def _decode_emitters(x: np.ndarray) -> np.ndarray:
        base_e = 2 * n_nodes
        if allow_3d:
            return np.array(
                [wgs84_ecef(float(x[base_e + 3 * m]), float(x[base_e + 3 * m + 1]), (10.0 ** float(x[base_e + 3 * m + 2])) * 1000.0) for m in range(n_events)],
                dtype=np.float64,
            )
        return np.array([wgs84_ecef(float(x[base_e + 2 * m]), float(x[base_e + 2 * m + 1])) for m in range(n_events)], dtype=np.float64)

    def _slam_res(x: np.ndarray) -> np.ndarray:
        r_nodes = np.array([wgs84_ecef(float(x[2 * k]), float(x[2 * k + 1])) for k in range(n_nodes)], dtype=np.float64)
        r_evs = _decode_emitters(x)
        d_km = np.linalg.norm(r_nodes[:, None, :] - r_evs[None, :, :], axis=2) / C_MPS
        resid_mat, _, _ = _project_clock_nuisance(dt_meas - (d_km - d_km[0:1, :]))
        tdoa_res = resid_mat[1:].ravel() / 3.0e-6
        sky_res = []
        for k, ((la_sk, lo_sk), (sig_la, sig_lo)) in enumerate(zip(sky_seeds, sky_sigs)):
            if k == anchor_idx and anchor_ll is not None:
                sky_res.extend([(float(x[2 * k]) - anchor_ll[0]) / 0.001, (float(x[2 * k + 1]) - anchor_ll[1]) / 0.001])
            else:
                sky_res.extend([(float(x[2 * k]) - la_sk) / max(2.5, 1.5 * sig_la), (float(x[2 * k + 1]) - lo_sk) / max(3.5, 1.5 * sig_lo)])
        return np.concatenate([tdoa_res, np.array(sky_res, dtype=np.float64)])

    sol_huber = solve_nls(_slam_res, np.array(x0_slam), lo_slam, hi_slam, soft_scale=3.0, max_nfev=220)
    sol_sl = solve_nls(_slam_res, sol_huber.x, lo_slam, hi_slam, soft_scale=0.0, max_nfev=250)
    xf = sol_sl.x
    r_nodes_f = np.array([wgs84_ecef(float(xf[2 * k]), float(xf[2 * k + 1])) for k in range(n_nodes)], dtype=np.float64)
    r_evs_f = _decode_emitters(xf)
    d_km_f = np.linalg.norm(r_nodes_f[:, None, :] - r_evs_f[None, :, :], axis=2) / C_MPS
    resid_f, clk_skews, clk_drifts = _project_clock_nuisance(dt_meas - (d_km_f - d_km_f[0:1, :]))
    tdoa_rms_us = float(np.sqrt(np.mean(resid_f[1:] ** 2))) * 1e6

    # Gauss-Newton Cramér-Rao horizontal position 1-sigma (km) per station from Jacobian covariance
    n_tdoa_eq = (n_nodes - 1) * n_events
    dof_sl = max(1, len(sol_sl.fun) - len(xf))
    s2_sl = max(0.25, float(np.sum(sol_sl.fun[:n_tdoa_eq] ** 2)) / max(1, n_tdoa_eq - (2 * n_nodes + ev_stride * n_events - 3)))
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
    print(json.dumps({
        "mode": "PARASITIC_ZERO_COORDINATE_RADIO_SLAM",
        "nodes_assimilated": n_nodes,
        "events_fused": n_events,
        "min_coincidence_sigma": round(float(min_snr_slam if min_snr_slam < 1e8 else 0.0), 2),
        "clock_drift_projected": solve_clk_drift,
        "post_slam_tdoa_rms_us": round(tdoa_rms_us, 2),
        "assimilated_stations": assimilated,
        "reconstructed_emitters": emitters,
    }, indent=2))


def cmd_blind_cosmography(args: argparse.Namespace) -> None:
    """Tabula Rasa planetary & stellar reconstruction using ONLY universal physical constants (C_MPS, HI_REST_HZ).
    Zero Earth or Solar System constants (radius, mass, spin, tilt, year, AU) are referenced anywhere in this solver.
    """
    c_light = C_MPS
    nu_hi = HI_REST_HZ
    archive = json.loads(pathlib.Path(args.archive_json).read_text(encoding="utf-8"))

    def _fit_fundamental_period(ts_v: np.ndarray, ys_v: np.ndarray, p_lo: float, p_hi: float) -> float:
        t0_v = ts_v - ts_v[0]
        yc_v = ys_v - float(np.mean(ys_v))
        yy_tot = float(np.sum(yc_v * yc_v))
        om_grid = np.linspace(2.0 * math.pi / p_hi, 2.0 * math.pi / p_lo, 8000)
        best_ss = 1e30
        best_om = float(om_grid[0])
        eye4 = 1e-8 * np.eye(4, dtype=np.float64)[None, :, :]
        # Fully vectorized 2-harmonic normal-equation Lomb-Scargle scan in batches of 400 frequencies
        for i0 in range(0, len(om_grid), 400):
            oms = om_grid[i0 : i0 + 400]
            ph = t0_v[:, None] * oms[None, :]
            xm = np.stack(
                [np.cos(ph), np.sin(ph), np.cos(2.0 * ph), np.sin(2.0 * ph)],
                axis=2,
            )  # (N, B, 4)
            xtx = np.einsum("nbi,nbj->bij", xm, xm) + eye4
            xty = np.einsum("nbi,n->bi", xm, yc_v)
            b_batch = np.linalg.solve(xtx, xty[:, :, None])[:, :, 0]
            ss_batch = yy_tot - np.sum(b_batch * xty, axis=1)
            jb = int(np.argmin(ss_batch))
            if float(ss_batch[jb]) < best_ss:
                best_ss = float(ss_batch[jb])
                best_om = float(oms[jb])
        xm0 = np.column_stack([
            np.cos(best_om * t0_v), np.sin(best_om * t0_v),
            np.cos(2.0 * best_om * t0_v), np.sin(2.0 * best_om * t0_v),
            np.ones_like(t0_v),
        ])
        b0 = np.linalg.lstsq(xm0, ys_v, rcond=None)[0]

        def _harm_res(p: np.ndarray) -> np.ndarray:
            w = float(p[0])
            pred = (
                p[1] * np.cos(w * t0_v) + p[2] * np.sin(w * t0_v)
                + p[3] * np.cos(2.0 * w * t0_v) + p[4] * np.sin(2.0 * w * t0_v) + p[5]
            )
            return pred - ys_v

        sol_w = solve_nls(
            _harm_res,
            np.array([best_om, *b0]),
            [best_om * 0.96, *([-1e6] * 5)],
            [best_om * 1.04, *([+1e6] * 5)],
            max_nfev=150,
        )
        return 2.0 * math.pi / float(sol_w.x[0])

    # 1) Measure sidereal spin period P_sid, solar day P_sol, spin sense (prograde vs retrograde), and orbital period P_orbit
    gal_s = archive["galactic_series"]
    sol_s = archive["solar_series"]
    p_sid_s = _fit_fundamental_period(
        np.array([float(x["t"]) for x in gal_s], dtype=np.float64),
        np.array([float(x["flux"]) for x in gal_s], dtype=np.float64),
        7200.0,
        360000.0,
    )
    p_sol_s = _fit_fundamental_period(
        np.array([float(x["t"]) for x in sol_s], dtype=np.float64),
        np.array([float(x["val"]) for x in sol_s], dtype=np.float64),
        7200.0,
        360000.0,
    )
    omega_planet = 2.0 * math.pi / p_sid_s
    spin_sign = +1.0 if p_sol_s >= p_sid_s else -1.0
    p_orbit_s = (p_sol_s * p_sid_s) / max(1e-6, abs(p_sol_s - p_sid_s))
    omega_orbit = spin_sign * (2.0 * math.pi / p_orbit_s)

    # 2) Reconstruct planetary radius R_p, mass GM_p, surface gravity g_p, Clairaut flattening, J2, J3, and latitude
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
            [float(tk_a[0]) - 60.0, 100.0, 5.0, -200000.0],
            [float(tk_a[-1]) + 60.0, 25000.0, 600.0, 200000.0],
            max_nfev=80,
        )
        parsed_p.append((tk_a, fk_a, float(s_tca.x[0])))

    dt_01 = max(600.0, parsed_p[1][2] - parsed_p[0][2]) if len(parsed_p) >= 2 else 5400.0
    vmax_mps = 0.55 * c_light * max(float(np.max(fk) - np.min(fk)) for _, fk, _ in parsed_p) / f_nom_p

    def _alien_doppler_o1(
        t_v: np.ndarray,
        om_u: float,
        rp_Mm: float,
        eta: float,
        inc_d: float,
        lat_d: float,
        j2_1e3: float,
        j3_1e6: float,
        raan0: float,
        u0: float,
    ) -> np.ndarray:
        rp_m = rp_Mm * 1.0e6
        a_m = rp_m / eta
        inc_r = math.radians(inc_d)
        ci, si = math.cos(inc_r), math.sin(inc_r)
        j2_v = j2_1e3 * 1.0e-3
        j3_v = j3_1e6 * 1.0e-6
        gam = 0.5 * j2_v * (eta * eta)
        n_m = om_u / max(0.5, 1.0 + 3.0 * gam * (4.0 * ci * ci - 1.0))
        rdot_om = -3.0 * gam * n_m * ci
        r_orb = a_m * (1.0 - 0.5 * gam * (3.0 * si * si - 2.0))
        ef = float(np.clip(-(j3_v / (2.0 * max(1e-5, j2_v))) * eta * si, -0.02, 0.02)) if j2_v > 1e-5 else 0.0
        rn = raan0 + rdot_om * t_v
        u = u0 + om_u * t_v
        cu, su = np.cos(u), np.sin(u)
        co, so = np.cos(rn), np.sin(rn)
        er_x, er_y, er_z = co * cu - so * su * ci, so * cu + co * su * ci, su * si
        et_x, et_y, et_z = -co * su - so * cu * ci, -so * su + co * cu * ci, cu * si
        r_ef = r_orb * (1.0 - ef * su)
        vr_ef = -r_orb * om_u * ef * cu
        vt_ef = r_orb * om_u * (1.0 + ef * su)
        xs, ys, zs = r_ef * er_x, r_ef * er_y, r_ef * er_z
        vxs = vr_ef * er_x + vt_ef * et_x - rdot_om * ys
        vys = vr_ef * er_y + vt_ef * et_y + rdot_om * xs
        vzs = vr_ef * er_z + vt_ef * et_z

        # Self-consistent Clairaut hydrostatic oblate planet surface: f_p = 1.5*J2 + 0.5*(Omega_p^2 * R_p^3 / GM_p)
        q_rot = ((omega_planet / max(1e-6, n_m)) ** 2) * (eta ** 3)
        f_hyd = float(np.clip(1.5 * j2_v + 0.5 * q_rot, 0.0, 0.20))
        e2_hyd = f_hyd * (2.0 - f_hyd)
        lr = math.radians(lat_d)
        n_curv = rp_m / math.sqrt(max(0.2, 1.0 - e2_hyd * (math.sin(lr) ** 2)))
        r_xy = n_curv * math.cos(lr)
        r_z = n_curv * (1.0 - e2_hyd) * math.sin(lr)
        th = omega_planet * t_v
        ct, st = np.cos(th), np.sin(th)
        xo, yo, zo = r_xy * ct, r_xy * st, np.full_like(t_v, r_z)
        vxo, vyo = -r_xy * omega_planet * st, r_xy * omega_planet * ct
        dx, dy, dz = xs - xo, ys - yo, zs - zo
        dvx, dvy, dvz = vxs - vxo, vys - vyo, vzs
        rho = np.sqrt(dx * dx + dy * dy + dz * dz) + 1.0
        rdot = (dx * dvx + dy * dvy + dz * dvz) / rho
        return f_nom_p * (1.0 - rdot / c_light)

    t_tca_0 = parsed_p[0][2]
    dt_span_orb = max(1000.0, parsed_p[-1][2] - parsed_p[0][2])
    best_planet = None
    lat_s0 = 35.0
    for inc_s0 in (78.0, 102.0):
        lr0, ir0 = math.radians(lat_s0), math.radians(inc_s0)
        lam0 = math.asin(float(np.clip(math.tan(lr0) / math.tan(ir0), -0.94, 0.94)))
        u_tca0 = math.atan2(math.cos(lr0) * math.cos(ir0) * math.sin(lam0) + math.sin(lr0) * math.sin(ir0), math.cos(lr0) * math.cos(lam0))
        for br0 in (0, 1):
            rc0 = -lam0 if br0 == 0 else math.pi + lam0
            u_leg = u_tca0 if br0 == 0 else math.pi - u_tca0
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
                        strob_err = min(
                            abs(u_end - u_leg),
                            2.0 * math.pi - abs(u_end - u_leg),
                            abs(u_end - u_opp),
                            2.0 * math.pi - abs(u_end - u_opp),
                        )
                        if strob_err > 0.42:
                            continue
                    om_set.add(round(om_c, 7))

            for om_l in sorted(om_set) or [0.0011]:
                rp_Mm0 = float(np.clip((vmax_mps / om_l) / 1.0e6, 1.2, 22.0))
                us_i = u_leg - om_l * t_tca_0

                def _full_orb_res(p: np.ndarray) -> np.ndarray:
                    om_v = om_l + float(p[0]) / dt_span_orb
                    out_f = []
                    for tk, fk, _ in parsed_p:
                        fp = _alien_doppler_o1(tk, om_v, float(p[1]), float(p[2]), float(p[3]) * 50.0, float(p[4]) * 50.0, float(p[5]), float(p[6]), float(p[7]), float(p[8]))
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
    rp_fit_km = float(xp[1]) * 1000.0
    eta_fit = float(xp[2])
    inc_fit_deg = float(xp[3]) * 50.0
    lat_fit_deg = float(xp[4]) * 50.0
    j2_fit = float(xp[5]) * 1.0e-3
    j3_fit = float(xp[6]) * 1.0e-6
    rp_m_fit = rp_fit_km * 1000.0
    a_m_fit = rp_m_fit / eta_fit
    ci_fit = math.cos(math.radians(inc_fit_deg))
    gam_fit = 0.5 * j2_fit * (eta_fit ** 2)
    n_m_fit = om_u_fit / (1.0 + 3.0 * gam_fit * (4.0 * ci_fit * ci_fit - 1.0))
    gm_planet = (n_m_fit ** 2) * (a_m_fit ** 3)
    g_surf = gm_planet / (rp_m_fit ** 2)

    # Universal Clairaut & Darwin-Radau interior structure invariants (zero planet-specific constants)
    q_rot_fit = ((omega_planet ** 2) * (rp_m_fit ** 3)) / max(1.0, gm_planet)
    f_hyd_fit = 1.5 * j2_fit + 0.5 * q_rot_fit
    love_k2 = (3.0 * j2_fit) / max(1e-9, q_rot_fit)
    radau_arg = (2.5 * q_rot_fit) / max(1e-9, f_hyd_fit) - 1.0
    c_mr2 = (2.0 / 3.0) * (1.0 - 0.4 * math.sqrt(max(0.0, radau_arg)))

    # 3) Reconstruct axial obliquity, orbital speed, eccentricity, star distance, and stellar mass GM_star from 21 cm HI
    hi_eps = archive["hi_21cm_epochs"]
    t_hi = np.array([float(e["t"]) for e in hi_eps], dtype=np.float64)
    f_hi = np.array([float(e["f_hi_hz"]) for e in hi_eps], dtype=np.float64)
    v_los = -c_light * (f_hi - nu_hi) / nu_hi
    lr_f = math.radians(lat_fit_deg)
    th_sid = (omega_planet * (t_hi - t0_orb)) % (2.0 * math.pi)
    ux = math.cos(lr_f) * np.cos(th_sid)
    uy = math.cos(lr_f) * np.sin(th_sid)
    uz = np.full_like(th_sid, math.sin(lr_f))
    ph_orb = omega_orbit * (t_hi - t0_orb)
    co_o, si_o = np.cos(ph_orb), np.sin(ph_orb)

    sid_cols = [np.ones_like(th_sid)]
    for k_h in range(1, 5):
        sid_cols.append(np.cos(k_h * th_sid))
        sid_cols.append(np.sin(k_h * th_sid))
    orb_cols_1 = [-ux * co_o, -uy * co_o, -uz * co_o, -ux * si_o, -uy * si_o, -uz * si_o]
    a_mat_1 = np.column_stack([*orb_cols_1, *sid_cols])
    sol_hi_1 = np.linalg.lstsq(a_mat_1, v_los, rcond=None)[0]
    c_vec = sol_hi_1[0:3]
    s_vec = sol_hi_1[3:6]
    if len(t_hi) >= 36:
        # 2-DOF Poincaré eccentricity vector (h, k) = (e cos varpi, e sin varpi) in the fundamental orbital plane
        co_2, si_2 = np.cos(2.0 * ph_orb), np.sin(2.0 * ph_orb)
        u_mat = np.column_stack([ux, uy, uz])
        col_h = -(u_mat @ c_vec) * co_2 - (u_mat @ s_vec) * si_2
        col_k = (u_mat @ s_vec) * co_2 - (u_mat @ c_vec) * si_2
        a_mat_full = np.column_stack([*orb_cols_1, col_h, col_k, *sid_cols])
        sol_hi_f = np.linalg.lstsq(a_mat_full, v_los, rcond=None)[0]
        c_vec = sol_hi_f[0:3]
        s_vec = sol_hi_f[3:6]
        ecc_orb = min(0.85, math.hypot(float(sol_hi_f[6]), float(sol_hi_f[7])))
    else:
        ecc_orb = 0.0
    v_orb_mps = math.sqrt(0.5 * (float(np.sum(c_vec ** 2)) + float(np.sum(s_vec ** 2))))
    a_star_m = (v_orb_mps * p_orbit_s) / (2.0 * math.pi)
    gm_star = (v_orb_mps ** 2) * a_star_m
    n_ecl = np.cross(c_vec, s_vec)
    n_ecl_norm = max(1e-9, float(np.linalg.norm(n_ecl)))
    obliquity_deg = math.degrees(math.acos(min(1.0, abs(float(n_ecl[2])) / n_ecl_norm)))

    print(json.dumps({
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
    }, indent=2))


def cmd_blind_tectonic(args: argparse.Namespace) -> None:
    """Strip global spherical Chapman solar weather across K >= 6 stations to isolate localized crustal/volcanic F2 anomalies."""
    st_specs = list(getattr(args, "stations", None) or [])
    if getattr(args, "stations_file", None):
        st_specs.extend(
            ln.strip()
            for ln in pathlib.Path(args.stations_file).read_text(encoding="utf-8-sig").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )
    if len(st_specs) < 6:
        raise SystemExit("blind-tectonic requires at least 6 stations to separate localized crustal anomalies from global solar storms")

    st_meta = []
    epoch_map: dict[int, list[tuple[int, float]]] = {}
    for idx_k, sp in enumerate(st_specs):
        parts = sp.split(",", 2)
        sla, slo, p_js = float(parts[0]), float(parts[1]), pathlib.Path(parts[2])
        st_meta.append((sla, slo))
        d_j = json.loads(p_js.read_text(encoding="utf-8"))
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

    # Strip global Chapman solar-flux scale s_global(t) at each epoch via vectorized 1D station integration + MAD/median regression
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
        s_est = float(np.median((m_meas[valid_s] - 9.5) / denom[valid_s])) if np.any(valid_s) else 1.0
        s_est = float(np.clip(s_est, 0.5, 2.2))
        s_globals.append(s_est)
        r_vec = m_meas - (9.5 + s_est * denom)

        # Veto isolated single-station hardware glitches that have zero support on neighbors within 900 km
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

    # Vectorized Dobrovolsky spatial kernel scan across (49 x 61) grid + continuous nonlinear refinement
    g_lats = np.linspace(float(np.min(lats_st)) - 3.0, float(np.max(lats_st)) + 3.0, 49)
    g_lons = np.linspace(float(np.min(lons_st)) - 4.0, float(np.max(lons_st)) + 4.0, 61)
    gla_f = np.repeat(g_lats, len(g_lons))
    glo_f = np.tile(g_lons, len(g_lats))
    d_grid = geodesic_distance_km(lats_st[:, None], lons_st[:, None], gla_f[None, :], glo_f[None, :])  # (K, 2989)

    best_anom = (0.0, 0.0, 0.0, 350.0, 0.0, 0)
    for r_scale in (200.0, 300.0, 450.0, 650.0):
        near_mask = d_grid <= 1.8 * r_scale  # (K, G)
        near_cnt = np.sum(near_mask, axis=0)
        far_mask = d_grid > 2.2 * r_scale
        far_cnt = np.sum(far_mask, axis=0)
        w_mat = np.exp(-0.5 * ((d_grid / r_scale) ** 2))
        w_norm2 = np.sum(w_mat * w_mat, axis=0)
        amp_vec = (mean_res @ w_mat) / np.maximum(1e-9, w_norm2)
        for g_i in np.where((near_cnt >= 3) & (w_norm2 >= 1e-6))[0]:
            fm = far_mask[:, g_i]
            bg_sig = max(sem_floor, float(np.std(mean_res[fm])) if int(far_cnt[g_i]) >= 3 else sem_floor)
            amp_muf = float(amp_vec[g_i])
            z_sig = abs(float(mean_res @ w_mat[:, g_i])) / (bg_sig * math.sqrt(float(w_norm2[g_i])))
            nm = near_mask[:, g_i]
            same_sgn = int(np.sum(nm & (np.sign(mean_res) == np.sign(amp_muf)) & (np.abs(mean_res) >= 2.0 * bg_sig)))
            if same_sgn >= 3 and z_sig > best_anom[0]:
                best_anom = (z_sig, float(gla_f[g_i]), float(glo_f[g_i]), r_scale, amp_muf, same_sgn)

    z_best, la_b, lo_b, sc_b, amp_b, n_coinc = best_anom
    trend_mhz_hr = 0.0
    if z_best >= 4.0 and n_coinc >= 3:
        # Continuous refinement of (lat, lon, r_scale_km, amplitude_mhz) on the station residual field
        sol_an = solve_nls(
            lambda p: float(p[3]) * np.exp(-0.5 * ((geodesic_distance_km(float(p[0]), float(p[1]), lats_st, lons_st) / float(p[2])) ** 2)) - mean_res,
            np.array([la_b, lo_b, sc_b, amp_b]),
            [la_b - 2.5, lo_b - 3.5, 120.0, -25.0],
            [la_b + 2.5, lo_b + 3.5, 950.0, +25.0],
            max_nfev=80,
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

    print(json.dumps({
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
    }, indent=2))


def cmd_blind_sprites(args: argparse.Namespace) -> None:
    """Locate oceanic Gigantic Jets, Red Sprites, and TGF megabolts via Early/Fast sub-ms scatter + sferic TDOA."""
    p_specs = list(args.paths)
    if len(p_specs) < 3:
        raise SystemExit("blind-sprites requires at least 3 transoceanic path specs 'tx_lat,tx_lon,rx_lat,rx_lon,path_or_uri'")

    path_obs = []
    recomb_taus = []
    peak_steps = []
    def_fs = float(getattr(args, "rate_hz", 48_000))
    for sp in p_specs:
        parts = sp.split(",", 4)
        tla, tlo, rla, rlo, src_sp = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), parts[4].strip()
        if (not src_sp.startswith(("kiwi://", "spyserver://", "http://", "https://"))) and pathlib.Path(src_sp).suffix.lower() == ".json":
            d_s = json.loads(pathlib.Path(src_sp).read_text(encoding="utf-8"))
            t0 = float(d_s["t0_utc"])
            fs = float(d_s["rate_hz"])
            sferic_env = np.asarray(d_s["sferic_envelope"], dtype=np.float64)
            sky_amp_db = np.asarray(d_s["skywave_db"], dtype=np.float64)
            fs_sk = float(d_s.get("skywave_rate_hz", 20.0))
        else:
            iq_sp, fs, t0, _ = load_iq_source(src_sp, default_rate_hz=def_fs)
            # Extract narrowband skywave carrier amplitude at ~20 Hz AND wideband carrier-notched sferic impulse envelope
            n_tot = len(iq_sp)
            fg_sp = np.fft.fftfreq(n_tot, 1.0 / fs)
            X_sp = np.fft.fft(iq_sp.astype(np.complex128))
            f_car_s = float(fg_sp[int(np.argmax(np.abs(X_sp) ** 2))])
            tv_s = np.arange(n_tot, dtype=np.float64) / fs
            bb_s = iq_sp * np.exp(-2j * math.pi * f_car_s * tv_s)
            dec_sk = max(1, int(round(fs / 20.0)))
            fs_sk = fs / float(dec_sk)
            n_sk_b = n_tot // dec_sk
            sky_lin = np.abs(bb_s[: n_sk_b * dec_sk].reshape(n_sk_b, dec_sk).mean(axis=1)) ** 2
            sky_amp_db = 10.0 * np.log10(sky_lin + 1e-18)
            X_notch = X_sp.copy()
            X_notch[np.abs(fg_sp - f_car_s) <= 180.0] = 0.0
            sferic_env = np.abs(np.fft.ifft(X_notch)) ** 2

        pk_sf = int(np.argmax(sferic_env))
        dlt_sf = 0.0
        if 0 < pk_sf < len(sferic_env) - 1 and (sferic_env[pk_sf - 1] - 2.0 * sferic_env[pk_sf] + sferic_env[pk_sf + 1]) < -1e-12:
            dlt_sf = parabolic_peak_offset(sferic_env[pk_sf - 1], sferic_env[pk_sf], sferic_env[pk_sf + 1])
        t_sf = t0 + (pk_sf + dlt_sf) / fs

        n_sk = len(sky_amp_db)
        base_db = float(np.median(sky_amp_db[: max(4, n_sk // 5)]))
        dev_db = sky_amp_db[max(4, n_sk // 5) :] - base_db
        step_pk = float(np.max(np.abs(dev_db)))
        hit_ef = step_pk >= 1.2
        if hit_ef:
            peak_steps.append(step_pk)
            i_st = int(np.argmax(np.abs(dev_db)))
            tail = np.abs(dev_db[i_st:])
            if len(tail) >= 6:
                t_tail = np.arange(len(tail), dtype=np.float64) / fs_sk
                s_rec = solve_nls(
                    lambda q: q[0] * np.exp(-t_tail / q[1]) - tail,
                    np.array([step_pk, 12.0]),
                    [0.2, 0.5],
                    [40.0, 300.0],
                    max_nfev=60,
                )
                recomb_taus.append(float(s_rec.x[1]))
        path_obs.append((tla, tlo, rla, rlo, t_sf, hit_ef, step_pk))

    v_sferic = 0.992 * C_KMS
    t_min_sf = min(x[4] for x in path_obs)
    dt_obs_sf = [x[4] - t_min_sf for x in path_obs]
    rx_lats = np.array([x[2] for x in path_obs], dtype=np.float64)
    rx_lons = np.array([x[3] for x in path_obs], dtype=np.float64)

    # Precompute TX and RX unit vectors for exact minor-arc spherical segment corridor distance
    arc_vecs = []
    for tla, tlo, rla, rlo, _, hit_ef, _ in path_obs:
        u_tx = np.array([math.cos(math.radians(tla)) * math.cos(math.radians(tlo)), math.cos(math.radians(tla)) * math.sin(math.radians(tlo)), math.sin(math.radians(tla))])
        u_rx = np.array([math.cos(math.radians(rla)) * math.cos(math.radians(rlo)), math.cos(math.radians(rla)) * math.sin(math.radians(rlo)), math.sin(math.radians(rla))])
        arc_vecs.append((u_tx, u_rx, hit_ef))

    g_la = np.linspace(-70.0, 70.0, 71)
    g_lo = np.linspace(-180.0, 178.0, 180)
    best_sp = (1e18, 0.0, 0.0)
    dt_sf_obs = np.array([x[4] - path_obs[0][4] for x in path_obs], dtype=np.float64)
    lrs = np.radians(g_lo)
    for la_c in g_la:
        pr = math.radians(la_c)
        d_mat = geodesic_distance_km(rx_lats[:, None], rx_lons[:, None], la_c, g_lo[None, :])
        tdoa_err = ((d_mat - d_mat[0:1, :]) / v_sferic) - dt_sf_obs[:, None]
        ss_row = np.sum((tdoa_err / 0.0004) ** 2, axis=0)
        u_cand = np.stack([math.cos(pr) * np.cos(lrs), math.cos(pr) * np.sin(lrs), np.full_like(lrs, math.sin(pr))], axis=0)
        for u_tx, u_rx, hit_ef in arc_vecs:
            if hit_ef:
                seg_d_km = spherical_segment_distance_km(u_cand, u_tx, u_rx)
                ss_row += np.maximum(0.0, (seg_d_km - 350.0) / 350.0) ** 2
        j_b = int(np.argmin(ss_row))
        if float(ss_row[j_b]) < best_sp[0]:
            best_sp = (float(ss_row[j_b]), float(la_c), float(g_lo[j_b]))

    def _sp_res(p: np.ndarray) -> np.ndarray:
        la_p, lo_p, dt_ms = float(p[0]), float(p[1]), float(p[2])
        pr, lr = math.radians(la_p), math.radians(lo_p)
        u_p = np.array([math.cos(pr) * math.cos(lr), math.cos(pr) * math.sin(lr), math.sin(pr)])
        d_vec = geodesic_distance_km(la_p, lo_p, rx_lats, rx_lons)
        res = [((dt_ms * 1.0e-3 + float(d_k) / v_sferic) - dt_k) / 0.0002 for d_k, dt_k in zip(d_vec, dt_obs_sf)]
        for u_tx, u_rx, hit_ef in arc_vecs:
            if hit_ef:
                xt = float(spherical_segment_distance_km(u_p, u_tx, u_rx))
                res.append(max(0.0, xt - 350.0) / 400.0)
        return np.array(res, dtype=np.float64)

    sol_sp = solve_nls(_sp_res, np.array([best_sp[1], best_sp[2], -10.0]), [-80.0, -360.0, -150.0], [80.0, 360.0, 10.0])
    print(json.dumps({
        "mode": "OCEANIC_SPRITE_GIGANTIC_JET_HUNTER",
        "paths_monitored": len(path_obs),
        "early_fast_perturbed_paths": sum(1 for x in path_obs if x[5]),
        "flash_lat_deg": round(float(sol_sp.x[0]), 3),
        "flash_lon_deg": round(((float(sol_sp.x[1]) + 180.0) % 360.0) - 180.0, 3),
        "flash_onset_utc": round(t_min_sf + float(sol_sp.x[2]) * 1.0e-3, 5),
        "peak_early_fast_step_db": round(max(peak_steps) if peak_steps else 0.0, 2),
        "recombination_tau_seconds": round(float(np.median(recomb_taus)) if recomb_taus else 0.0, 2),
    }, indent=2))


def cmd_blind_grid(args: argparse.Namespace) -> None:
    """Map-free continental power-grid synchrophasor: auto-detect 50/60 Hz comb across baseband or AM clutter,
    cluster synchronous interconnections via BFS, measure sub-mHz torque waves, and triangulate generator trips.
    """
    f_grid_rf = float(getattr(args, "freq_khz", 198.0)) * 1000.0
    st_specs = resolve_station_specs(args, default_freq_hz=f_grid_rf, default_seconds=24.0)
    if len(st_specs) < 4:
        raise SystemExit("blind-grid requires at least 4 receiver streams to resolve interconnections and electromechanical waves")

    max_par_g = max(1, int(getattr(args, "max_parallel", 28)))

    def _load_one_grid(sp: str) -> dict | None:
        parts = sp.lstrip("\ufeff").split(",", 2)
        sla, slo, src_str = float(parts[0]), float(parts[1]), parts[2].strip()
        is_live = src_str.startswith(("kiwi://", "spyserver://", "http://", "https://"))
        try:
            if (not is_live) and pathlib.Path(src_str).suffix.lower() == ".json":
                d_g = json.loads(pathlib.Path(src_str).read_text(encoding="utf-8-sig"))
                return {"lat": sla, "lon": slo, "t": np.asarray(d_g["t"], dtype=np.float64), "df": np.asarray(d_g["df_hz"], dtype=np.float64), "f_nom": float(d_g.get("f_nom_hz", 60.0))}
            iq_g, fs, t0_g, _ = load_iq_source(src_str, default_rate_hz=float(args.rate_hz))
            return {"lat": sla, "lon": slo, "iq": iq_g.astype(np.complex128), "fs": float(fs), "t0_g": float(t0_g)}
        except Exception:
            if is_live:
                return None
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_par_g, len(st_specs))) as pool:
        raw_grid = [g for g in pool.map(_load_one_grid, st_specs) if g is not None]
    if len(raw_grid) < 4:
        raise SystemExit(f"blind-grid requires at least 4 reachable streams (got {len(raw_grid)} of {len(st_specs)})")

    grid_nodes = []
    for rg in raw_grid:
        sla, slo = rg["lat"], rg["lon"]
        if "df" in rg:
            ts, df, f_nom = rg["t"], rg["df"], rg["f_nom"]
        else:
            iq, fs, t0_g = rg["iq"], rg["fs"], rg["t0_g"]
            # Evaluate both direct baseband Re(IQ) and HF/VHF AM-clutter envelope |IQ| - mean(|IQ|) without regional maps
            cand_sigs = [np.real(iq), np.abs(iq) - float(np.mean(np.abs(iq)))]
            n_pr = min(len(iq), int(12 * fs))
            fg_p = np.fft.rfftfreq(n_pr, 1.0 / fs)
            best_chan = (0.0, 60.0, cand_sigs[0])
            for c_sig in cand_sigs:
                if float(np.std(c_sig)) < 1e-12:
                    continue
                sp_p = np.abs(np.fft.rfft(c_sig[:n_pr] * np.hanning(n_pr))) ** 2
                med_p = float(np.median(sp_p)) + 1e-18
                for fn_cand, harms in [(50.0, (50.0, 100.0, 150.0)), (60.0, (60.0, 120.0, 180.0))]:
                    valid_h = [h for h in harms if h < 0.48 * fs]
                    snr_c = sum(float(np.interp(h, fg_p, sp_p)) / med_p for h in valid_h)
                    if snr_c > best_chan[0]:
                        best_chan = (snr_c, fn_cand, c_sig)
            _, f_nom, sig = best_chan
            tv = np.arange(len(sig), dtype=np.float64) / fs
            dec_g = max(1, int(round(fs / 20.0)))
            fs_g = fs / float(dec_g)
            ng = len(sig) // dec_g
            lp_k = np.hanning(9) / np.sum(np.hanning(9))
            # Multi-harmonic SNR-weighted instantaneous frequency estimator across k = 1, 2, 3
            df_acc = None
            w_acc = 0.0
            for k_h in (1, 2, 3):
                if k_h * f_nom >= 0.46 * fs:
                    continue
                z_bb = sig[: ng * dec_g] * np.exp(-2j * math.pi * (k_h * f_nom) * tv[: ng * dec_g])
                z_lp = np.convolve(z_bb.reshape(ng, dec_g).mean(axis=1), lp_k, mode="valid")
                pwr_h = float(np.median(np.abs(z_lp) ** 2))
                if pwr_h <= 1e-18:
                    continue
                df_k = (np.gradient(np.unwrap(np.angle(z_lp))) * (fs_g / (2.0 * math.pi))) / float(k_h)
                df_acc = (pwr_h * df_k) if df_acc is None else (df_acc + pwr_h * df_k)
                w_acc += pwr_h
            df = df_acc / max(1e-18, w_acc)
            # Account for 4-sample group delay of length-9 symmetric Hanning FIR filter
            ts = (t0_g if t0_g > 1e8 else 0.0) + (np.arange(len(df), dtype=np.float64) + 4.5) / fs_g
        grid_nodes.append({"lat": sla, "lon": slo, "t": ts, "df": df, "f_nom": f_nom})

    n_k = len(grid_nodes)
    n_len = min(len(g["df"]) for g in grid_nodes)
    df_mat = np.stack([g["df"][:n_len] for g in grid_nodes], axis=0)
    t_vec = grid_nodes[0]["t"][:n_len]
    dt_cad = float(np.median(np.diff(t_vec))) if len(t_vec) > 1 else 0.05
    fs_cad = 1.0 / max(1e-4, dt_cad)

    # 1) Map-free synchronous interconnection clustering via transitive BFS connected components
    df_c = df_mat - np.mean(df_mat, axis=1, keepdims=True)
    norms = np.sqrt(np.sum(df_c * df_c, axis=1)) + 1e-12
    corr = (df_c @ df_c.T) / (norms[:, None] * norms[None, :])
    visited = [False] * n_k
    clusters: list[list[int]] = []
    for i in range(n_k):
        if visited[i]:
            continue
        comp: list[int] = []
        queue = [i]
        visited[i] = True
        while queue:
            u_i = queue.pop(0)
            comp.append(u_i)
            for j in range(n_k):
                if (not visited[j]) and abs(grid_nodes[u_i]["f_nom"] - grid_nodes[j]["f_nom"]) < 1.0 and corr[u_i, j] >= 0.60:
                    visited[j] = True
                    queue.append(j)
        clusters.append(sorted(comp))
    clusters.sort(key=len, reverse=True)
    main_cl = clusters[0]

    # 2) Inter-area electromechanical torque oscillation (0.12 - 0.85 Hz) with parabolic log-PSD peak interpolation
    sub_df = df_c[main_cl] - np.array([np.polyval(np.polyfit(t_vec - t_vec[0], r, 1), t_vec - t_vec[0]) for r in df_c[main_cl]])
    spec_m = np.fft.rfft(sub_df * np.hanning(n_len)[None, :], axis=1)
    f_modes = np.fft.rfftfreq(n_len, dt_cad)
    all_pwr = np.sum(np.abs(spec_m) ** 2, axis=0)
    band_idx = np.where((f_modes >= 0.12) & (f_modes <= 0.85))[0]
    i_mode = int(band_idx[int(np.argmax(all_pwr[band_idx]))])
    dlt_m = 0.0
    if 0 < i_mode < len(all_pwr) - 1:
        dlt_m = parabolic_peak_offset(
            math.log(float(all_pwr[i_mode - 1]) + 1e-18),
            math.log(float(all_pwr[i_mode]) + 1e-18),
            math.log(float(all_pwr[i_mode + 1]) + 1e-18),
        )
    mode_hz = float(f_modes[i_mode]) + dlt_m * float(f_modes[1] - f_modes[0])
    v_mode = spec_m[:, i_mode]
    ph_ref = math.atan2(float(v_mode[0].imag), float(v_mode[0].real))
    twist_deg = [round(((math.degrees(math.atan2(float(v.imag), float(v.real)) - ph_ref) + 180.0) % 360.0) - 180.0, 2) for v in v_mode]

    # 3) Sudden generator-trip electromechanical wavefront triangulation via Huber-refined RoCoF arrival times
    trip_info = None
    if len(main_cl) >= 3:
        rocofs = []
        drops = []
        w_sm = max(3, int(round((1.0 / max(0.15, mode_hz)) * fs_cad)))
        for idx_m in main_cl:
            sm = np.convolve(df_mat[idx_m], np.ones(w_sm) / float(w_sm), mode="same")
            drops.append(float(np.median(sm[: max(5, n_len // 5)]) - np.min(sm)))
            roc = np.minimum(0.0, np.gradient(sm, dt_cad))
            rocofs.append(roc[w_sm : n_len - w_sm])
        if float(np.median(drops)) >= 0.015:
            r0_tr = rocofs[0]
            i0_pk = int(np.argmin(r0_tr))
            t_ref_0 = float(t_vec[i0_pk + w_sm])
            dt_trip_obs = [0.0]
            for m_i in range(1, len(main_cl)):
                cc = np.correlate(rocofs[m_i], r0_tr, mode="full")
                lags = np.arange(-(len(r0_tr) - 1), len(r0_tr), dtype=np.float64)
                pk = int(np.argmax(cc))
                dlt = 0.0
                if 0 < pk < len(cc) - 1 and (cc[pk - 1] - 2.0 * cc[pk] + cc[pk + 1]) < -1e-12:
                    dlt = parabolic_peak_offset(cc[pk - 1], cc[pk], cc[pk + 1])
                dt_trip_obs.append(float(lags[pk] + dlt) * dt_cad)
            knees = [(grid_nodes[idx_m]["lat"], grid_nodes[idx_m]["lon"], t_ref_0 + dt_v) for idx_m, dt_v in zip(main_cl, dt_trip_obs)]
            t0_k = min(x[2] for x in knees)
            dt_obs_k = [x[2] - t0_k for x in knees]
            la0_k = float(np.mean([x[0] for x in knees]))
            lo0_k = float(np.mean([x[1] for x in knees]))

            def _trip_res(p: np.ndarray) -> np.ndarray:
                la_e, lo_e, dt_tr, v_em = float(p[0]), float(p[1]), float(p[2]), float(p[3])
                return np.array(
                    [(dt_tr + geodesic_distance_km(la_e, lo_e, sla, slo) / v_em) - dt_k for (sla, slo, _), dt_k in zip(knees, dt_obs_k)],
                    dtype=np.float64,
                )

            best_tr = None
            for dlat_t in (-4.0, 0.0, 4.0):
                for dlon_t in (-4.0, 0.0, 4.0):
                    s_h = solve_nls(
                        _trip_res,
                        np.array([la0_k + dlat_t, lo0_k + dlon_t, -0.8, 850.0]),
                        [-80.0, -360.0, -10.0, 250.0],
                        [80.0, 360.0, 0.1, 3000.0],
                        soft_scale=0.15,
                    )
                    sol_tr = solve_nls(_trip_res, s_h.x, [-80.0, -360.0, -10.0, 250.0], [80.0, 360.0, 0.1, 3000.0])
                    rt = float(np.sqrt(np.mean(sol_tr.fun ** 2)))
                    if best_tr is None or rt < best_tr[0]:
                        best_tr = (rt, sol_tr.x)
            xt = best_tr[1]
            trip_info = {
                "trip_detected": True,
                "trip_lat_deg": round(float(xt[0]), 3),
                "trip_lon_deg": round(((float(xt[1]) + 180.0) % 360.0) - 180.0, 3),
                "trip_onset_utc": round(t0_k + float(xt[2]), 3),
                "electromechanical_wave_kms": round(float(xt[3]), 1),
            }

    print(json.dumps({
        "mode": "CONTINENTAL_GRID_ELECTROMECHANICAL_SYNCHROPHASOR",
        "detected_nominal_hz": [g["f_nom"] for g in grid_nodes],
        "synchronous_interconnections": clusters,
        "inter_area_torque_mode_hz": round(mode_hz, 4),
        "main_island_twist_phase_deg": twist_deg,
        "generator_trip": trip_info,
    }, indent=2))


def build_vsh_quadrature(l_max: int) -> dict:
    """Exact Gauss-Legendre x uniform-azimuth real orthonormal scalar and vector spherical harmonics."""
    n_th = 2 * l_max + 8
    n_ph = 4 * l_max + 10
    xg, wg_1d = np.polynomial.legendre.leggauss(n_th)
    x_th, w_th = xg[::-1], wg_1d[::-1]
    s_th = np.sqrt(np.maximum(1e-30, 1.0 - x_th * x_th))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_omega = (w_th[:, None] * np.full((1, n_ph), 2.0 * math.pi / float(n_ph))).ravel()

    p_lm = np.zeros((l_max + 1, l_max + 1, n_th), dtype=np.float64)
    dp_lm = np.zeros((l_max + 1, l_max + 1, n_th), dtype=np.float64)
    p_lm[0, 0] = math.sqrt(1.0 / (4.0 * math.pi))
    for m in range(1, l_max + 1):
        p_lm[m, m] = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * s_th * p_lm[m - 1, m - 1]
    for m in range(0, l_max):
        p_lm[m + 1, m] = math.sqrt(2.0 * m + 3.0) * x_th * p_lm[m, m]
        for l in range(m + 2, l_max + 1):
            c1 = math.sqrt(((2.0 * l - 1.0) * (2.0 * l + 1.0)) / ((l - m) * (l + m)))
            c2 = math.sqrt(((2.0 * l + 1.0) * (l + m - 1.0) * (l - m - 1.0)) / ((2.0 * l - 3.0) * (l - m) * (l + m)))
            p_lm[l, m] = c1 * x_th * p_lm[l - 1, m] - c2 * p_lm[l - 2, m]
    for l in range(1, l_max + 1):
        for m in range(0, l + 1):
            prev = math.sqrt(((2.0 * l + 1.0) * (l * l - m * m)) / (2.0 * l - 1.0)) * p_lm[l - 1, m] if l > m else 0.0
            dp_lm[l, m] = (l * x_th * p_lm[l, m] - prev) / s_th

    ct, st = x_th[:, None], s_th[:, None]
    cp, sp_a = np.cos(phi)[None, :], np.sin(phi)[None, :]
    e_r = np.stack([(st * cp).ravel(), (st * sp_a).ravel(), np.broadcast_to(ct, (n_th, n_ph)).ravel()], axis=0)
    e_th = np.stack([(ct * cp).ravel(), (ct * sp_a).ravel(), (-st * np.ones_like(cp)).ravel()], axis=0)
    e_ph = np.stack([(-np.ones_like(ct) * sp_a).ravel(), (np.ones_like(ct) * cp).ravel(), np.zeros(n_th * n_ph)], axis=0)

    y_list, psi_list, phi_vsh_list, l_vec = [], [], [], []
    for l in range(0, l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            pl, dpl = p_lm[l, am][:, None], dp_lm[l, am][:, None]
            if m == 0:
                ang, dang, fac = np.ones((1, n_ph)), np.zeros((1, n_ph)), 1.0
            elif m > 0:
                ang, dang, fac = np.cos(am * phi)[None, :], -am * np.sin(am * phi)[None, :], math.sqrt(2.0)
            else:
                ang, dang, fac = np.sin(am * phi)[None, :], am * np.cos(am * phi)[None, :], math.sqrt(2.0)
            y_list.append((fac * pl * ang).ravel())
            if l >= 1:
                inv_ll = 1.0 / math.sqrt(l * (l + 1.0))
                g_th = (fac * dpl * ang).ravel() * inv_ll
                g_ph = (fac * (pl / s_th[:, None]) * dang).ravel() * inv_ll
                psi_list.append(g_th[None, :] * e_th + g_ph[None, :] * e_ph)
                phi_vsh_list.append(-g_ph[None, :] * e_th + g_th[None, :] * e_ph)
                l_vec.append(l)

    return {
        "lats_deg": np.degrees(np.arcsin(np.clip(x_th, -1.0, 1.0))),
        "lons_deg": ((np.degrees(phi) + 180.0) % 360.0) - 180.0,
        "w_omega": w_omega,
        "e_r": e_r,
        "Y": np.array(y_list, dtype=np.float64),
        "Psi": np.array(psi_list, dtype=np.float64),
        "Phi": np.array(phi_vsh_list, dtype=np.float64),
        "sqrt_ll": np.sqrt(np.array(l_vec, dtype=np.float64) * (np.array(l_vec, dtype=np.float64) + 1.0)),
    }


class PlanetaryShell:
    """3D spherical-shell electromagnetic cavity and solar-asymmetric Chapman magnetoplasma transducer."""

    def __init__(
        self,
        unix_ts: float = 1_704_329_400.0,
        r_inner_m: float = MEAN_EARTH_R_KM * 1000.0,
        top_km: float = 420.0,
        cells: int = 20,
        l_max: int = 3,
        b_equator_t: float = 3.05e-5,
        dipole_tilt_deg: float = 11.5,
        dipole_lon_deg: float = -72.6,
        surface_sigma_sm: float = 1.2,
    ):
        self.unix_ts = float(unix_ts)
        self.r_inner = float(r_inner_m)
        self.h_m = float(top_km) * 1000.0
        self.cells = int(cells)
        self.l_max = int(l_max)
        self.hr = self.h_m / float(cells)
        self.rc = self.r_inner + self.hr * (np.arange(cells, dtype=np.float64) + 0.5)
        self.surface_sigma = float(surface_sigma_sm)
        self.vsh = build_vsh_quadrature(self.l_max)

        tilt_r, dlon_r = math.radians(dipole_tilt_deg), math.radians(dipole_lon_deg)
        m_hat = np.array([math.sin(tilt_r) * math.cos(dlon_r), math.sin(tilt_r) * math.sin(dlon_r), math.cos(tilt_r)])
        e_r = self.vsh["e_r"]
        b_dir_raw = 3.0 * (m_hat @ e_r)[None, :] * e_r - m_hat[:, None]
        b_norm = np.maximum(1e-30, np.linalg.norm(b_dir_raw, axis=0))
        self.b_unit = b_dir_raw / b_norm[None, :]
        self.b_surf_mag = float(b_equator_t) * b_norm

        muf_grid, _, _ = chapman_muf_grid(self.unix_ts, self.vsh["lats_deg"], self.vsh["lons_deg"])
        f_of2_hz = (muf_grid.ravel() / 3.15) * 1.0e6
        ne_f2_peak_q = ((2.0 * math.pi * f_of2_hz / C_MPS) ** 2) / PE2_PER_DENSITY
        self.ne_peak_ref = max(1.0, float(np.max(ne_f2_peak_q)))

        n_q = len(self.vsh["w_omega"])
        self.shape_cq = np.zeros((cells, n_q), dtype=np.float64)
        self.nu_en_c = np.zeros(cells, dtype=np.float64)
        for c, rc_v in enumerate(self.rc):
            z_km = (rc_v - self.r_inner) / 1000.0
            self.nu_en_c[c] = 1.2e7 * math.exp(-(z_km - 65.0) / 7.8) if z_km < 160.0 else 150.0
            if z_km >= 62.0:
                xi = (z_km - F2_PEAK_KM) / NEUTRAL_SCALE_H_KM
                chap_z = math.exp(0.5 * (1.0 - xi - math.exp(-xi)))
                e_sh = 0.08 * math.exp(-0.5 * (((z_km - 110.0) / 14.0) ** 2))
                self.shape_cq[c] = ((chap_z + e_sh) * ne_f2_peak_q) / self.ne_peak_ref

        w_om = self.vsh["w_omega"]
        vol, b2_int = 0.0, 0.0
        for rc_v in self.rc:
            dv_q = (rc_v * rc_v * self.hr) * w_om
            vol += float(np.sum(dv_q))
            b2_int += float(np.sum(((self.b_surf_mag * ((self.r_inner / rc_v) ** 3)) ** 2) * dv_q))
        self.volume = vol
        self.rms_field = math.sqrt(b2_int / max(1.0, vol))


def haloscope_noise_field(f_hz: np.ndarray | float, q_val: np.ndarray | float, temp_k: np.ndarray | float, seconds: float):
    """Peak mode amplitude of unit volume-norm in mass at SNR=1: g^2 (rho/m) B^2 V C Q / 4 = k_B T sqrt(df / t)."""
    dens = MU0_SI * K_BOLTZ * np.asarray(temp_k, dtype=np.float64) / (math.pi ** 3)
    f_a = np.asarray(f_hz, dtype=np.float64)
    return 2.0 * math.pi * np.sqrt(dens * np.asarray(q_val, dtype=np.float64) / f_a) * ((f_a / Q_HALO) ** 0.25) / (float(seconds) ** 0.25)


def _solve_generalized_low_modes(mat_a: np.ndarray, mat_m: np.ndarray, k_min2: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Solve A v = k^2 M v for the lowest physical modes above k_min2 (exact Cholesky eigh for N <= 1600, sparse shift-invert above)."""
    n_dof = mat_a.shape[0]
    if n_dof <= 1600:
        l_ch = np.linalg.cholesky(mat_m)
        l_inv = np.linalg.solve(l_ch, np.eye(n_dof, dtype=np.float64))
        sym = 0.5 * ((l_inv @ mat_a @ l_inv.T) + (l_inv @ mat_a @ l_inv.T).T)
        w_all, u_all = np.linalg.eigh(sym)
        keep = np.where(w_all > k_min2)[0][:count]
        vecs = l_inv.T @ u_all[:, keep]
        return w_all[keep], vecs
    import scipy.sparse as sp  # type: ignore
    from scipy.sparse.linalg import LinearOperator, eigsh, splu  # type: ignore

    fac = splu(sp.csc_matrix(mat_a - k_min2 * mat_m))
    op = LinearOperator((n_dof, n_dof), matvec=lambda v: fac.solve(mat_m @ v), dtype=np.float64)
    ev, vecs = eigsh(op, k=count, which="LA", tol=1e-10)
    k2 = k_min2 + 1.0 / ev
    order = np.argsort(k2)
    k2, vecs = k2[order], vecs[:, order]
    vecs /= np.sqrt(np.sum(vecs * (mat_m @ vecs), axis=0))[None, :]
    return k2, vecs


def assemble_planetary_cavity(shell: PlanetaryShell) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Assemble mixed De Rham radial-VSH curl-curl (a), mass (m), parallel Chapman plasma (d), loss, wall (w), and DM sources."""
    cells, hr, r0 = shell.cells, shell.hr, shell.r_inner
    vsh = shell.vsh
    Y, Psi, Phi = vsh["Y"], vsh["Psi"], vsh["Phi"]
    w_om, e_r = vsh["w_omega"], vsh["e_r"]
    ns, nv = len(Y), len(Psi)
    sqrt_ll = vsh["sqrt_ll"]

    off_u = 0
    off_v = cells * ns
    off_w = off_v + (cells - 1) * nv
    n_dof = off_w + (cells - 1) * nv
    mats = {k: np.zeros((n_dof, n_dof), dtype=np.float64) for k in ("a", "m", "d", "w")}
    sources = {k: np.zeros(n_dof, dtype=np.float64) for k in ("b", "x", "y", "z")}

    yr_3q = Y[:, None, :] * e_r[None, :, :]
    yb_q = np.einsum("piq,iq->pq", yr_3q, shell.b_unit)
    psib_q = np.einsum("aiq,iq->aq", Psi, shell.b_unit)
    phib_q = np.einsum("aiq,iq->aq", Phi, shell.b_unit)

    for c, rc_v in enumerate(shell.rc):
        iu = slice(off_u + c * ns, off_u + (c + 1) * ns)
        iu1 = slice(off_u + c * ns + 1, off_u + (c + 1) * ns)
        iv_l = slice(off_v + (c - 1) * nv, off_v + c * nv) if c >= 1 else None
        iv_r = slice(off_v + c * nv, off_v + (c + 1) * nv) if c <= cells - 2 else None
        iw_l = slice(off_w + (c - 1) * nv, off_w + c * nv) if c >= 1 else None
        iw_r = slice(off_w + c * nv, off_w + (c + 1) * nv) if c <= cells - 2 else None
        rr_fac = rc_v / r0

        mats["m"][iu, iu] += np.diag(np.full(ns, (rr_fac ** 2) * hr))
        mats["a"][iu1, iu1] += np.diag(((sqrt_ll / r0) ** 2) * hr)

        for iv_n, sgn in ((iv_l, -1.0), (iv_r, +1.0)):
            if iv_n is not None:
                mats["m"][iv_n, iv_n] += np.diag(np.full(nv, hr / 3.0))
                mats["a"][iv_n, iv_n] += np.diag(np.full(nv, 1.0 / hr))
                c_uv = np.diag(-sgn * (sqrt_ll / r0))
                mats["a"][iu1, iv_n] += c_uv
                mats["a"][iv_n, iu1] += c_uv
        if iv_l is not None and iv_r is not None:
            m_od = np.diag(np.full(nv, hr / 6.0))
            a_od = np.diag(np.full(nv, -1.0 / hr))
            mats["m"][iv_l, iv_r] += m_od
            mats["m"][iv_r, iv_l] += m_od
            mats["a"][iv_l, iv_r] += a_od
            mats["a"][iv_r, iv_l] += a_od

        ll2_r2 = (sqrt_ll ** 2) / (rc_v * rc_v)
        for iw_n in (iw_l, iw_r):
            if iw_n is not None:
                mats["m"][iw_n, iw_n] += np.diag(np.full(nv, hr / 3.0))
                mats["a"][iw_n, iw_n] += np.diag((hr / 3.0) * ll2_r2 + (1.0 / hr))
        if iw_l is not None and iw_r is not None:
            m_od = np.diag(np.full(nv, hr / 6.0))
            aw_od = np.diag((hr / 6.0) * ll2_r2 - (1.0 / hr))
            mats["m"][iw_l, iw_r] += m_od
            mats["m"][iw_r, iw_l] += m_od
            mats["a"][iw_l, iw_r] += aw_od
            mats["a"][iw_r, iw_l] += aw_od

        if float(np.max(shell.shape_cq[c])) > 1e-8:
            sh_sqrt = np.sqrt(shell.shape_cq[c] * w_om)
            entries_par: list[tuple[slice, np.ndarray, float, float]] = [(iu, yb_q * sh_sqrt[None, :] * rr_fac, 1.0, 0.0)]
            if iv_l is not None:
                entries_par.append((iv_l, psib_q * sh_sqrt[None, :], 0.5, -1.0 / hr))
            if iv_r is not None:
                entries_par.append((iv_r, psib_q * sh_sqrt[None, :], 0.5, +1.0 / hr))
            if iw_l is not None:
                entries_par.append((iw_l, phib_q * sh_sqrt[None, :], 0.5, -1.0 / hr))
            if iw_r is not None:
                entries_par.append((iw_r, phib_q * sh_sqrt[None, :], 0.5, +1.0 / hr))
            for sl_p, bp, vp, sp_p in entries_par:
                for sl_q, bq, vq, sp_q in entries_par:
                    prof = hr * (vp * vq) + ((hr ** 3) / 12.0) * (sp_p * sp_q)
                    if abs(prof) > 0.0:
                        mats["d"][sl_p, sl_q] += prof * (bp @ bq.T)

        b_wt = (shell.b_surf_mag * ((r0 / rc_v) ** 3)) * w_om
        sources["b"][iu] += (yb_q @ b_wt) * (rr_fac * rc_v * hr)
        for iv_n in (iv_l, iv_r):
            if iv_n is not None:
                sources["b"][iv_n] += (psib_q @ b_wt) * (0.5 * rc_v * hr)
        for iw_n in (iw_l, iw_r):
            if iw_n is not None:
                sources["b"][iw_n] += (phib_q @ b_wt) * (0.5 * rc_v * hr)
        for ax_idx, key in enumerate(("x", "y", "z")):
            sources[key][iu] += (yr_3q[:, ax_idx, :] @ w_om) * (rr_fac * rc_v * hr)
            for iv_n in (iv_l, iv_r):
                if iv_n is not None:
                    sources[key][iv_n] += (Psi[:, ax_idx, :] @ w_om) * (0.5 * rc_v * hr)
            for iw_n in (iw_l, iw_r):
                if iw_n is not None:
                    sources[key][iw_n] += (Phi[:, ax_idx, :] @ w_om) * (0.5 * rc_v * hr)

    iu0_1 = slice(1, ns)
    iv1 = slice(off_v, off_v + nv)
    iw1 = slice(off_w, off_w + nv)
    mats["w"][iu0_1, iu0_1] += np.diag((sqrt_ll / r0) ** 2)
    mats["w"][iv1, iv1] += np.diag(np.full(nv, 1.0 / (hr * hr)))
    mats["w"][iw1, iw1] += np.diag(np.full(nv, 1.0 / (hr * hr)))
    w_uv = np.diag(-sqrt_ll / (r0 * hr))
    mats["w"][iu0_1, iv1] += w_uv
    mats["w"][iv1, iu0_1] += w_uv
    meta = {"ns": ns, "nv": nv, "off_u": off_u, "off_v": off_v, "off_w": off_w, "sqrt_ll": sqrt_ll, "r0": r0}
    return mats, sources, meta


def planetary_cavity_modes(
    shell: PlanetaryShell,
    peak_density: float = 0.0,
    seconds: float = 1800.0,
    t_sys_k: float = 300.0,
    cached_assembly: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict] | None = None,
) -> dict:
    """Compute 3D planetary-shell electromagnetic eigenmodes and Sikivie axion / dark-photon haloscope reach."""
    mats, srcs, meta = cached_assembly if cached_assembly is not None else assemble_planetary_cavity(shell)
    pe2 = float(peak_density) * PE2_PER_DENSITY
    k_min2 = (0.95 / shell.r_inner) ** 2
    k2, vecs = _solve_generalized_low_modes(mats["a"] + pe2 * mats["d"], mats["m"], k_min2, 12)
    k_val = np.sqrt(np.maximum(1e-30, k2))
    f_hz = C_MPS * k_val / (2.0 * math.pi)
    rs_wall = np.sqrt(math.pi * f_hz * MU0_SI / max(1e-5, shell.surface_sigma))
    loss_wall = (rs_wall * np.sum(vecs * (mats["w"] @ vecs), axis=0)) / (ETA0_OHM * (k_val ** 3))
    omega_v = 2.0 * math.pi * f_hz
    ns_m = meta["ns"]
    loss_pl = np.zeros_like(f_hz)
    if pe2 > 0.0:
        for c, rc_v in enumerate(shell.rc):
            mean_sh = float(np.mean(shell.shape_cq[c]))
            if mean_sh > 1e-8:
                nu_c = shell.nu_en_c[c]
                u_c2 = np.sum(vecs[c * ns_m : (c + 1) * ns_m] ** 2, axis=0) * (((rc_v / shell.r_inner) ** 2) * shell.hr)
                drude = (nu_c * omega_v) / (omega_v * omega_v + nu_c * nu_c)
                loss_pl += (pe2 * mean_sh * u_c2 * drude) / np.maximum(1e-30, k2)
    q_val = 1.0 / np.maximum(1e-9, loss_wall + loss_pl)
    parallel = np.sum(vecs * (mats["d"] @ vecs), axis=0)
    noise = haloscope_noise_field(f_hz, q_val, t_sys_k, seconds)

    ov_b = np.abs(srcs["b"] @ vecs)
    g_reach = (noise * k_val) / np.maximum(1e-30, ov_b * KAPPA_PER_G * q_val)
    ib = int(np.argmin(g_reach))
    form_b = float((ov_b[ib] ** 2) / ((shell.rms_field ** 2) * shell.volume))

    ov_xyz = np.sqrt((srcs["x"] @ vecs) ** 2 + (srcs["y"] @ vecs) ** 2 + (srcs["z"] @ vecs) ** 2)
    eps_reach = noise / np.maximum(1e-30, ov_xyz * B_HALO_T * POLARIZATION_RMS * q_val)
    ip = int(np.argmin(eps_reach))
    form_p = float((ov_xyz[ip] ** 2) / (3.0 * shell.volume))
    return {
        "k": k_val,
        "f": f_hz,
        "q": q_val,
        "parallel": parallel,
        "vecs": vecs,
        "mats": mats,
        "srcs": srcs,
        "meta": meta,
        "axion_best": {
            "f_hz": float(f_hz[ib]),
            "mass_fev": float(HBAR_EV_S * 2.0 * math.pi * f_hz[ib] * 1e15),
            "q": float(q_val[ib]),
            "form": form_b,
            "g_gev_inv": float(g_reach[ib]),
            "idx": ib,
        },
        "dark_photon_best": {
            "f_hz": float(f_hz[ip]),
            "mass_fev": float(HBAR_EV_S * 2.0 * math.pi * f_hz[ip] * 1e15),
            "q": float(q_val[ip]),
            "form": form_p,
            "eps": float(eps_reach[ip]),
            "idx": ip,
        },
    }


def ionospheric_fast_wave(
    shell: PlanetaryShell,
    peak_density: float = 4.0e11,
    q_val: float = 25.0,
    t_sys_k: float = 900.0,
    seconds: float = 1800.0,
) -> dict:
    """Solve compressional fast magnetosonic / Ionospheric Alfven Resonator modes and dark-photon kinetic-mixing reach."""
    cells, hr = shell.cells, shell.hr
    vsh = shell.vsh
    Y, Psi, w_om = vsh["Y"], vsh["Psi"], vsh["w_omega"]
    nv = len(Psi)
    sqrt_ll = vsh["sqrt_ll"]
    n_dof = (cells + 1) * nv
    mat_a = np.zeros((n_dof, n_dof), dtype=np.float64)
    mat_p = np.zeros((n_dof, n_dof), dtype=np.float64)
    mat_m = np.zeros((n_dof, n_dof), dtype=np.float64)
    src_z = np.zeros(n_dof, dtype=np.float64)

    bxp_z = shell.b_unit[0][None, :] * Psi[:, 1, :] - shell.b_unit[1][None, :] * Psi[:, 0, :]
    Y1 = Y[1:]
    for c, rc_v in enumerate(shell.rc):
        sl_l = slice(c * nv, (c + 1) * nv)
        sl_r = slice((c + 1) * nv, (c + 2) * nv)
        b_c = shell.b_surf_mag * ((shell.r_inner / rc_v) ** 3)
        ne_q = float(peak_density) * np.maximum(1e-3, shell.shape_cq[c])
        inv_va2 = 1.0 / (1.0 + (C_MPS * C_MPS * MU0_SI * ne_q * M_ION_OPLUS) / np.maximum(1e-30, b_c * b_c))
        wt_q = w_om * inv_va2
        g_rad = (Y1 * wt_q[None, :]) @ Y1.T * (rc_v * rc_v)
        psi_sc = Psi * sqrt_ll[:, None, None]
        g_ang = np.einsum("aiq,biq,q->ab", psi_sc, psi_sc, wt_q)
        m_blk = np.eye(nv, dtype=np.float64) * (rc_v * rc_v)
        for sla, va, sa in ((sl_l, 0.5, -1.0 / hr), (sl_r, 0.5, +1.0 / hr)):
            for slb, vb, sb in ((sl_l, 0.5, -1.0 / hr), (sl_r, 0.5, +1.0 / hr)):
                p_val = hr * (va * vb) + ((hr ** 3) / 12.0) * (sa * sb)
                p_slp = hr * (sa * sb)
                mat_a[sla, slb] += p_slp * g_rad + p_val * g_ang
                mat_p[sla, slb] += p_slp * g_rad
                mat_m[sla, slb] += p_val * m_blk
            src_z[sla] += ((bxp_z * sqrt_ll[:, None]) @ wt_q) * (0.5 * rc_v * hr)

    va_typ = 1.0 / math.sqrt(1.0 + (C_MPS * C_MPS * MU0_SI * float(peak_density) * M_ION_OPLUS) / (shell.rms_field ** 2))
    k_min2 = 0.05 * ((math.pi * va_typ / shell.h_m) ** 2)
    k2, vecs = _solve_generalized_low_modes(mat_a, mat_m, k_min2, 24)
    across = np.sum(vecs * (mat_p @ vecs), axis=0) / np.maximum(1e-30, k2)
    closes = across > 0.5
    if not np.any(closes):
        closes = np.ones_like(k2, dtype=bool)
    k_c = np.sqrt(np.maximum(1e-30, k2[closes]))
    f_c = C_MPS * k_c / (2.0 * math.pi)
    drv = np.abs(src_z @ vecs[:, closes]) / k_c
    eps = haloscope_noise_field(f_c, q_val, t_sys_k, seconds) / np.maximum(1e-30, drv * B_HALO_T * POLARIZATION_RMS * q_val)
    ib = int(np.argmin(eps))
    return {
        "lowest_hz": float(f_c[0]),
        "best_hz": float(f_c[ib]),
        "eps_reach": float(eps[ib]),
        "across_share": float(across[closes][ib]),
    }


def galactic_halo_wind_ecef(unix_ts: float) -> np.ndarray:
    """Standard Halo Model dark-matter wind velocity vector arriving at Earth in ECEF (m/s)."""
    r_gal = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [+0.4941094279, -0.4448296300, +0.7469822445],
        [-0.8676661490, -0.1980763734, +0.4559837762],
    ])
    v_sun_eq = r_gal.T @ np.array([11.1e3, 240.8e3, 7.25e3])
    gmst_r, _, _, _, eps, mean_g, lam_sun = j2000_solar_gmst(float(unix_ts))
    v_orb_mag = 29_780.0 * (1.0 + 0.0167 * math.cos(float(mean_g)))
    lam_vel = float(lam_sun) - 0.5 * math.pi
    v_earth_orb = v_orb_mag * np.array([
        math.cos(lam_vel),
        math.cos(float(eps)) * math.sin(lam_vel),
        math.sin(float(eps)) * math.sin(lam_vel),
    ])
    v_tot_eq = v_sun_eq + v_earth_orb
    cg, sg = math.cos(float(gmst_r)), math.sin(float(gmst_r))
    return -np.array([cg * v_tot_eq[0] + sg * v_tot_eq[1], -sg * v_tot_eq[0] + cg * v_tot_eq[1], v_tot_eq[2]])


def chapman_transducer_gain(unix_ts: float, lats_deg: np.ndarray, lons_deg: np.ndarray, f_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Local Earth-ionosphere waveguide transducer gain G_i(f, t) and tangential geomagnetic field B_perp_i (T)."""
    muf_st = chapman_muf_points(float(unix_ts), lats_deg, lons_deg)
    f_of2_mhz = muf_st / 3.15
    f_mhz = max(1e-6, float(f_hz) * 1.0e-6)
    gmst_r, ra_s, s_dec, *_ = j2000_solar_gmst(float(unix_ts))
    dec_sun = math.asin(float(np.clip(s_dec, -1.0, 1.0)))
    h_ang = float(gmst_r) + np.radians(lons_deg) - float(ra_s)
    cos_chi = np.maximum(0.0, np.sin(np.radians(lats_deg)) * math.sin(dec_sun) + np.cos(np.radians(lats_deg)) * math.cos(dec_sun) * np.cos(h_ang))
    # Below vertical plasma cutoff f_oF2, reflective waveguide multiplies boundary conversion; daytime D-region damps HF
    d_atten = np.exp(-0.35 * (cos_chi ** 0.75) / np.maximum(0.04, f_mhz * f_mhz))
    gain_wg = np.where(f_mhz < f_of2_mhz, 1.0 + 1.8 * d_atten, 1.0)

    # Local horizontal geomagnetic dipole component |r_hat x B_earth| for Sikivie axion conversion
    tilt_r, dlon_r = math.radians(11.5), math.radians(-72.6)
    m_hat = np.array([math.sin(tilt_r) * math.cos(dlon_r), math.sin(tilt_r) * math.sin(dlon_r), math.cos(tilt_r)])
    la_r, lo_r = np.radians(lats_deg), np.radians(lons_deg)
    e_r = np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=0)
    b_vec = 3.05e-5 * (3.0 * (m_hat @ e_r)[None, :] * e_r - m_hat[:, None])
    b_perp = np.linalg.norm(np.cross(e_r.T, b_vec.T), axis=1)
    return gain_wg, b_perp


def cmd_blind_haloscope(args: argparse.Namespace) -> None:
    """Planetary-scale ultralight dark-photon & axion haloscope combining 3D Chapman cavity/fast-wave modes with N-station k->0 interferometry."""
    ts_now = float(args.utc) if getattr(args, "utc", None) is not None else time.time()
    t_sys_k = float(getattr(args, "t_sys_k", 300.0))
    cells = int(getattr(args, "cells", 20))
    l_max = int(getattr(args, "l_max", 3))

    shell = PlanetaryShell(unix_ts=ts_now, cells=cells, l_max=l_max)
    asm = assemble_planetary_cavity(shell)
    cav_vac = planetary_cavity_modes(shell, peak_density=0.0, seconds=1800.0, t_sys_k=t_sys_k, cached_assembly=asm)
    cav_ion = planetary_cavity_modes(shell, peak_density=shell.ne_peak_ref, seconds=1800.0, t_sys_k=t_sys_k, cached_assembly=asm)
    fw_ion = ionospheric_fast_wave(shell, peak_density=shell.ne_peak_ref, seconds=1800.0)
    shell_summary = {
        "cavity_volume_m3": float(f"{shell.volume:.4e}"),
        "rms_geomagnetic_field_uT": round(shell.rms_field * 1.0e6, 3),
        "peak_f2_density_m3": float(f"{shell.ne_peak_ref:.4e}"),
        "vacuum_schumann_mode": cav_vac["axion_best"],
        "chapman_cavity_axion_mode": cav_ion["axion_best"],
        "chapman_cavity_dark_photon_mode": cav_ion["dark_photon_best"],
        "ionospheric_fast_wave": fw_ion,
    }

    def_fs = float(getattr(args, "rate_hz", 400.0))
    f_center_hz = float(getattr(args, "freq_hz", 18_500.0))
    specs = resolve_station_specs(args, default_freq_hz=f_center_hz, default_seconds=float(getattr(args, "seconds", 9.0)))

    if getattr(args, "slam_nodes", None):
        b_sl = io.StringIO()
        with contextlib.redirect_stdout(b_sl):
            cmd_blind_slam(argparse.Namespace(
                nodes=list(args.slam_nodes),
                anchor_node=None,
                anchor_lat=None,
                anchor_lon=None,
                allow_3d_emitters=False,
                natural_only=True,
            ))
        sl_out = json.loads(b_sl.getvalue())
        for st_s, nd_p in zip(sl_out["assimilated_stations"], args.slam_nodes):
            nd_d = json.loads(pathlib.Path(nd_p).read_text(encoding="utf-8-sig"))
            h_src = nd_d.get("haloscope_iq") or (nd_d["events"][0].get("iq_file") if nd_d.get("events") else None)
            if h_src:
                specs.append(f"{st_s['slam_lat_deg']},{st_s['slam_lon_deg']},{h_src}")

    if getattr(args, "modes_only", False) or not specs:
        print(json.dumps({"mode": "PLANETARY_SHELL_EIGENMODE_HALOSCOPE", "shell_modes": shell_summary}, indent=2))
        return

    if len(specs) < 4:
        raise SystemExit("blind-haloscope requires at least 4 station streams (scales to 900+ stations via --auto-global or --stations-file)")

    max_par = max(2, int(getattr(args, "max_parallel", 28)))

    def _load_one_halo(sp_str: str) -> dict | None:
        parts = sp_str.lstrip("\ufeff").split(",", 2)
        if len(parts) != 3:
            raise SystemExit(f"Station spec must be 'lat,lon,path_or_uri': {sp_str}")
        sla, slo, src = float(parts[0]), float(parts[1]), parts[2].strip()
        is_live_uri = src.startswith(("kiwi://", "spyserver://", "http://", "https://"))
        try:
            if src.startswith("kiwi://"):
                u_kw = urllib.parse.urlparse(src)
                segs_kw = [x for x in u_kw.path.split("/") if x]
                f_k = float(segs_kw[0]) if segs_kw else (f_center_hz / 1000.0)
                d_s = float(segs_kw[1]) if len(segs_kw) > 1 else 9.0
                iq_k, fs_k, t0_k, gps_ok = capture_kiwisdr_iq(u_kw.hostname or "localhost", u_kw.port or 8073, f_k, d_s, return_gps_flag=True)  # type: ignore[misc]
                return {"lat": sla, "lon": slo, "iq": iq_k.astype(np.complex128), "fs": float(fs_k), "t0": float(t0_k), "has_gps": bool(gps_ok), "has_utc": bool(gps_ok), "f_hz": f_k * 1000.0}
            if (not is_live_uri) and pathlib.Path(src).suffix.lower() == ".json":
                dj = json.loads(pathlib.Path(src).read_text(encoding="utf-8-sig"))
                iq_v = np.asarray(dj["iq_real"], dtype=np.float64) + 1j * np.asarray(dj["iq_imag"], dtype=np.float64)
                return {
                    "lat": sla,
                    "lon": slo,
                    "iq": iq_v,
                    "fs": float(dj.get("rate_hz", def_fs)),
                    "t0": float(dj.get("t0_utc", ts_now)),
                    "has_gps": ("t0_utc" in dj),
                    "has_utc": ("t0_utc" in dj),
                    "f_hz": float(dj.get("freq_hz", f_center_hz)),
                }
            iq_v, fs_v, t0_v, uri_mhz = load_iq_source(src, default_rate_hz=def_fs)
            f_v = float(uri_mhz) * 1.0e6 if uri_mhz is not None else f_center_hz
            return {"lat": sla, "lon": slo, "iq": iq_v.astype(np.complex128), "fs": float(fs_v), "t0": float(t0_v), "has_gps": False, "has_utc": is_live_uri, "f_hz": f_v}
        except Exception:
            if is_live_uri:
                return None
            raise

    has_any_live = any(any(u in s for u in ("kiwi://", "spyserver://", "http://", "https://")) for s in specs)
    if has_any_live and len(specs) > max_par:
        # Multi-wave live planetary capture: deskew crystal nodes against 3 GPSDO anchors in each simultaneous wave
        anc_specs = specs[:3]
        rest_specs = specs[3:]
        step_w = max(1, max_par - len(anc_specs))
        wave_lists = [anc_specs + rest_specs[i : i + step_w] for i in range(0, len(rest_specs), step_w)]
    else:
        wave_lists = [specs]

    st_list: list[dict] = []
    for w_sp in wave_lists:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_par, len(w_sp))) as pool:
            w_got = [s for s in pool.map(_load_one_halo, w_sp) if s is not None]
        if len(w_got) >= 2:
            deskew_unlocked_streams(w_got)
        st_list.extend(w_got)
    if len(st_list) < 4:
        raise SystemExit(f"blind-haloscope requires at least 4 reachable stations (got {len(st_list)} of {len(specs)})")

    n_st = len(st_list)
    fs = float(st_list[0]["fs"])
    f_lo = float(args.freq_hz) if getattr(args, "freq_hz", None) is not None else float(st_list[0]["f_hz"])
    t_obs_utc = float(args.utc) if getattr(args, "utc", None) is not None else float(np.median([s["t0"] for s in st_list]))

    # Align common overlapping sample window when live streams or explicit-UTC JSON captures differ in start time
    t0_max = max(s["t0"] for s in st_list)
    t1_min = min(s["t0"] + len(s["iq"]) / s["fs"] for s in st_list)
    if all(s["has_utc"] for s in st_list) and (t1_min - t0_max >= (64.0 / fs)):
        n_common = int((t1_min - t0_max) * fs)
        iq_rows = []
        for s in st_list:
            i_off = max(0, int(round((t0_max - s["t0"]) * s["fs"])))
            seg = s["iq"][i_off : i_off + n_common]
            if len(seg) < n_common:
                seg = np.pad(seg, (0, n_common - len(seg)))
            iq_rows.append(seg)
        iq_mat = np.stack(iq_rows, axis=0)
    else:
        n_common = min(len(s["iq"]) for s in st_list)
        iq_mat = np.stack([s["iq"][:n_common] for s in st_list], axis=0)

    n_fft = int(getattr(args, "nfft", 0)) or min(1024, max(64, 1 << int(math.floor(math.log2(max(64, n_common // 16))))))
    m_blk = n_common // n_fft
    if m_blk < 4:
        n_fft = max(32, n_common // 4)
        m_blk = max(1, n_common // n_fft)
    t_int_s = (m_blk * n_fft) / fs
    df_enbw = 1.5 * (fs / float(n_fft))

    lats = np.array([s["lat"] for s in st_list], dtype=np.float64)
    lons = np.array([s["lon"] for s in st_list], dtype=np.float64)
    r_ecef = np.array([wgs84_ecef(float(la), float(lo)) for la, lo in zip(lats, lons)], dtype=np.float64)

    # O(N * M^2 * B) Gram-matrix cross-spectral Frobenius detector with per-station whitening & RFI spike capping
    win = np.hanning(n_fft)
    segs = iq_mat[:, : m_blk * n_fft].reshape(n_st, m_blk, n_fft) * win[None, None, :]
    xf = np.fft.fftshift(np.fft.fft(segs, axis=2), axes=2)
    f_bins = f_lo + np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / fs))
    psd_ii = np.mean(np.abs(xf) ** 2, axis=1)
    med_i = np.median(psd_ii, axis=1, keepdims=True) + 1e-18
    xw = xf / np.sqrt(med_i[:, None, :])
    bp_i = np.mean(np.abs(xw) ** 2, axis=1)
    med_array_b = np.median(bp_i, axis=0, keepdims=True) + 1e-12
    xw_clean = xw * np.minimum(1.0, np.sqrt((6.0 * med_array_b) / np.maximum(1e-12, bp_i)))[:, None, :]

    g_bmm = np.einsum("nmb,nkb->bmk", np.conj(xw_clean), xw_clean) / float(m_blk)
    f_off = np.real(np.einsum("bmk,bkm->b", g_bmm, g_bmm)) - np.sum(np.mean(np.abs(xw_clean) ** 2, axis=1) ** 2, axis=0)
    med_f = float(np.median(f_off))
    mad_f = float(np.median(np.abs(f_off - med_f))) * 1.4826 + 1e-12
    z_cross = (f_off - med_f) / mad_f
    b_pk = int(np.argmax(z_cross))
    z_pk = float(z_cross[b_pk])
    f_pk = float(f_bins[b_pk])
    med_single_snr = float(np.median(psd_ii[:, b_pk] / med_i[:, 0]) - 1.0) * math.sqrt(float(m_blk))

    # Hollow N x N cross-spectral matrix at candidate Compton line f_pk
    xb = xw_clean[:, :, b_pk]
    s_mat = (xb @ np.conj(xb.T)) / float(m_blk)
    s_hollow = s_mat.copy()
    np.fill_diagonal(s_hollow, 0.0)
    evals_h, evecs_h = np.linalg.eigh(s_hollow)
    v_top = evecs_h[:, int(np.argmax(evals_h))]
    n_part = float((np.sum(np.abs(v_top) ** 2) ** 2) / np.maximum(1e-18, np.sum(np.abs(v_top) ** 4)))

    # Standard Halo Model Gaussian de Broglie coherence kernel across all N*(N-1)/2 baselines
    iu, ju = np.triu_indices(n_st, k=1)
    n_baselines = len(iu)
    b_ij = r_ecef[iu] - r_ecef[ju]
    dist2_ij = np.sum(b_ij ** 2, axis=1)
    v0_1d = 220_000.0 / math.sqrt(2.0)
    k_vir = (2.0 * math.pi * max(1.0, abs(f_pk)) * v0_1d) / (C_MPS * C_MPS)
    r_coh_km = 1.0 / (max(1e-15, k_vir) * 1000.0)
    w_db = np.exp(-0.5 * (k_vir * k_vir) * dist2_ij)
    eff_baselines = float(np.sum(w_db * w_db))

    v_wind_pred = galactic_halo_wind_ecef(t_obs_utc)
    gain_wg, b_perp_st = chapman_transducer_gain(t_obs_utc, lats, lons, max(1.0, abs(f_pk)))
    # Effective capture area capped by physical wavelength squared / (4 pi)
    lam_em = C_MPS / max(1.0, abs(f_pk))
    a_eff_m2 = (lam_em * lam_em) / (4.0 * math.pi)
    p_noise_w = K_BOLTZ * t_sys_k * df_enbw

    # Compute 95% CL exclusion upper limits on kinetic mixing eps & Sikivie g_axion from baseline noise floor
    snr_95 = 1.96 / math.sqrt(max(1.0, float(m_blk) * eff_baselines))
    mean_g2 = float(np.mean(gain_wg ** 2))
    mean_gb2 = float(np.mean((gain_wg * b_perp_st) ** 2))
    k_em_pk = 2.0 * math.pi * max(1.0, abs(f_pk)) / C_MPS
    eps_95 = math.sqrt((snr_95 * p_noise_w) / max(1e-35, (2.0 / 3.0) * C_MPS * RHO_HALO_J_M3 * a_eff_m2 * mean_g2))
    g_95 = (k_em_pk / KAPPA_PER_G) * math.sqrt((2.0 * MU0_SI * snr_95 * p_noise_w) / max(1e-45, C_MPS * a_eff_m2 * mean_gb2))

    if z_pk < 6.0 or n_part < max(3.5, 0.18 * n_st):
        print(json.dumps({
            "mode": "MULTI_STATION_PLANETARY_HALOSCOPE",
            "stations_used": n_st,
            "baselines_total": n_baselines,
            "effective_coherent_baselines": round(eff_baselines, 2),
            "wavefront_regime": "LOCAL_UNCORRELATED_RFI",
            "candidate_freq_hz": round(f_pk, 4),
            "cross_spectral_z_sigma": round(z_pk, 2),
            "participation_stations": round(n_part, 2),
            "median_single_station_snr_sigma": round(med_single_snr, 2),
            "de_broglie_coherence_km": round(r_coh_km, 1),
            "eps_95cl_limit": float(f"{eps_95:.4e}"),
            "g_axion_95cl_gev_inv": float(f"{g_95:.4e}"),
            "shell_modes": shell_summary,
        }, indent=2))
        return

    # Scan 3D Halo Wind Ball (|v| <= 440 km/s) and refine continuous velocity vector v_wind
    vg1 = np.linspace(-400e3, 400e3, 17)
    vx, vy, vz = np.meshgrid(vg1, vg1, vg1, indexing="ij")
    v_ball = np.stack([vx.ravel(), vy.ravel(), vz.ravel()], axis=1)
    v_ball = v_ball[np.linalg.norm(v_ball, axis=1) <= 440e3]

    s_pairs = s_mat[iu, ju]
    pm = w_db >= 0.04
    if int(np.sum(pm)) < 6:
        pm = np.argsort(w_db)[::-1][: min(len(w_db), max(6, n_st))]
    sw_sub = s_pairs[pm] * w_db[pm]
    b_sub = b_ij[pm]
    ph_grid = (2.0 * math.pi * f_pk / (C_MPS * C_MPS)) * (b_sub @ v_ball.T)
    re_corr = np.real(sw_sub @ np.exp(1j * ph_grid))
    v_seed = v_ball[int(np.argmax(re_corr))]

    wt_nls = np.sqrt(np.abs(sw_sub))
    aph = np.angle(s_pairs[pm])
    sv = solve_nls(
        lambda vk: wt_nls * np.sin(0.5 * (aph + (2.0 * math.pi * f_pk / (C_MPS * C_MPS)) * (b_sub @ (vk * 1.0e3)))),
        v_seed * 1.0e-3,
        [-520.0, -520.0, -520.0],
        [+520.0, +520.0, +520.0],
        max_nfev=100,
    )
    vw_fit = sv.x * 1.0e3
    ph_f = (2.0 * math.pi * f_pk / (C_MPS * C_MPS)) * (b_sub @ vw_fit)
    cs_denom = float(np.sum(np.abs(s_pairs[pm]) * w_db[pm])) + 1e-18
    halo_coh = float(np.real(np.sum(sw_sub * np.exp(1j * ph_f))) / cs_denom)
    z_halo = float(np.real(np.sum(sw_sub * np.exp(1j * ph_f))) / math.sqrt(max(1e-18, (0.5 / float(m_blk)) * float(np.sum(w_db[pm] ** 2)))))
    v_mag = max(1.0, float(np.linalg.norm(vw_fit)))
    v_phase_c = C_MPS / v_mag
    cos_cygnus = float(np.dot(vw_fit, v_wind_pred) / (v_mag * float(np.linalg.norm(v_wind_pred))))
    cygnus_err_deg = math.degrees(math.acos(float(np.clip(cos_cygnus, -1.0, 1.0))))

    # Zero-DOF Standard Halo Model Cygnus coherence + narrowband Compton linewidth veto (rejects MSK broadcasts & 4-node aliasing)
    ph_shm = (2.0 * math.pi * f_pk / (C_MPS * C_MPS)) * (b_sub @ v_wind_pred)
    shm_coh = float(np.real(np.sum(sw_sub * np.exp(1j * ph_shm))) / cs_denom)
    s_diag = np.mean(np.abs(xw_clean) ** 2, axis=(0, 1))
    w_halo_bins = max(2, int(math.ceil((abs(f_pk) / Q_HALO) / max(1e-9, fs / float(n_fft)))))
    wings = np.concatenate([
        s_diag[max(0, b_pk - w_halo_bins - 12) : max(0, b_pk - w_halo_bins - 2)],
        s_diag[min(n_fft, b_pk + w_halo_bins + 3) : min(n_fft, b_pk + w_halo_bins + 13)],
    ])
    is_wideband_msk = (len(wings) >= 4) and (float(s_diag[b_pk]) > 1.5) and ((float(np.median(wings)) - 1.0) > 0.35 * (float(s_diag[b_pk]) - 1.0))

    is_dm = (
        (halo_coh >= 0.30)
        and (shm_coh >= 0.25)
        and (z_halo >= 8.0)
        and (n_part >= max(4.0, 0.30 * n_st))
        and (not is_wideband_msk)
    )
    regime = "DARK_MATTER_HALO_TRANSDUCER" if is_dm else "SUBLUMINAL_OR_LUMINAL_EM_WAVE"

    # Unbiased cross-spectral signal-to-noise ratio -> measured kinetic mixing eps & Sikivie g_axion
    snr_meas = max(0.0, float(np.real(np.sum(s_pairs[pm] * w_db[pm] * np.exp(1j * ph_f))) / max(1e-12, float(np.sum(w_db[pm] ** 2)))))
    eps_meas = math.sqrt((snr_meas * p_noise_w) / max(1e-35, (2.0 / 3.0) * C_MPS * RHO_HALO_J_M3 * a_eff_m2 * mean_g2)) if is_dm else None
    g_meas = (k_em_pk / KAPPA_PER_G) * math.sqrt((2.0 * MU0_SI * snr_meas * p_noise_w) / max(1e-45, C_MPS * a_eff_m2 * mean_gb2)) if is_dm else None
    mass_ev = HBAR_EV_S * 2.0 * math.pi * abs(f_pk)

    print(json.dumps({
        "mode": "MULTI_STATION_PLANETARY_HALOSCOPE",
        "stations_used": n_st,
        "baselines_total": n_baselines,
        "effective_coherent_baselines": round(eff_baselines, 2),
        "wavefront_regime": regime,
        "compton_freq_hz": round(f_pk, 4),
        "boson_mass_ev": float(f"{mass_ev:.6e}"),
        "boson_mass_nev": round(mass_ev * 1.0e9, 6),
        "de_broglie_coherence_km": round(r_coh_km, 1),
        "cross_spectral_z_sigma": round(z_pk, 2),
        "halo_kernel_z_sigma": round(z_halo, 2),
        "median_single_station_snr_sigma": round(med_single_snr, 2),
        "participation_stations": round(n_part, 2),
        "halo_phase_coherence": round(halo_coh, 4),
        "phase_velocity_over_c": round(v_phase_c, 1),
        "recovered_halo_wind_kms": round(v_mag / 1000.0, 2),
        "cygnus_apex_offset_deg": round(cygnus_err_deg, 2),
        "kinetic_mixing_eps": float(f"{eps_meas:.4e}") if eps_meas is not None else None,
        "axion_coupling_g_gev_inv": float(f"{g_meas:.4e}") if g_meas is not None else None,
        "eps_95cl_limit": float(f"{eps_95:.4e}"),
        "g_axion_95cl_gev_inv": float(f"{g_95:.4e}"),
        "shell_modes": shell_summary,
    }, indent=2))


def _restart_rtl_usb_device() -> str:
    """Restart a wedged RTL2832U (USB 0BDA:2838) through pnputil on Windows; requires an elevated token."""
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def cmd_coldstart_campaign(args: argparse.Namespace) -> None:
    """Run an autonomous multi-hour / 24-hour blind skywave and multi-plane LEO Doppler campaign."""
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_file = out_dir / "hf_diurnal.json"
    status_file = out_dir / "campaign_status.json"
    sol_file = out_dir / "live_solution.json"
    log_file = out_dir / "campaign.log"
    stop_file = out_dir / "STOP"

    def _log(msg: str) -> None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"[{stamp}] {msg}\n")

    # Windowless interpreters have no stderr; keep tracebacks and fatal faults on disk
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
    if hf_file.is_file():
        try:
            iono_epochs = json.loads(hf_file.read_text(encoding="utf-8")).get("ionosphere_epochs", [])
        except Exception:
            iono_epochs = []

    t_start = time.time()
    t_end = t_start + float(args.hours) * 3600.0
    hf_int_s = max(300.0, float(args.hf_interval_min) * 60.0)
    cl_int_s = max(2700.0, float(args.cluster_interval_hr) * 3600.0)
    cl_win_s = 2520.0  # 42-minute coplanar orbital window per scheduled plane
    f_leo = int(round(args.freq_mhz * 1e6))
    no_sats_camp = bool(getattr(args, "no_satellites", False))
    nat_only_camp = bool(getattr(args, "natural_only", False))
    last_ppm = float(args.ppm) if args.ppm is not None else 0.0

    next_hf_t = t_start
    cluster_idx = len({p.name.split("_")[1] for p in out_dir.glob("pass_c*_p*.json") if "_" in p.name})
    next_cl_start = t_start
    cl_passes_done = 0
    cooldown_until = 0.0
    last_solve_t = 0.0

    _log(f"Started coldstart-campaign hours={args.hours} hf_min={args.hf_interval_min} cl_hr={args.cluster_interval_hr} no_sats={no_sats_camp}")

    def _update_solution_and_status(force_solve: bool = False) -> None:
        nonlocal last_solve_t
        pass_paths = [] if no_sats_camp else sorted(out_dir.glob("pass_c*_p*.json"))
        now_s = time.time()
        ready_to_solve = hf_file.is_file() and ((len(iono_epochs) >= 4) if no_sats_camp else (len(pass_paths) >= 2))
        if ready_to_solve and (force_solve or (now_s - last_solve_t) >= 1800.0):
            try:
                buf_s = io.StringIO()
                with contextlib.redirect_stdout(buf_s):
                    cmd_blind_coldstart(argparse.Namespace(
                        survey_json=str(hf_file),
                        passes=[str(p) for p in pass_paths],
                        natural_only=nat_only_camp,
                        no_satellites=no_sats_camp,
                        no_pilot=bool(getattr(args, "no_pilot", False)),
                    ))
                sol_obj = json.loads(buf_s.getvalue())
                _atomic_write_json(sol_file, sol_obj)
                last_solve_t = now_s
                _log(
                    f"Updated live_solution.json: passes={len(pass_paths)} hf={len(iono_epochs)} "
                    f"map=({sol_obj.get('map_lat_deg')}, {sol_obj.get('map_lon_deg')}) "
                    f"hemi_p={sol_obj.get('hemisphere_probability')}"
                )
            except Exception as exc:
                _log(f"Solver update error: {exc}")
        try:
            _atomic_write_json(status_file, {
                "started_utc": round(t_start, 3),
                "target_end_utc": round(t_end, 3),
                "elapsed_hours": round((time.time() - t_start) / 3600.0, 3),
                "remaining_hours": round(max(0.0, t_end - time.time()) / 3600.0, 3),
                "hf_epochs_recorded": len(iono_epochs),
                "leo_passes_recorded": len(pass_paths),
                "clusters_completed": cluster_idx,
                "last_ppm": round(last_ppm, 5),
                "has_live_solution": sol_file.is_file(),
            })
        except Exception:
            _log("Status write error: " + traceback.format_exc().replace("\n", " | "))

    sdr_fail_streak = 0
    last_usb_reset = 0.0

    while time.time() < t_end:
        if stop_file.exists():
            _log("STOP file detected; exiting campaign cleanly.")
            break
        now = time.time()

        # 1) Periodic 8-band upper-HF diurnal skywave + celestial sweep (passive receiver only)
        if now >= next_hf_t:
            try:
                ep = _measure_hf_skywave_epoch(include_satellites=(not no_sats_camp), natural_only=nat_only_camp)
                iono_epochs.append(ep)
                _atomic_write_json(hf_file, {"ionosphere_epochs": iono_epochs})
                next_hf_t = max(now + 60.0, next_hf_t + hf_int_s)
                summary = [
                    (b["f_mhz"], b["p95_excess_db"], b.get("p99_excess_db"), b.get("bins_above_6db"))
                    for b in ep["bands"] if b["pll_locked"] and (b["p95_excess_db"] >= 2.0 or b.get("bins_above_6db", 0) >= 6)
                ]
                m50_n = ep.get("vhf_meteor_50m", {}).get("ping_frames_6db", 0)
                s137_n = ep.get("vhf_sso_137m", {}).get("moving_tracks", 0)
                s436_n = ep.get("uhf_sso_436m", {}).get("moving_tracks", 0)
                f1090_n = ep.get("lband_1090m", {}).get("frames_8s", 0)
                _log(f"Recorded epoch #{len(iono_epochs)}: hf_active={summary} m50={m50_n} sso137={s137_n} sso436={s436_n} p1090={f1090_n}")
                sdr_fail_streak = 0
                _update_solution_and_status(force_solve=False)
            except Exception as exc:
                _log(f"HF sweep error: {exc}")
                next_hf_t = now + 120.0
                sdr_fail_streak += 1
                if sdr_fail_streak >= 3 and (time.time() - last_usb_reset) >= 1800.0:
                    last_usb_reset = time.time()
                    _log(f"SDR failed {sdr_fail_streak} consecutive sweeps; restarting USB device: {_restart_rtl_usb_device()}")
            continue

        if no_sats_camp:
            time.sleep(max(1.0, min(30.0, min(t_end, next_hf_t) - time.time())))
            continue

        # 2) Advance to next multi-plane orbital cluster window when current 42-min window closes or hits 3 passes
        if now >= next_cl_start + cl_win_s or cl_passes_done >= 3:
            if cl_passes_done > 0:
                cluster_idx += 1
                _update_solution_and_status(force_solve=True)
            cl_passes_done = 0
            while next_cl_start + cl_win_s <= now or next_cl_start <= now:
                next_cl_start += cl_int_s
            _log(f"Next LEO plane window #{cluster_idx} in {(next_cl_start - now) / 60.0:.1f} min")

        # 3) Inside an active LEO cluster window (past post-pass cooldown), run a 4s passive L-band burst sentry
        if next_cl_start <= now < (next_cl_start + cl_win_s) and now >= cooldown_until:
            try:
                iq_p, ts_p = capture_iq(f_leo, 2_048_000, 49.6, 4.0, "sentry")
                sdr_fail_streak = 0
                probe_b = extract_lband_bursts(iq_p, ts_p, f_leo, 2_048_000)
                del iq_p
                best_snr = max((float(b["cw_snr_db"]) for b in probe_b), default=0.0)
                if len(probe_b) >= 3 and best_snr >= 16.0:
                    _log(f"Sentry triggered (n={len(probe_b)}, max_cw={best_snr:.1f}dB) -> capturing pass c{cluster_idx:02d}_p{cl_passes_done:02d}")
                    lock_path: pathlib.Path | None = None
                    pilots: list[dict] = []
                    bursts: list[dict] = list(probe_b)
                    try:
                        if args.allow_tx:
                            p_dev = find_flipper_port(args.port)
                            if args.serial_lock_dir:
                                ld = pathlib.Path(args.serial_lock_dir)
                                ld.mkdir(parents=True, exist_ok=True)
                                lock_path = ld / f"lock_{p_dev}.lock"
                                lock_path.write_text(str(time.time()), encoding="utf-8")

                            def _cap_with_fz(fz, sub):
                                p_list = [measure_flipper_pilot_once(fz, sub)]
                                b_list = list(probe_b)
                                for si in range(args.segments):
                                    time.sleep(0.18)
                                    iq_s, ts_s = capture_iq(f_leo, 2_048_000, 49.6, args.seg_seconds, f"cp_{si}")
                                    p_list.append(measure_flipper_pilot_once(fz, sub))
                                    b_list.extend(extract_lband_bursts(iq_s, ts_s, f_leo, 2_048_000))
                                    del iq_s
                                return p_list, b_list

                            pilots, bursts = with_pilot_session(True, None, p_dev, _cap_with_fz)
                            last_ppm = float(pilots[-1]["ppm"])
                        else:
                            raise RuntimeError("passive_ppm_mode")
                    except Exception as fz_exc:
                        if str(fz_exc) != "passive_ppm_mode":
                            _log(f"Pilot fallback to ppm={last_ppm:.4f} ({fz_exc})")
                        pw_camp = float(args.prewarm_seconds) if getattr(args, "prewarm_seconds", None) is not None else 35.0
                        if pw_camp > 0.0:
                            prewarm_receiver(f_leo, 2_048_000, 49.6, pw_camp)
                        pilots = [{"t": time.time(), "ppm": last_ppm}]
                        for si in range(args.segments):
                            time.sleep(0.02)
                            iq_s, ts_s = capture_iq(f_leo, 2_048_000, 49.6, args.seg_seconds, f"cp_{si}")
                            pilots.append({"t": time.time(), "ppm": last_ppm})
                            bursts.extend(extract_lband_bursts(iq_s, ts_s, f_leo, 2_048_000))
                            del iq_s
                    finally:
                        if lock_path is not None:
                            with contextlib.suppress(Exception):
                                lock_path.unlink()

                    bursts.sort(key=lambda x: float(x["t"]))
                    pass_out = out_dir / f"pass_c{cluster_idx:02d}_p{cl_passes_done:02d}.json"
                    _atomic_write_json(pass_out, {"leo_arc": {"pilots": pilots, "bursts": bursts}})
                    cl_passes_done += 1
                    cooldown_until = time.time() + 195.0
                    _log(f"Saved {pass_out.name}: bursts={len(bursts)} pilots={len(pilots)}")
                    _update_solution_and_status(force_solve=(cl_passes_done >= 2))
                    continue
            except Exception as exc:
                _log(f"Sentry/capture error: {exc}")
                sdr_fail_streak += 1
                if sdr_fail_streak >= 3 and (time.time() - last_usb_reset) >= 1800.0:
                    last_usb_reset = time.time()
                    _log(f"SDR failed {sdr_fail_streak} consecutive captures; restarting USB device: {_restart_rtl_usb_device()}")

        next_wake = min(t_end, next_hf_t)
        if next_cl_start <= now < (next_cl_start + cl_win_s):
            next_wake = min(next_wake, max(now + 22.0, cooldown_until))
        else:
            next_wake = min(next_wake, next_cl_start)
        time.sleep(max(1.0, min(30.0, next_wake - time.time())))

    _update_solution_and_status(force_solve=True)
    _log("Completed coldstart-campaign.")
    with contextlib.suppress(Exception):
        print(status_file.read_text(encoding="utf-8"))


def cmd_selftest(_args: argparse.Namespace) -> None:
    """Hardware-free verification of zero-constant FDMA fusion, orbital gravimetry, and 4-site global Chapman cold-start."""
    rng = np.random.default_rng(42)
    f_ref = 1_626_416_666.67

    # 1) Single-pass multi-channel Keplerian gravimetry test (bursts interleaved across 3 unknown FDMA channels)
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

    # 2) Four-site zero-geography cold-start suite synthesized from the 24-hour spherical Chapman ODE:
    #    Includes dusk across North America, Europe (descending), Southern Hemisphere NZ (1,050 km N=12),
    #    PLUS broad-daylight mid-morning Tokyo (09:20-09:50 JST = 00:20-00:50 UTC, rising MUF ~ 29.8 MHz)!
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
        {
            "site": "Socorro_NorthAmerica_Dusk_780km_11Pearls",
            "lat": 34.08, "lon": -107.62,
            "t1": 1_704_329_400.0, "t2": 1_704_331_200.0, "t_aux": 1_704_288_000.0,
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
        },
        {
            "site": "Munich_Europe_Descending_Dusk_780km_11Pearls",
            "lat": 48.14, "lon": 11.58,
            "t1": 1_700_063_400.0, "t2": 1_700_065_200.0, "t_aux": 1_700_024_400.0,
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": True,
        },
        {
            "site": "Wellington_SouthHemisphere_1050km_12Pearls",
            "lat": -41.29, "lon": 174.78,
            "t1": 1_704_359_400.0, "t2": 1_704_361_500.0, "t_aux": 1_704_316_200.0,
            "n_pearls": 12, "h_km": 1050.0, "inc_deg": 87.9, "descending": False,
        },
        {
            "site": "Tokyo_Daytime_MidMorning_550km_53deg_11Pearls",
            "lat": 35.68, "lon": 139.69,
            "t1": 1_704_327_600.0, "t2": 1_704_329_400.0,
            "t_aux": 1_704_360_000.0,
            "n_pearls": 11, "h_km": 550.0, "inc_deg": 53.0, "descending": False,
        },
        {
            "site": "Santiago_MultiPlane_2WalkerClusters_780km_11Pearls",
            "lat": -33.45, "lon": -70.67,
            "t1": 1_704_325_800.0, "t2": 1_704_327_600.0,
            "t_aux": 1_704_293_400.0,
            "t_plane2": 1_704_340_200.0,
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
        },
        {
            "site": "Denver_IndoorWhip_HFDeaf_MultiBandFusion_780km_11Pearls",
            "lat": 39.74, "lon": -104.99,
            "t1": 1_704_315_000.0, "t2": 1_704_316_800.0,
            "t_aux": 1_704_358_200.0,
            "hf_deaf_multiband": True,
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
        },
        {
            "site": "Boulder_Equinox_ZeroSatellite_ZeroCrystal_PureNaturalSky",
            "lat": 40.01, "lon": -105.27,
            "t1": 1_710_921_600.0, "t2": 1_710_923_400.0, "t_aux": 1_710_964_800.0,
            "no_satellites": True, "natural_only": True, "hf_active_24h": True,
            "n_pearls": 0, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
        },
        {
            "site": "Hobart_PureGalacticAndMeteor_HFDeaf_ZeroSatellite_ZeroCrystal",
            "lat": -42.88, "lon": 147.33,
            "t1": 1_704_315_000.0, "t2": 1_704_316_800.0, "t_aux": 1_704_358_200.0,
            "no_satellites": True, "natural_only": True, "hf_active_24h": False,
            "n_pearls": 0, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
        },
        {
            "site": "Lisbon_CrystalFree_NoPilot_ThermalRamp_780km_11Pearls",
            "lat": 38.72, "lon": -9.14,
            "t1": 1_704_301_200.0, "t2": 1_704_303_000.0, "t_aux": 1_704_265_200.0,
            "no_pilot": True, "thermal_drift_hz_s": 3.2, "uncal_offset_hz": 54_000.0,
            "n_pearls": 11, "h_km": 780.0, "inc_deg": 86.4, "descending": False,
        },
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
                a_orb = WGS84_A + c["h_km"] * 1000.0
                n_b = math.sqrt(GM_EARTH / (a_orb ** 3))
                inc_r = math.radians(c["inc_deg"])
                ci_b = math.cos(inc_r)
                gam_b = 0.5 * WGS84_J2 * ((WGS84_A / a_orb) ** 2)
                om_syn = n_b * (1.0 + 3.0 * gam_b * (4.0 * ci_b * ci_b - 1.0))
                raan_dot_syn = -3.0 * gam_b * n_b * ci_b
                t_pearl = 2.0 * math.pi / om_syn / c["n_pearls"]
                lat_r = math.radians(c["lat"])
                lam0_s = math.asin(float(np.clip(math.tan(lat_r) / math.tan(inc_r), -0.96, 0.96)))
                u0_s = math.atan2(
                    math.cos(lat_r) * math.cos(inc_r) * math.sin(lam0_s) + math.sin(lat_r) * math.sin(inc_r),
                    math.cos(lat_r) * math.cos(lam0_s),
                )
                u0_base = (math.pi - u0_s) if c["descending"] else u0_s
                raan_base = (math.pi + lam0_s - 0.04) if c["descending"] else (-lam0_s + 0.04)
                plane_starts = [(c["t1"], raan_base, u0_base)]
                if "t_plane2" in c:
                    plane_starts.append((c["t_plane2"], raan_base + 0.03, u0_base + 0.17))
                th_drift = float(c.get("thermal_drift_hz_s", 0.0))
                uncal_df = float(c.get("uncal_offset_hz", 0.0))
                for p_idx, (t_p0, r_b_p, u_b_p) in enumerate(plane_starts):
                    for idx_m, m_slot in enumerate([0, 2, 5]):
                        du = -m_slot * (2.0 * math.pi / c["n_pearls"])
                        t_center_m = m_slot * t_pearl / max(0.85, 1.0 - ((OMEGA_EARTH - raan_dot_syn) * math.cos(inc_r)) / om_syn)
                        t_rel = t_center_m + np.linspace(-75.0, 80.0, 38)
                        fp, _ = eci_rotating_doppler(t_rel, u_b_p + du, r_b_p, c["h_km"], -1500.0 + uncal_df + 350.0 * idx_m - 220.0 * p_idx, f_ref, c["lat"], inc_deg=c["inc_deg"])
                        fp_drifted = fp + th_drift * (t_rel - float(np.mean(t_rel)))
                        pf = pathlib.Path(td) / f"p{p_idx}_{idx_m}.json"
                        pf.write_text(json.dumps({
                            "pilots": ([] if no_pilot_c else [{"t": t_p0, "ppm": 0.0}, {"t": t_p0 + 5000.0, "ppm": 0.0}]),
                            "bursts": [
                                {"t": float(t_p0 + tv), "f_raw_hz": float(fv * ch_mult[k % 2] + rng.normal(0.0, 8.0))}
                                for k, (tv, fv) in enumerate(zip(t_rel, fp_drifted))
                            ],
                        }), encoding="utf-8")
                        pass_files.append(str(pf))
            sf = pathlib.Path(td) / "survey.json"
            if no_sats_c:
                # Synthesize 24h pure natural sky survey (zero satellites, zero 1,090 MHz, arbitrary uncalibrated crystal)
                ep_list = []
                i_lat_st = int(np.argmin(np.abs(lats_st - c["lat"])))
                sl_st = math.sin(math.radians(c["lat"]))
                cl_st = math.cos(math.radians(c["lat"]))
                for k_hr in range(0, 24, 2 if c.get("hf_active_24h") else 1):
                    ts_e = c["t1"] + k_hr * 3600.0
                    gmst_r, ra_s, s_ds, s_da, *_ = j2000_solar_gmst(ts_e)
                    gmst_r, ra_s, s_ds, s_da = float(gmst_r), float(ra_s), float(s_ds), float(s_da)
                    tau_loc = gmst_r + math.radians(c["lon"]) - ra_s + math.pi
                    c_ds = math.sqrt(max(0.0, 1.0 - s_ds * s_ds))
                    c_da = math.sqrt(max(0.0, 1.0 - s_da * s_da))
                    sh_a = max(0.0, sl_st * s_da + cl_st * c_da * math.cos(tau_loc - 0.5 * math.pi))
                    sh_s = max(0.0, sl_st * s_ds + cl_st * c_ds * math.cos(tau_loc - math.pi))
                    m50 = int(rng.poisson(max(0.3, 1.2 + 9.5 * (0.72 * sh_a + 0.28 * sh_s))))
                    lst_loc = (gmst_r + math.radians(c["lon"])) % (2.0 * math.pi)
                    t_gal = float(np.interp(lst_loc, lst_grid_st, t_ant_map_st[i_lat_st], period=2.0 * math.pi))
                    diff_gal = 10.0 * math.log10(1.0 + 0.85 * t_gal) - 10.8 + float(rng.normal(0.0, 0.07))
                    if c.get("hf_active_24h"):
                        bands_e = _synth_chapman_epoch(ts_e, c["lat"], c["lon"])["bands"]
                    else:
                        bands_e = [{"f_mhz": fm, "floor_db": 55.0, "pll_locked": True, "p95_excess_db": 0.45, "p99_excess_db": 0.75, "bins_above_6db": 0} for fm in band_grid]
                    ep_list.append({
                        "utc": ts_e,
                        "bands": bands_e,
                        "vhf_meteor_50m": {"ping_frames_6db": m50, "max_ping_db": 8.2},
                        "galactic_dicke": {"fl_49_db": round(56.0 + diff_gal, 3), "fl_446_db": 56.0, "diff_db": round(diff_gal, 3)},
                    })
                sf.write_text(json.dumps({"ionosphere_epochs": ep_list}), encoding="utf-8")
            elif c.get("hf_deaf_multiband"):
                ep_list = []
                for k_hr in range(20):
                    ts_e = c["t1"] + k_hr * 3600.0
                    tau_loc = float(local_solar_hour_angle(ts_e, c["lon"]))
                    g_a = 0.80 * math.cos(tau_loc - (14.0 / 12.0) * math.pi) - 0.20 * math.cos(2.0 * (tau_loc - (3.25 / 12.0) * math.pi))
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
                sf.write_text(json.dumps({
                    "ionosphere_epochs": [
                        _synth_chapman_epoch(c["t_aux"], c["lat"], c["lon"]),
                        _synth_chapman_epoch(c["t1"], c["lat"], c["lon"]),
                        _synth_chapman_epoch(c["t2"], c["lat"], c["lon"]),
                    ],
                }), encoding="utf-8")
            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                cmd_blind_coldstart(argparse.Namespace(
                    survey_json=str(sf),
                    passes=pass_files,
                    natural_only=nat_only_c,
                    no_satellites=no_sats_c,
                    no_pilot=no_pilot_c,
                ))
            bc = json.loads(buf_out.getvalue())

        dlon = abs(((bc["map_lon_deg"] - c["lon"] + 180.0) % 360.0) - 180.0)
        dlat = abs(bc["map_lat_deg"] - c["lat"])
        if no_sats_c:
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

    # 3) Verify blind-clock (GPS/NTP blackout UTC recovery) and blind-origin (SSO spacecraft + OTH shortwave skywave locator)
    with tempfile.TemporaryDirectory(prefix="bf_inv_") as td_inv:
        # 3a) Blackout UTC clock test: corrupt receiver clock by -19,380.0s (-5h 23m) at (+39.74, -104.99) with a 137.5 MHz SSO S-curve + Chapman
        true_t0 = 1_704_316_200.0  # ~21:10 UTC = 14:10 LST afternoon in Denver, or let's synthesize an evening 20:45 LTAN ascending SSO arc!
        clk_err_s = -19_380.0  # corrupted local clock is 5h 23m behind UTC
        # Find UTC near 20:20 LST in Denver (-104.99 deg = -7.00h): 20:20 + 7:00 = 03:20 UTC -> 1_704_338_400.0
        t_sso_true = 1_704_338_400.0
        lr_d, ir_d = math.radians(39.74), math.radians(98.7)
        lam_d = math.asin(math.tan(lr_d) / math.tan(ir_d))
        u0_d = math.atan2(math.cos(lr_d) * math.cos(ir_d) * math.sin(lam_d) + math.sin(lr_d) * math.sin(ir_d), math.cos(lr_d) * math.cos(lam_d))
        t_arc_s = np.linspace(0.0, 50.0, 35)
        f_sso_syn, _ = eci_rotating_doppler(t_arc_s, u0_d - 0.02, -lam_d, 825.0, 420.0, 137_500_000.0, 39.74, inc_deg=98.7)
        clk_eps = []
        for k_h in range(0, 16, 2):
            ts_true = 1_704_309_600.0 + k_h * 3600.0
            ep_c = _synth_chapman_epoch(ts_true, 39.74, -104.99)
            ep_c["utc"] = ts_true + clk_err_s
            if k_h == 8:
                ep_c["vhf_sso_137m"] = {
                    "moving_tracks": 1,
                    "best_snr_db": 12.5,
                    "df_dt_hz_s": -32.0,
                    "sso_arc": {
                        "t_utc": [float(t_sso_true + clk_err_s + tv) for tv in t_arc_s],
                        "f_hz": [float(fv + rng.normal(0.0, 3.5)) for fv in f_sso_syn],
                    },
                }
            clk_eps.append(ep_c)
        p_clk_f = pathlib.Path(td_inv) / "clk.json"
        p_clk_f.write_text(json.dumps({"ionosphere_epochs": clk_eps}), encoding="utf-8")
        b_clk = io.StringIO()
        with contextlib.redirect_stdout(b_clk):
            cmd_blind_clock(argparse.Namespace(survey_json=str(p_clk_f), passes=[], lat=39.74, lon=-104.99, no_satellites=False, natural_only=False, reference_date=""))
        res_clk = json.loads(b_clk.getvalue())
        clk_err_resid = abs(float(res_clk["map_clock_offset_seconds"]) - (-clk_err_s))
        ok_clock = clk_err_resid <= 600.0

        # 3b) blind-origin orbital test: uncataloged 436.75 MHz Sun-Synchronous CubeSat (h=540 km, i=97.55 deg) over (+48.14, +11.58)
        lr_m, ir_m = math.radians(48.14), math.radians(97.55)
        lam_m = math.asin(math.tan(lr_m) / math.tan(ir_m))
        u0_m = math.atan2(math.cos(lr_m) * math.cos(ir_m) * math.sin(lam_m) + math.sin(lr_m) * math.sin(ir_m), math.cos(lr_m) * math.cos(lam_m))
        t_c_arc = np.linspace(-90.0, 90.0, 60)
        f_cube, _ = eci_rotating_doppler(t_c_arc, u0_m, -lam_m + 0.06, 540.0, 1200.0, 436_750_000.0, 48.14, inc_deg=97.55)
        p_ori_sat = pathlib.Path(td_inv) / "ori_sat.json"
        p_ori_sat.write_text(json.dumps({
            "sso_arc": {"t_utc": [float(1_704_320_000.0 + tv) for tv in t_c_arc], "f_hz": [float(fv + rng.normal(0.0, 2.5)) for fv in f_cube]},
        }), encoding="utf-8")
        b_osat = io.StringIO()
        with contextlib.redirect_stdout(b_osat):
            cmd_blind_origin(argparse.Namespace(input_file=str(p_ori_sat), lat=48.14, lon=11.58, freq_mhz=None, rate_hz=2_048_000, no_pilot=False))
        res_osat = json.loads(b_osat.getvalue())
        ok_ori_sat = (
            res_osat["classification"] == "SPACEBORNE_ORBITAL"
            and res_osat["orbital_regime"] == "SUN_SYNCHRONOUS_LEO"
            and abs(float(res_osat["altitude_km"]) - 540.0) <= 65.0
            and abs(float(res_osat["subsat_tca_lat_deg"]) - 48.14) <= 2.0
        )

        # 3c) blind-origin OTH skywave test: unknown 26.8 MHz terrestrial HF emitter at D=1,650 km due East (az=90 deg) of (+34.08, -107.62)
        r_e0, r_i0 = MEAN_EARTH_R_KM, MEAN_EARTH_R_KM + F2_PEAK_KM
        th_sw = 1650.0 / r_e0
        s1_sw = math.sqrt(r_e0 ** 2 + r_i0 ** 2 - 2.0 * r_e0 * r_i0 * math.cos(0.5 * th_sw))
        s2_sw = math.sqrt(r_e0 ** 2 + r_i0 ** 2 - 2.0 * r_e0 * r_i0 * math.cos(0.25 * th_sw))
        dtau_true_ms = ((4.0 * s2_sw - 2.0 * s1_sw) / C_KMS) * 1000.0
        # Midpoint at D/2 = 825 km and transmitter at D = 1,650 km along az=90 deg from (34.08, -107.62)
        lat_mid, lon_mid = great_circle_destination(34.08, -107.62, 825.0, 90.0)
        lat_tx_true, lon_tx_true = great_circle_destination(34.08, -107.62, 1650.0, 90.0)
        sin_inc_sw = (r_e0 * math.sin(0.5 * th_sw)) / s1_sw
        ob_sw = (1.0 / math.sqrt(1.0 - sin_inc_sw ** 2)) / (1.0 / math.sqrt(1.0 - ((r_e0 * math.cos(math.radians(12.0))) / r_i0) ** 2))
        sw_eps = []
        for k_h in range(24):
            ts_w = 1_704_300_000.0 + k_h * 3600.0
            m_mid = float(chapman_muf_grid(ts_w, np.array([lat_mid]), np.array([lon_mid]))[0][0, 0]) * ob_sw
            sw_eps.append({"utc": ts_w, "open": bool(m_mid >= 26.8)})
        p_ori_sw = pathlib.Path(td_inv) / "ori_sw.json"
        p_ori_sw.write_text(json.dumps({
            "hf_skywave": {"f_mhz": 26.8, "multipath_delay_ms": round(dtau_true_ms, 4), "epochs": sw_eps},
        }), encoding="utf-8")
        b_osw = io.StringIO()
        with contextlib.redirect_stdout(b_osw):
            cmd_blind_origin(argparse.Namespace(input_file=str(p_ori_sw), lat=34.08, lon=-107.62, freq_mhz=None, rate_hz=2_048_000, no_pilot=True))
        res_osw = json.loads(b_osw.getvalue())
        ok_ori_sw = (
            res_osw["classification"] == "SKYWAVE_OTH_TERRESTRIAL"
            and abs(float(res_osw["estimated_range_km"]) - 1650.0) <= 120.0
            and abs(float(res_osw["estimated_origin_lat_deg"]) - lat_tx_true) <= 3.6
            and abs(((float(res_osw["estimated_origin_lon_deg"]) - lon_tx_true + 180.0) % 360.0) - 180.0) <= 3.6
        )

        # 3d) blind-array verification: (i) extrasolar plane-wave parallax sieve, (ii) dark terrestrial TDOA, (iii) 6-DOF live thruster burn
        st_coords = [(38.43, -79.84), (53.23, -2.30), (35.24, -116.79), (18.34, -66.75)]
        fs_arr = 20_000.0
        n_arr = 8000
        base_burst = np.zeros(n_arr, dtype=np.float64)
        for pk_i, amp_i in [(3600, 14.0), (3950, 9.5), (4420, 12.0)]:
            u_t = (np.arange(n_arr) - pk_i) / 14.0
            base_burst += amp_i * np.exp(-0.5 * u_t * u_t)

        # (i) Extrasolar transient at J2000 (RA = 83.63 deg, Dec = +22.01 deg) across 4 unlocked continental receivers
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
            # Multiply by random unlocked local oscillator phase + arbitrary station gain + thermal noise
            gain_k = 0.4 + 2.5 * idx_k
            sig_k = gain_k * (np.sqrt(env_k + 0.2) * np.exp(1j * (2.0 * math.pi * (410.0 * idx_k) * t_grid_a + rng.uniform(0, 6.28))) + 0.15 * (rng.normal(size=n_arr) + 1j * rng.normal(size=n_arr)))
            p_k = pathlib.Path(td_inv) / f"pw_{idx_k}.cf32"
            sig_k.astype(np.complex64).tofile(p_k)
            p_j = pathlib.Path(td_inv) / f"pw_{idx_k}.json"
            p_j.write_text(json.dumps({"t0_utc": t0_arr, "rate_hz": fs_arr, "envelope": (np.abs(sig_k) ** 2).tolist()}), encoding="utf-8")
            pw_specs.append(f"{la},{lo},{p_j}")
        b_apw = io.StringIO()
        with contextlib.redirect_stdout(b_apw):
            cmd_blind_array(argparse.Namespace(stations=pw_specs, satnogs_obs=None, freq_mhz=None, rate_hz=int(fs_arr)))
        res_apw = json.loads(b_apw.getvalue())
        ok_arr_pw = (
            res_apw["wavefront_regime"] == "EXTRASOLAR_PLANE_WAVE"
            and abs(((float(res_apw["ra_j2000_deg"]) - 83.63 + 180.0) % 360.0) - 180.0) <= 2.0
            and abs(float(res_apw["dec_j2000_deg"]) - 22.01) <= 2.0
        )

        # (ii) Dark terrestrial emitter at (+36.20, -95.90) via curved-wavefront HBT TDOA
        p_tx_e = wgs84_ecef(36.20, -95.90, 0.0)
        d0_e = float(np.linalg.norm(r_arr[0] - p_tx_e))
        tr_specs = []
        for idx_k, ((la, lo), rk) in enumerate(zip(st_coords, r_arr)):
            dt_k = (float(np.linalg.norm(rk - p_tx_e)) - d0_e) / C_MPS
            env_k = np.interp(t_grid_a - dt_k, t_grid_a, base_burst, left=0.0, right=0.0) + rng.normal(0.0, 0.25, size=n_arr)
            p_j = pathlib.Path(td_inv) / f"tr_{idx_k}.json"
            p_j.write_text(json.dumps({"t0_utc": t0_arr, "rate_hz": fs_arr, "envelope": env_k.tolist()}), encoding="utf-8")
            tr_specs.append(f"{la},{lo},{p_j}")
        b_atr = io.StringIO()
        with contextlib.redirect_stdout(b_atr):
            cmd_blind_array(argparse.Namespace(stations=tr_specs, satnogs_obs=None, freq_mhz=None, rate_hz=int(fs_arr)))
        res_atr = json.loads(b_atr.getvalue())
        ok_arr_tr = (
            res_atr["wavefront_regime"] == "TERRESTRIAL_EMITTER"
            and abs(float(res_atr["origin_lat_deg"]) - 36.20) <= 0.8
            and abs(float(res_atr["origin_lon_deg"]) - (-95.90)) <= 0.8
        )

        # (iii) Multi-station 6-DOF FDOA tracking a maneuvering LEO spacecraft executing a +25.0 m/s mid-pass thruster burn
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
            rx = rk0[0] * np.cos(th_v) - rk0[1] * np.sin(th_v)
            ry = rk0[0] * np.sin(th_v) + rk0[1] * np.cos(th_v)
            r_ob = np.stack([rx, ry, np.full_like(tau_m_v, rk0[2])], axis=1)
            v_ob = np.stack([-OMEGA_EARTH * ry, OMEGA_EARTH * rx, np.zeros_like(tau_m_v)], axis=1)
            tc = tau_m_v[:, None]
            wv_t = 0.5 * (1.0 + np.tanh(tc / 4.0))
            wr_t = 0.5 * (tc + 4.0 * np.log(np.cosh(tc / 4.0)))
            rs = r_mid_m[None, :] + v_mid_m[None, :] * tc + 0.5 * g_m0[None, :] * (tc ** 2) + (1.0 / 6.0) * j_m0[None, :] * (tc ** 3) + wr_t * dv_burn_true[None, :]
            vs = v_mid_m[None, :] + g_m0[None, :] * tc + 0.5 * j_m0[None, :] * (tc ** 2) + wv_t * dv_burn_true[None, :]
            rd = np.sum((rs - r_ob) * (vs - v_ob), axis=1) / np.linalg.norm(rs - r_ob, axis=1)
            fk_sim = f0_m * (1.0 - rd / C_MPS) + 18_000.0 * idx_k + rng.normal(0.0, 1.5, size=len(tau_m_v))
            p_f = pathlib.Path(td_inv) / f"fd_{idx_k}.json"
            p_f.write_text(json.dumps({"f_nom_hz": f0_m, "track": [{"t": float(t0_arr + tv), "f_hz": float(fv)} for tv, fv in zip(tau_m_v, fk_sim)]}), encoding="utf-8")
            fdoa_specs.append(f"{la},{lo},{p_f}")
        b_afd = io.StringIO()
        with contextlib.redirect_stdout(b_afd):
            cmd_blind_array(argparse.Namespace(stations=fdoa_specs, satnogs_obs=None, freq_mhz=1626.25, rate_hz=48000))
        res_afd = json.loads(b_afd.getvalue())
        ok_arr_fd = (
            res_afd["maneuver_detected"] is True
            and abs(float(res_afd["altitude_km"]) - 620.0) <= 15.0
            and abs(float(res_afd["estimated_delta_v_mps"]) - 25.0) <= 3.5
        )

        # 3e) blind-sense verification: (i) coastal 14.0 MHz Bragg ocean current (+0.65 m/s) & (ii) 4-station ionospheric N-wave shockwave
        fs_oc = 200.0
        t_oc = np.arange(int(64.0 * fs_oc), dtype=np.float64) / fs_oc
        f_rf_oc = 14_000_000.0
        f_b_true = math.sqrt(9.80665 * f_rf_oc / (math.pi * C_MPS))
        df_c_true = 2.0 * f_rf_oc * (0.65 / C_MPS)
        iq_oc = (
            8.0 * np.exp(2j * math.pi * 12.4 * t_oc)
            + 1.6 * np.exp(2j * math.pi * (12.4 + f_b_true + df_c_true) * t_oc)
            + 0.7 * np.exp(2j * math.pi * (12.4 - f_b_true + df_c_true) * t_oc)
            + 0.08 * (rng.normal(size=len(t_oc)) + 1j * rng.normal(size=len(t_oc)))
        )
        p_oc = pathlib.Path(td_inv) / "ocean.cf32"
        iq_oc.astype(np.complex64).tofile(p_oc)
        b_soc = io.StringIO()
        with contextlib.redirect_stdout(b_soc):
            cmd_blind_sense(argparse.Namespace(iq_file=str(p_oc), freq_mhz=14.0, rate_hz=int(fs_oc), shock_stations=None))
        res_soc = json.loads(b_soc.getvalue())
        ok_sense_oc = abs(float(res_soc["radial_ocean_current_mps"]) - 0.65) <= 0.12 and float(res_soc["approaching_to_receding_db"]) > 3.0

        ep_lat_t, ep_lon_t, t_airburst, v_agw_t = 19.40, -155.30, 1_704_310_000.0, 0.54
        sh_st = [(21.31, -157.86), (19.72, -155.08), (22.09, -159.52), (20.79, -156.33)]
        t_sh_v = np.linspace(0.0, 1800.0, 901)
        sh_specs = []
        for idx_k, (sla, slo) in enumerate(sh_st):
            d_s = geodesic_distance_km(ep_lat_t, ep_lon_t, sla, slo)
            t_arr_k = math.hypot(d_s, 250.0) / v_agw_t
            u_nw = (t_sh_v - t_arr_k) / 28.0
            f_nw = 15_000_000.0 - 2.4 * u_nw * np.exp(-0.5 * u_nw * u_nw) + rng.normal(0.0, 0.08, size=len(t_sh_v))
            p_sh = pathlib.Path(td_inv) / f"sh_{idx_k}.json"
            p_sh.write_text(json.dumps({"f_nom_hz": 15e6, "track": [{"t": float(t_airburst + tv), "f_hz": float(fv)} for tv, fv in zip(t_sh_v, f_nw)]}), encoding="utf-8")
            sh_specs.append(f"{sla},{slo},{p_sh}")
        b_ssh = io.StringIO()
        with contextlib.redirect_stdout(b_ssh):
            cmd_blind_sense(argparse.Namespace(iq_file=None, freq_mhz=None, rate_hz=48000, shock_stations=sh_specs, flare_stations=None))
        res_ssh = json.loads(b_ssh.getvalue())
        ok_sense_sh = (
            abs(float(res_ssh["epicenter_lat_deg"]) - ep_lat_t) <= 0.6
            and abs(float(res_ssh["epicenter_lon_deg"]) - ep_lon_t) <= 0.6
            and abs(float(res_ssh["propagation_speed_mps"]) - 540.0) <= 45.0
        )

        # (iii) blind-sense --flare-stations: dayside M5.0 solar X-ray flare at sub-solar (+12.0, -45.0), t = 1_704_320_600.0
        fl_zen_la, fl_zen_lo, t_fl_x = 12.0, -45.0, 1_704_320_600.0
        a10_true = 11500.0 * math.sqrt(5.0e-5)  # M5.0 GOES 1-8A flux -> ~81.3 dB at 10 MHz sub-solar zenith
        s_sun_v = np.array([
            math.cos(math.radians(fl_zen_la)) * math.cos(math.radians(fl_zen_lo)),
            math.cos(math.radians(fl_zen_la)) * math.sin(math.radians(fl_zen_lo)),
            math.sin(math.radians(fl_zen_la)),
        ])
        fl_sts = [(-8.05, -34.88, 15.0), (14.72, -17.46, 18.0), (28.46, -16.25, 14.0), (38.72, -9.14, 12.0), (18.47, -66.11, 21.0), (35.68, 139.69, 15.0)]
        t_fl_grid = t_fl_x + np.linspace(-480.0, 480.0, 97)
        fl_specs = []
        for idx_f, (sla, slo, fm_s) in enumerate(fl_sts):
            u_s = np.array([math.cos(math.radians(sla)) * math.cos(math.radians(slo)), math.cos(math.radians(sla)) * math.sin(math.radians(slo)), math.sin(math.radians(sla))])
            cz_s = max(0.0, float(np.dot(u_s, s_sun_v))) ** 0.75
            drop_f = a10_true * cz_s * ((10.0 / fm_s) ** 2)
            prof_f = np.where(t_fl_grid >= t_fl_x, -drop_f * np.exp(-(t_fl_grid - t_fl_x) / 420.0), 0.0)
            pwr_f = -55.0 + prof_f + rng.normal(0.0, 0.12, size=len(t_fl_grid))
            p_fl = pathlib.Path(td_inv) / f"fl_{idx_f}.json"
            p_fl.write_text(json.dumps({"f_mhz": fm_s, "samples": [{"t": float(tv), "floor_db": float(pv)} for tv, pv in zip(t_fl_grid, pwr_f)]}), encoding="utf-8")
            fl_specs.append(f"{sla},{slo},{p_fl}")
        b_sfl = io.StringIO()
        with contextlib.redirect_stdout(b_sfl):
            cmd_blind_sense(argparse.Namespace(iq_file=None, freq_mhz=None, rate_hz=48000, shock_stations=None, flare_stations=fl_specs))
        res_sfl = json.loads(b_sfl.getvalue())
        ok_sense_fl = (
            abs(float(res_sfl["flare_onset_utc"]) - t_fl_x) <= 20.0
            and geodesic_distance_km(float(res_sfl["subsolar_lat_deg"]), float(res_sfl["subsolar_lon_deg"]), fl_zen_la, fl_zen_lo) <= 350.0
            and abs(float(res_sfl["flare_decay_tau_seconds"]) - 420.0) <= 60.0
            and str(res_sfl["estimated_goes_class"]).startswith("M")
        )

        # 3f) blind-audit verification: flag spoofed London claim (+51.50, -0.12) & -7,200s tampered clock on Socorro station (+34.08, -107.62)
        aud_t1, aud_t2, aud_ta = 1_704_329_400.0, 1_704_331_200.0, 1_704_288_000.0
        aud_skew = -7200.0
        aud_sf = pathlib.Path(td_inv) / "aud_survey.json"
        aud_eps = []
        for ts_a in (aud_ta, aud_t1, aud_t2):
            ep_a = _synth_chapman_epoch(ts_a, 34.08, -107.62)
            ep_a["utc"] = ts_a + aud_skew
            aud_eps.append(ep_a)
        aud_sf.write_text(json.dumps({"ionosphere_epochs": aud_eps}), encoding="utf-8")
        a_orb_a = WGS84_A + 780_000.0
        n_ba = math.sqrt(GM_EARTH / (a_orb_a ** 3))
        inc_ra = math.radians(86.4)
        gam_ba = 0.5 * WGS84_J2 * ((WGS84_A / a_orb_a) ** 2)
        om_syna = n_ba * (1.0 + 3.0 * gam_ba * (4.0 * (math.cos(inc_ra) ** 2) - 1.0))
        rdot_a = -3.0 * gam_ba * n_ba * math.cos(inc_ra)
        t_prl_a = 2.0 * math.pi / om_syna / 11
        lam_a0 = math.asin(math.tan(math.radians(34.08)) / math.tan(inc_ra))
        u_a0 = math.atan2(math.cos(math.radians(34.08)) * math.cos(inc_ra) * math.sin(lam_a0) + math.sin(math.radians(34.08)) * math.sin(inc_ra), math.cos(math.radians(34.08)) * math.cos(lam_a0))
        aud_passes = []
        for idx_m, m_sl in enumerate([0, 3]):
            du_a = -m_sl * (2.0 * math.pi / 11.0)
            tc_a = m_sl * t_prl_a / (1.0 - ((OMEGA_EARTH - rdot_a) * math.cos(inc_ra)) / om_syna) + np.linspace(-70.0, 75.0, 36)
            fp_a, _ = eci_rotating_doppler(tc_a, u_a0 + du_a, -lam_a0 + 0.03, 780.0, -1200.0, f_ref, 34.08, inc_deg=86.4)
            p_af = pathlib.Path(td_inv) / f"aud_p{idx_m}.json"
            p_af.write_text(json.dumps({"pilots": [], "bursts": [{"t": float(aud_t1 + aud_skew + tv), "f_raw_hz": float(fv + rng.normal(0.0, 6.0))} for tv, fv in zip(tc_a, fp_a)]}), encoding="utf-8")
            aud_passes.append(str(p_af))
        b_aud = io.StringIO()
        with contextlib.redirect_stdout(b_aud):
            cmd_blind_audit(argparse.Namespace(survey_json=str(aud_sf), passes=aud_passes, claimed_lat=51.50, claimed_lon=-0.12, pos_tol_km=250.0, clock_tol_s=900.0, no_satellites=False, no_pilot=True, natural_only=False))
        res_aud = json.loads(b_aud.getvalue())
        ok_audit = bool(res_aud["location_spoof_flagged"] is True and res_aud["clock_tamper_flagged"] is True)

        # 3g) blind-tectonic verification: strip 1.32x global solar storm + veto +6.5 MHz single-station glitch + growing crustal precursor
        tec_sts = [(35.68, 139.69), (36.20, 138.25), (35.18, 136.91), (36.65, 138.19), (43.06, 141.35), (33.59, 130.40), (31.59, 130.56), (39.70, 141.15), (26.21, 127.68)]
        anom_la, anom_lo = 36.00, 138.20
        tec_specs = []
        for idx_t, (sla, slo) in enumerate(tec_sts):
            d_an = geodesic_distance_km(anom_la, anom_lo, sla, slo)
            w_an = math.exp(-0.5 * ((d_an / 240.0) ** 2))
            eps_t = []
            for kh_t in range(6):
                tu_t = 1_704_332_400.0 + kh_t * 1800.0
                mc_t = float(chapman_muf_points(tu_t, np.array([sla]), np.array([slo]))[0])
                glitch = 6.5 if (idx_t == 8 and kh_t == 2) else 0.0
                # Growing precursor ramp from 2.6 MHz to 5.0 MHz over 2.5 hours (~0.96 MHz/hr at epicenter)
                crust_dmuf = (2.6 + 0.48 * kh_t) * w_an
                m_sim = 9.5 + 1.32 * (mc_t - 9.5) + crust_dmuf + glitch + float(rng.normal(0.0, 0.12))
                eps_t.append({"utc": tu_t, "muf_mhz": round(m_sim, 3)})
            pt_f = pathlib.Path(td_inv) / f"tec_{idx_t}.json"
            pt_f.write_text(json.dumps({"epochs": eps_t}), encoding="utf-8")
            tec_specs.append(f"{sla},{slo},{pt_f}")
        b_tec = io.StringIO()
        with contextlib.redirect_stdout(b_tec):
            cmd_blind_tectonic(argparse.Namespace(stations=tec_specs))
        res_tec = json.loads(b_tec.getvalue())
        ok_tectonic = (
            res_tec["localized_anomaly_detected"] is True
            and int(res_tec["coincident_stations"]) >= 3
            and abs(float(res_tec["median_global_solar_scale"]) - 1.32) <= 0.15
            and float(res_tec["precursor_trend_mhz_per_hr"]) >= 0.30
            and geodesic_distance_km(float(res_tec["anomaly_lat_deg"]), float(res_tec["anomaly_lon_deg"]), anom_la, anom_lo) <= 180.0
        )

        # 3h) blind-sprites verification: mid-Atlantic Gigantic Jet at (+24.50, -52.00) with minor-arc corridor & nonlinear recombination fit
        sp_la_t, sp_lo_t, t_sp_fl = 24.50, -52.00, 1_704_320_100.250
        v_sf_t = 0.992 * C_KMS
        sp_paths = [
            (40.68, -74.04, 38.72, -9.14),
            (25.76, -80.19, 14.72, -17.46),
            (18.47, -66.11, 28.46, -16.25),
            (10.48, -66.90, -8.05, -34.88),
        ]
        fs_sp, n_sp, t0_sp = 10_000.0, 4000, 1_704_320_100.100
        t_sp_vec = t0_sp + np.arange(n_sp, dtype=np.float64) / fs_sp
        sp_specs = []
        ufl_v = np.array([math.cos(math.radians(sp_la_t)) * math.cos(math.radians(sp_lo_t)), math.cos(math.radians(sp_la_t)) * math.sin(math.radians(sp_lo_t)), math.sin(math.radians(sp_la_t))])
        for idx_p, (tla, tlo, rla, rlo) in enumerate(sp_paths):
            d_rx = geodesic_distance_km(sp_la_t, sp_lo_t, rla, rlo)
            t_arr = t_sp_fl + d_rx / v_sf_t
            env_sf = np.abs(rng.normal(0.1, 0.02, size=n_sp)) + 14.0 * np.exp(-0.5 * (((t_sp_vec - t_arr) * fs_sp) / 1.4) ** 2)
            utx_v = np.array([math.cos(math.radians(tla)) * math.cos(math.radians(tlo)), math.cos(math.radians(tla)) * math.sin(math.radians(tlo)), math.sin(math.radians(tla))])
            urx_v = np.array([math.cos(math.radians(rla)) * math.cos(math.radians(rlo)), math.cos(math.radians(rla)) * math.sin(math.radians(rlo)), math.sin(math.radians(rla))])
            xt_km = float(spherical_segment_distance_km(ufl_v, utx_v, urx_v))
            t_sk_v = np.arange(800, dtype=np.float64) / 20.0
            sky_db = -62.0 + rng.normal(0.0, 0.06, size=len(t_sk_v))
            if xt_km <= 350.0:
                m_ef = t_sk_v >= 8.0
                sky_db[m_ef] -= 3.8 * np.exp(-(t_sk_v[m_ef] - 8.0) / 14.5)
            p_sp = pathlib.Path(td_inv) / f"sp_{idx_p}.json"
            p_sp.write_text(json.dumps({"t0_utc": t0_sp, "rate_hz": fs_sp, "sferic_envelope": env_sf.tolist(), "skywave_rate_hz": 20.0, "skywave_db": sky_db.tolist()}), encoding="utf-8")
            sp_specs.append(f"{tla},{tlo},{rla},{rlo},{p_sp}")
        b_spr = io.StringIO()
        with contextlib.redirect_stdout(b_spr):
            cmd_blind_sprites(argparse.Namespace(paths=sp_specs, rate_hz=48_000))
        res_spr = json.loads(b_spr.getvalue())
        ok_sprites = (
            int(res_spr["early_fast_perturbed_paths"]) == 2
            and abs(float(res_spr["flash_lat_deg"]) - sp_la_t) <= 0.4
            and abs(float(res_spr["flash_lon_deg"]) - sp_lo_t) <= 0.4
            and abs(float(res_spr["flash_onset_utc"]) - t_sp_fl) <= 0.003
            and abs(float(res_spr["recombination_tau_seconds"]) - 14.5) <= 2.0
        )

        # 3i) blind-grid verification: mixed AM-clutter + baseband .cf32 60/50 Hz combs, BFS islands, sub-mHz twist wave, & trip locator
        fs_gr = 400.0
        tv_gr = np.arange(int(fs_gr * 48.0), dtype=np.float64) / fs_gr
        gr_sts = [(33.75, -84.39), (39.95, -75.17), (41.88, -87.63), (29.76, -95.37), (48.86, 2.35)]
        tr_la_g, tr_lo_g, t_tr_g, v_em_g = 35.20, -80.80, 22.0, 820.0
        gr_specs = []
        for idx_g, (gla, glo) in enumerate(gr_sts):
            if idx_g < 4:
                f0_g = 60.0
                t_arr_g = t_tr_g + geodesic_distance_km(tr_la_g, tr_lo_g, gla, glo) / v_em_g
                ph_tw = math.radians((glo + 85.0) * 2.5)
                df_g = 0.018 * np.sin(2.0 * math.pi * 0.25 * tv_gr + ph_tw) - 0.045 * 0.5 * (1.0 + np.tanh((tv_gr - t_arr_g) / 0.45))
            else:
                f0_g = 50.0
                df_g = 0.012 * np.cos(2.0 * math.pi * 0.31 * tv_gr + 0.7)
            ph_i = 2.0 * math.pi * (f0_g * tv_gr + np.cumsum(df_g) / fs_gr)
            comb_g = 1.0 * np.cos(ph_i) + 0.45 * np.cos(2.0 * ph_i) + 0.22 * np.cos(3.0 * ph_i)
            p_gr = pathlib.Path(td_inv) / f"gr_{idx_g}.cf32"
            if idx_g == 0:
                # Modulate grid comb onto an offset RF carrier to exercise the AM-clutter envelope comb extractor
                iq_gr = (6.0 + 1.8 * comb_g) * np.exp(2j * math.pi * 112.0 * tv_gr) + 0.02 * (rng.normal(size=len(tv_gr)) + 1j * rng.normal(size=len(tv_gr)))
                iq_gr.astype(np.complex64).tofile(p_gr)
            else:
                ((4.0 * comb_g + rng.normal(0.0, 0.03, size=len(tv_gr))) + 0j).astype(np.complex64).tofile(p_gr)
            gr_specs.append(f"{gla},{glo},{p_gr}")
        b_grd = io.StringIO()
        with contextlib.redirect_stdout(b_grd):
            cmd_blind_grid(argparse.Namespace(stations=gr_specs, rate_hz=int(fs_gr)))
        res_grd = json.loads(b_grd.getvalue())
        gt_obj = res_grd.get("generator_trip") or {}
        ok_grid = (
            res_grd["detected_nominal_hz"] == [60.0, 60.0, 60.0, 60.0, 50.0]
            and res_grd["synchronous_interconnections"] == [[0, 1, 2, 3], [4]]
            and abs(float(res_grd["inter_area_torque_mode_hz"]) - 0.25) <= 0.01
            and bool(gt_obj.get("trip_detected"))
            and geodesic_distance_km(float(gt_obj["trip_lat_deg"]), float(gt_obj["trip_lon_deg"]), tr_la_g, tr_lo_g) <= 150.0
        )

        # 3j) blind-cosmography verification: Tabula Rasa reconstruction (spin, R_p, g, Clairaut f, Darwin-Radau C/MR^2, e_orb, GM_star)
        import inspect
        cos_src = inspect.getsource(cmd_blind_cosmography)
        forbidden_earth = ("WGS84_A", "WGS84_F", "WGS84_E2", "WGS84_J2", "WGS84_J3", "GM_EARTH", "OMEGA_EARTH", "MEAN_EARTH_R_KM", "j2000_solar_gmst", "chapman_muf_grid", "chapman_muf_points")
        ok_cos_pure = not any(tok in cos_src for tok in forbidden_earth)
        p_sid_al = 69120.0
        p_orb_al = 240.0 * p_sid_al
        p_sol_al = (p_orb_al * p_sid_al) / (p_orb_al - p_sid_al)
        om_p_al = 2.0 * math.pi / p_sid_al
        om_o_al = 2.0 * math.pi / p_orb_al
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
        omu_al = nm_al * (1.0 + 3.0 * gam_al * (4.0 * ci_al * ci_al - 1.0))
        rdot_al = -3.0 * gam_al * nm_al * ci_al
        rorb_al = a_sat_al * (1.0 - 0.5 * gam_al * (3.0 * si_al * si_al - 2.0))
        ef_al = -(j3_al_t / (2.0 * j2_al_t)) * eta_al * si_al
        lr_al = math.radians(lat_al_t)
        nc_al = rp_al_m / math.sqrt(1.0 - e2_al_true * (math.sin(lr_al) ** 2))
        rxy_al, rz_al = nc_al * math.cos(lr_al), nc_al * (1.0 - e2_al_true) * math.sin(lr_al)
        lam_al = math.asin(math.tan(lr_al) / math.tan(math.radians(inc_al_t)))
        ut_al = math.atan2(math.cos(lr_al) * ci_al * math.sin(lam_al) + math.sin(lr_al) * si_al, math.cos(lr_al) * math.cos(lam_al))
        rc0_al, f_sat_al = -lam_al + 0.02, 437_500_000.0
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
            rn_p, u_p = rc0_al + rdot_al * tk_al, ut_al + omu_al * tk_al
            cu_p, su_p, co_p, so_p = np.cos(u_p), np.sin(u_p), np.cos(rn_p), np.sin(rn_p)
            erx, ery, erz = co_p * cu_p - so_p * su_p * ci_al, so_p * cu_p + co_p * su_p * ci_al, su_p * si_al
            etx, ety, etz = -co_p * su_p - so_p * cu_p * ci_al, -so_p * su_p + co_p * cu_p * ci_al, cu_p * si_al
            ref_p = rorb_al * (1.0 - ef_al * su_p)
            vr_p, vt_p = -rorb_al * omu_al * ef_al * cu_p, rorb_al * omu_al * (1.0 + ef_al * su_p)
            xs_p, ys_p, zs_p = ref_p * erx, ref_p * ery, ref_p * erz
            vxs_p, vys_p, vzs_p = vr_p * erx + vt_p * etx - rdot_al * ys_p, vr_p * ery + vt_p * ety + rdot_al * xs_p, vr_p * erz + vt_p * etz
            xo_p, yo_p, zo_p = rxy_al * np.cos(om_p_al * tk_al), rxy_al * np.sin(om_p_al * tk_al), np.full_like(tk_al, rz_al)
            vxo_p, vyo_p = -rxy_al * om_p_al * np.sin(om_p_al * tk_al), rxy_al * om_p_al * np.cos(om_p_al * tk_al)
            rd_p = ((xs_p - xo_p) * (vxs_p - vxo_p) + (ys_p - yo_p) * (vys_p - vyo_p) + (zs_p - zo_p) * vzs_p) / np.sqrt((xs_p - xo_p) ** 2 + (ys_p - yo_p) ** 2 + (zs_p - zo_p) ** 2)
            fk_al = f_sat_al * (1.0 - rd_p / C_MPS) + 320.0 * p_i + rng.normal(0.0, 0.5, size=len(tk_al))
            al_passes.append({"t": (1_800_000_000.0 + tk_al).tolist(), "f_hz": fk_al.tolist()})
        eps_al_r = math.radians(obliq_al_t)
        t_hi_al = np.sort(np.linspace(0.0, p_orb_al, 180) + rng.uniform(-0.35 * p_sid_al, 0.35 * p_sid_al, size=180))
        hi_al_list = []
        for tv_h in t_hi_al:
            th_s = om_p_al * tv_h
            uz_v = np.array([math.cos(lr_al) * math.cos(th_s), math.cos(lr_al) * math.sin(th_s), math.sin(lr_al)])
            ph_o = om_o_al * tv_h
            vp_v = v_orb_al * (
                np.array([-math.sin(ph_o), math.cos(ph_o) * math.cos(eps_al_r), math.cos(ph_o) * math.sin(eps_al_r)])
                + ecc_al_t * np.array([-math.sin(2.0 * ph_o), math.cos(2.0 * ph_o) * math.cos(eps_al_r), math.cos(2.0 * ph_o) * math.sin(eps_al_r)])
            )
            vc_v = 6.5 * math.cos(th_s - 0.8) - 3.2 * math.sin(2.0 * th_s)
            v_los_al = vc_v - float(np.dot(vp_v, uz_v)) + float(rng.normal(0.0, 0.08))
            hi_al_list.append({"t": float(1_800_000_000.0 + tv_h), "f_hi_hz": float(HI_REST_HZ * (1.0 - v_los_al / C_MPS))})
        p_al_f = pathlib.Path(td_inv) / "alien_cosmo.json"
        p_al_f.write_text(json.dumps({
            "galactic_series": [{"t": float(1_800_000_000.0 + t), "flux": float(y)} for t, y in zip(t_gal_al, y_gal_al)],
            "solar_series": [{"t": float(1_800_000_000.0 + t), "val": float(y)} for t, y in zip(t_gal_al, y_sol_al)],
            "orbital_passes": al_passes,
            "hi_21cm_epochs": hi_al_list,
        }), encoding="utf-8")
        b_cos = io.StringIO()
        with contextlib.redirect_stdout(b_cos):
            cmd_blind_cosmography(argparse.Namespace(archive_json=str(p_al_f)))
        res_cos = json.loads(b_cos.getvalue())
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

        # 3k) blind-slam verification: 5 zero-coordinate receivers with +-340 ms offsets, +-42 ppm drifting crystals, & raw IQ event stream
        sl_nodes_t = [
            (34.08, -107.62, 1_710_987_000.0, 1_710_947_400.0),
            (39.74, -104.99, 1_710_986_400.0, 1_710_946_800.0),
            (38.43, -79.84, 1_710_980_400.0, 1_710_940_800.0),
            (33.75, -84.39, 1_710_981_600.0, 1_710_942_000.0),
            (32.78, -96.80, 1_710_984_600.0, 1_710_945_000.0),
        ]
        sl_skews_t = [0.0, +0.285, -0.340, +0.118, -0.195]
        sl_drifts_ppm = [0.0, +42.0, -35.0, +18.0, -27.0]
        sl_evs_t = [
            (39.50, -95.00), (33.00, -84.00), (43.00, -93.00), (36.00, -112.00), (41.00, -102.00),
            (31.50, -97.00), (42.00, -82.00), (37.50, -88.00), (30.50, -90.00), (35.50, -101.00),
            (36.80, -93.50), (34.20, -103.00),
        ]
        fs_sl, n_sl = 20_000.0, 4000
        t_sl_v = np.arange(n_sl, dtype=np.float64) / fs_sl
        base_sl_ev = np.zeros(n_sl, dtype=np.float64)
        for pk_s, am_s in [(1700, 12.0), (2020, 9.0), (2350, 14.0)]:
            u_s = (np.arange(n_sl) - pk_s) / 10.0
            base_sl_ev += am_s * np.exp(-0.5 * u_s * u_s)
        r_sl_nt = np.array([wgs84_ecef(la, lo) for la, lo, _, _ in sl_nodes_t], dtype=np.float64)
        r_sl_et = np.array([wgs84_ecef(la, lo) for la, lo in sl_evs_t], dtype=np.float64)
        sl_node_files = []
        for k_s, ((nla, nlo, ts_d1, ts_da), sk_k, dr_ppm, rk_s) in enumerate(zip(sl_nodes_t, sl_skews_t, sl_drifts_ppm, r_sl_nt)):
            lam_sk = math.asin(float(np.clip(math.tan(math.radians(nla)) / math.tan(inc_ra), -0.96, 0.96)))
            u_sk = math.atan2(math.cos(math.radians(nla)) * math.cos(inc_ra) * math.sin(lam_sk) + math.sin(math.radians(nla)) * math.sin(inc_ra), math.cos(math.radians(nla)) * math.cos(lam_sk))
            p_k_files = []
            for idx_p, m_sl in enumerate([0, 2, 5]):
                du_k = -m_sl * (2.0 * math.pi / 11.0)
                tc_k = m_sl * t_prl_a / (1.0 - ((OMEGA_EARTH - rdot_a) * math.cos(inc_ra)) / om_syna) + np.linspace(-70.0, 75.0, 36)
                fp_k, _ = eci_rotating_doppler(tc_k, u_sk + du_k, -lam_sk + 0.03, 780.0, -900.0, f_ref, nla, inc_deg=86.4)
                pf_k = pathlib.Path(td_inv) / f"sl_n{k_s}_p{idx_p}.json"
                pf_k.write_text(json.dumps({"pilots": [], "bursts": [{"t": float(ts_d1 + sk_k + tv), "f_raw_hz": float(fv + rng.normal(0.0, 6.0))} for tv, fv in zip(tc_k, fp_k)]}), encoding="utf-8")
                p_k_files.append(str(pf_k))
            eps_sk = []
            for ts_x in (ts_da, ts_d1, ts_d1 + 1800.0):
                ep_x = _synth_chapman_epoch(ts_x, nla, nlo)
                ep_x["utc"] = ts_x + sk_k
                eps_sk.append(ep_x)
            evs_k = []
            for m_e, re_m in enumerate(r_sl_et):
                dt_gm = (float(np.linalg.norm(rk_s - re_m)) - float(np.linalg.norm(r_sl_nt[0] - re_m))) / C_MPS
                t_rel_ev = 120.0 * (m_e - 0.5 * (len(r_sl_et) - 1))
                clk_at_m = sk_k + (dr_ppm * 1.0e-6) * t_rel_ev
                env_m = np.interp(t_sl_v - dt_gm, t_sl_v, base_sl_ev, left=0.0, right=0.0) + rng.normal(0.0, 0.12, size=n_sl)
                if m_e == 0:
                    # Feed event 0 as a raw .cf32 IQ burst stream with unlocked random carrier phase
                    iq_ev = np.sqrt(np.maximum(0.05, env_m + 0.3)) * np.exp(1j * (2.0 * math.pi * (310.0 * k_s) * t_sl_v + rng.uniform(0, 6.28)))
                    p_iq_ev = pathlib.Path(td_inv) / f"sl_ev0_n{k_s}.cf32"
                    iq_ev.astype(np.complex64).tofile(p_iq_ev)
                    evs_k.append({"t0_raw": 1_704_340_000.0 + 120.0 * m_e + clk_at_m, "rate_hz": fs_sl, "iq_file": str(p_iq_ev)})
                else:
                    evs_k.append({"t0_raw": 1_704_340_000.0 + 120.0 * m_e + clk_at_m, "rate_hz": fs_sl, "envelope": env_m.tolist()})
            nf_k = pathlib.Path(td_inv) / f"sl_node_{k_s}.json"
            nf_k.write_text(json.dumps({"ionosphere_epochs": eps_sk, "pass_files": p_k_files, "events": evs_k}), encoding="utf-8")
            sl_node_files.append(str(nf_k))
        b_slm = io.StringIO()
        with contextlib.redirect_stdout(b_slm):
            cmd_blind_slam(argparse.Namespace(nodes=sl_node_files, anchor_node=None, anchor_lat=None, anchor_lon=None, allow_3d_emitters=False, natural_only=True))
        res_slm = json.loads(b_slm.getvalue())
        r_sl_fit = np.array([wgs84_ecef(float(s["slam_lat_deg"]), float(s["slam_lon_deg"])) for s in res_slm["assimilated_stations"]], dtype=np.float64)
        bl_t_mat = np.linalg.norm(r_sl_nt[:, None, :] - r_sl_nt[None, :, :], axis=2)
        bl_f_mat = np.linalg.norm(r_sl_fit[:, None, :] - r_sl_fit[None, :, :], axis=2)
        mean_bl_err_km = float(np.mean(np.abs(bl_f_mat - bl_t_mat))) / 1000.0
        max_sk_err_ms = max(abs(float(res_slm["assimilated_stations"][k]["relative_clock_skew_ms"]) - sl_skews_t[k] * 1000.0) for k in range(1, len(sl_nodes_t)))
        max_dr_err_ppm = max(abs(float(res_slm["assimilated_stations"][k]["clock_drift_ppm"]) - sl_drifts_ppm[k]) for k in range(1, len(sl_nodes_t)))
        ok_slam = (
            float(res_slm["post_slam_tdoa_rms_us"]) <= 12.0
            and mean_bl_err_km <= 20.0
            and max_sk_err_ms <= 1.5
            and max_dr_err_ppm <= 2.5
        )

        # 3l) blind-haloscope verification: 3D curl-curl De Rham gradient annihilation, Chapman parallel plasma shift,
        #     natural-unit Sikivie/dark-photon haloscope reach, Alfven fast-wave scaling, & 120-station (7,140-baseline) sieve
        sh_hl = PlanetaryShell(unix_ts=1_704_329_400.0, top_km=420.0, cells=16, l_max=3)
        asm_hl = assemble_planetary_cavity(sh_hl)
        mats_hl, srcs_hl, meta_hl = asm_hl
        ns_hl, nv_hl = meta_hl["ns"], meta_hl["nv"]
        phi_hl = rng.normal(size=(sh_hl.cells + 1, ns_hl))
        phi_hl[0, :] = 0.0
        phi_hl[-1, :] = 0.0
        gv_hl = np.zeros(mats_hl["a"].shape[0], dtype=np.float64)
        for c_h in range(sh_hl.cells):
            gv_hl[c_h * ns_hl : (c_h + 1) * ns_hl] = sh_hl.r_inner * (phi_hl[c_h + 1] - phi_hl[c_h]) / sh_hl.hr
        for j_h in range(1, sh_hl.cells):
            gv_hl[meta_hl["off_v"] + (j_h - 1) * nv_hl : meta_hl["off_v"] + j_h * nv_hl] = meta_hl["sqrt_ll"] * phi_hl[j_h, 1:]
        grad_hl_err = float(np.max(np.abs(mats_hl["a"] @ gv_hl))) / max(1e-30, float(np.max(np.abs(mats_hl["a"]))) * float(np.max(np.abs(gv_hl))))

        cav_0 = planetary_cavity_modes(sh_hl, peak_density=0.0, seconds=1800.0, t_sys_k=300.0, cached_assembly=asm_hl)
        cav_p1 = planetary_cavity_modes(sh_hl, peak_density=0.20, seconds=1800.0, t_sys_k=300.0, cached_assembly=asm_hl)
        cav_p2 = planetary_cavity_modes(sh_hl, peak_density=0.2002, seconds=1800.0, t_sys_k=300.0, cached_assembly=asm_hl)
        i_p1 = int(cav_p1["axion_best"]["idx"])
        v_p1 = cav_p1["vecs"][:, i_p1]
        j_p2 = int(np.argmax(np.abs(v_p1 @ (mats_hl["m"] @ cav_p2["vecs"]))))
        par_p1 = float(cav_p1["parallel"][i_p1])
        dk2_p1 = ((float(cav_p2["k"][j_p2]) ** 2) - (float(cav_p1["k"][i_p1]) ** 2)) / (0.0002 * PE2_PER_DENSITY)

        # Verify Sikivie axion g & dark-photon eps reach against natural-unit haloscope equation (hbar = c = 1)
        ax_0, dp_0 = cav_0["axion_best"], cav_0["dark_photon_best"]
        hbarc_ev_m = HBAR_J_S * C_MPS / E_CHARGE
        rho_nat = (RHO_HALO_J_M3 / E_CHARGE) * (hbarc_ev_m ** 3)
        vol_nat = sh_hl.volume / (hbarc_ev_m ** 3)
        b2_nat = (sh_hl.rms_field ** 2) / MU0_SI / E_CHARGE * (hbarc_ev_m ** 3)
        m_ax_ev = 2.0 * math.pi * HBAR_EV_S * ax_0["f_hz"]
        n_ax_nat = (K_BOLTZ * 300.0 * math.sqrt(ax_0["f_hz"] / Q_HALO / 1800.0) / E_CHARGE) * (HBAR_J_S / E_CHARGE)
        g_nat_exp = math.sqrt(4.0 * n_ax_nat * m_ax_ev / (rho_nat * b2_nat * vol_nat * ax_0["form"] * ax_0["q"])) * 1.0e9
        m_dp_ev = 2.0 * math.pi * HBAR_EV_S * dp_0["f_hz"]
        n_dp_nat = (K_BOLTZ * 300.0 * math.sqrt(dp_0["f_hz"] / Q_HALO / 1800.0) / E_CHARGE) * (HBAR_J_S / E_CHARGE)
        eps_nat_exp = math.sqrt(4.0 * n_dp_nat / (rho_nat * m_dp_ev * vol_nat * dp_0["form"] * dp_0["q"]))

        fw_1 = ionospheric_fast_wave(sh_hl, peak_density=1.0e11, seconds=1800.0)
        fw_4 = ionospheric_fast_wave(sh_hl, peak_density=4.0e11, seconds=1800.0)
        ok_halo_modes = (
            grad_hl_err < 1.0e-12
            and abs(dk2_p1 - par_p1) / max(1e-9, par_p1) <= 0.02
            and abs(ax_0["g_gev_inv"] - g_nat_exp) / g_nat_exp <= 0.01
            and abs(dp_0["eps"] - eps_nat_exp) / eps_nat_exp <= 0.01
            and abs((fw_1["lowest_hz"] / fw_4["lowest_hz"]) - 2.0) <= 0.03
        )

        # 120-station (7,140-baseline) planetary haloscope verification across RFI, terrestrial wave, and sub-noise dark photon
        n_hs = 120
        idx_hs = np.arange(n_hs, dtype=np.float64) + 0.5
        la_hs = np.degrees(np.arcsin(1.0 - 2.0 * idx_hs / n_hs))
        lo_hs = ((np.degrees(2.0 * math.pi * idx_hs / ((1.0 + math.sqrt(5.0)) / 2.0)) + 180.0) % 360.0) - 180.0
        r_hs = np.array([wgs84_ecef(float(la), float(lo)) for la, lo in zip(la_hs, lo_hs)], dtype=np.float64)
        u_hs = r_hs / np.linalg.norm(r_hs, axis=1, keepdims=True)
        ts_hs, f_lo_hs, fs_hs, m_hs, nfft_hs = 1_704_329_400.0, 18_500.0, 400.0, 24, 256
        nsamp_hs = m_hs * nfft_hs
        tv_hs = np.arange(nsamp_hs, dtype=np.float64) / fs_hs
        fc_off_hs = 42.1875
        fc_true_hs = f_lo_hs + fc_off_hs
        vw_true_hs = galactic_halo_wind_ecef(ts_hs)
        v0_hs = 220_000.0 / math.sqrt(2.0)
        v_draws_hs = vw_true_hs[None, :] + rng.normal(0.0, v0_hs, size=(120, 3))
        df_m_hs = fc_off_hs + 0.5 * fc_true_hs * (np.sum(v_draws_hs ** 2, axis=1) / (C_MPS * C_MPS))
        ph0_hs = rng.uniform(0.0, 2.0 * math.pi, size=120)
        p_hat_hs = np.array([0.48, -0.62, 0.620967])
        p_hat_hs /= np.linalg.norm(p_hat_hs)
        p_tang_hs = np.linalg.norm(np.cross(u_hs, p_hat_hs[None, :]), axis=1)
        g_wg_hs, _ = chapman_transducer_gain(ts_hs, la_hs, lo_hs, fc_true_hs)
        lam_hs = C_MPS / fc_true_hs
        aeff_hs = (lam_hs * lam_hs) / (4.0 * math.pi)
        eps_true_hs = 7.2e-17
        amp_i_hs = np.sqrt((eps_true_hs ** 2) * C_MPS * RHO_HALO_J_M3 * aeff_hs * (g_wg_hs ** 2) * (p_tang_hs ** 2) / (K_BOLTZ * 300.0 * fs_hs))
        sp_ph_hs = -(2.0 * math.pi * fc_true_hs / (C_MPS * C_MPS)) * (r_hs @ v_draws_hs.T)
        # Synthesize m_hs = 24 independent coherence-time snapshots (~30 min total campaign across 24 halo granules)
        tv_blk_hs = np.arange(nfft_hs, dtype=np.float64) / fs_hs
        ph0_hs = rng.uniform(0.0, 2.0 * math.pi, size=(m_hs, 120))
        tm_blk_hs = np.exp(1j * (2.0 * math.pi * df_m_hs[None, :, None] * tv_blk_hs[None, None, :] + ph0_hs[:, :, None])) / math.sqrt(120.0)
        dm_blks_hs = np.einsum("nm,bmk->nbk", amp_i_hs[:, None] * np.exp(1j * sp_ph_hs), tm_blk_hs).reshape(n_hs, nsamp_hs)
        iq_hs_dm = ((rng.normal(size=(n_hs, nsamp_hs)) + 1j * rng.normal(size=(n_hs, nsamp_hs))) / math.sqrt(2.0)) + dm_blks_hs
        iq_hs_dm[3] += 18.0 * np.exp(1j * 2.0 * math.pi * (-65.0) * tv_hs)
        iq_hs_dm[55] += 15.0 * np.exp(1j * (2.0 * math.pi * (-65.0) * tv_hs + 0.9))

        r_tx_hs = wgs84_ecef(38.0, -79.0)
        d_tx_hs = np.linalg.norm(r_hs - r_tx_hs[None, :], axis=1)
        iq_hs_tr = ((rng.normal(size=(n_hs, nsamp_hs)) + 1j * rng.normal(size=(n_hs, nsamp_hs))) / math.sqrt(2.0)) + 0.10 * np.exp(
            1j * (2.0 * math.pi * 28.0 * tv_hs[None, :] - (2.0 * math.pi * (f_lo_hs + 28.0) / C_MPS) * d_tx_hs[:, None])
        )

        hs_dm_list, hs_tr_list = [], []
        for k_h in range(n_hs):
            p_dm_k = pathlib.Path(td_inv) / f"hs_dm_{k_h}.cf32"
            p_tr_k = pathlib.Path(td_inv) / f"hs_tr_{k_h}.cf32"
            iq_hs_dm[k_h].astype(np.complex64).tofile(p_dm_k)
            iq_hs_tr[k_h].astype(np.complex64).tofile(p_tr_k)
            hs_dm_list.append(f"{la_hs[k_h]:.4f},{lo_hs[k_h]:.4f},{p_dm_k}")
            hs_tr_list.append(f"{la_hs[k_h]:.4f},{lo_hs[k_h]:.4f},{p_tr_k}")
        f_list_dm = pathlib.Path(td_inv) / "hs_dm_nodes.txt"
        f_list_tr = pathlib.Path(td_inv) / "hs_tr_nodes.txt"
        f_list_dm.write_text("\n".join(hs_dm_list), encoding="utf-8")
        f_list_tr.write_text("\n".join(hs_tr_list), encoding="utf-8")

        b_hdm, b_htr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(b_hdm):
            cmd_blind_haloscope(argparse.Namespace(
                stations=[], stations_file=str(f_list_dm), slam_nodes=None, modes_only=False,
                freq_hz=f_lo_hs, rate_hz=fs_hs, utc=ts_hs, t_sys_k=300.0, nfft=nfft_hs, cells=12, l_max=2, max_parallel=16,
            ))
        with contextlib.redirect_stdout(b_htr):
            cmd_blind_haloscope(argparse.Namespace(
                stations=[], stations_file=str(f_list_tr), slam_nodes=None, modes_only=False,
                freq_hz=f_lo_hs, rate_hz=fs_hs, utc=ts_hs, t_sys_k=300.0, nfft=nfft_hs, cells=12, l_max=2, max_parallel=16,
            ))
        res_hdm = json.loads(b_hdm.getvalue())
        res_htr = json.loads(b_htr.getvalue())
        ok_haloscope = (
            ok_halo_modes
            and res_htr["wavefront_regime"] == "SUBLUMINAL_OR_LUMINAL_EM_WAVE"
            and res_hdm["wavefront_regime"] == "DARK_MATTER_HALO_TRANSDUCER"
            and int(res_hdm["baselines_total"]) == 7140
            and float(res_hdm["median_single_station_snr_sigma"]) <= 3.4
            and float(res_hdm["halo_kernel_z_sigma"]) >= 25.0
            and float(res_hdm["phase_velocity_over_c"]) >= 500.0
            and float(res_hdm["cygnus_apex_offset_deg"]) <= 28.0
            and 0.55 <= (float(res_hdm["kinetic_mixing_eps"]) / eps_true_hs) <= 1.65
        )

        # 3m) deskew_unlocked_streams verification: lock free-running crystal receiver (+37.4 Hz LO error, +185 ms buffer lag) onto GPSDO anchor
        fs_dk = 12_000.0
        n_dk = int(fs_dk * 4.0)
        tv_dk = np.arange(n_dk, dtype=np.float64) / fs_dk
        sferic_tr = np.zeros(n_dk, dtype=np.float64)
        for pk_d in (9500, 18400, 29100, 39200):
            sferic_tr += 16.0 * np.exp(-0.5 * (((np.arange(n_dk) - pk_d) / 14.0) ** 2))
        iq_anc = 8.0 * np.exp(1j * 2.0 * math.pi * 3996.2 * tv_dk) + sferic_tr * np.exp(1j * 2.0 * math.pi * 1120.0 * tv_dk) + 0.15 * (rng.normal(size=n_dk) + 1j * rng.normal(size=n_dk))
        lag_true_s = 0.185
        df_true_hz = 37.42
        tv_sh = tv_dk - lag_true_s
        sf_u = np.interp(tv_sh, tv_dk, sferic_tr, left=0.0, right=0.0)
        iq_unl = (7.5 * np.exp(1j * (2.0 * math.pi * 3996.2 * tv_sh + 1.1)) + sf_u * np.exp(1j * 2.0 * math.pi * 1120.0 * tv_sh)) * np.exp(1j * 2.0 * math.pi * df_true_hz * tv_dk) + 0.15 * (rng.normal(size=n_dk) + 1j * rng.normal(size=n_dk))
        recs_dk = [
            {"lat": 51.50, "lon": -0.12, "iq": iq_anc, "fs": fs_dk, "t0": 1_704_350_000.0, "has_gps": True, "has_utc": True},
            {"lat": 52.20, "lon": +0.12, "iq": iq_unl, "fs": fs_dk, "t0": 1_704_350_410.0, "has_gps": False, "has_utc": False},
        ]
        deskew_unlocked_streams(recs_dk)
        ok_deskew = (
            abs(float(recs_dk[1]["deskew_hz"]) - df_true_hz) <= 0.08
            and abs(float(recs_dk[1]["t0"]) - (1_704_350_000.0 - lag_true_s)) <= 0.003
        )
        ok_haloscope = ok_haloscope and ok_deskew

    all_ok = (
        all_ok
        and ok_clock
        and ok_ori_sat
        and ok_ori_sw
        and ok_arr_pw
        and ok_arr_tr
        and ok_arr_fd
        and ok_sense_oc
        and ok_sense_sh
        and ok_sense_fl
        and ok_audit
        and ok_tectonic
        and ok_sprites
        and ok_grid
        and ok_cosmo
        and ok_slam
        and ok_haloscope
    )

    out = {
        "selftest_ok": bool(all_ok),
        "gravimetry": {
            "fused_bursts": tr["n_bursts"],
            "recovered_altitude_km": tr["spherical_free_altitude_km"],
            "recovered_gm_ratio": tr["gm_ratio"],
            "residual_rms_hz": tr["residual_rms_hz"],
        },
        "blind_clock_recovery": {
            "injected_offset_s": -clk_err_s,
            "recovered_offset_s": res_clk["map_clock_offset_seconds"],
            "residual_error_s": round(clk_err_resid, 2),
            "ok": bool(ok_clock),
        },
        "blind_origin_recovery": {
            "sso_cubesat_ok": bool(ok_ori_sat),
            "oth_skywave_ok": bool(ok_ori_sw),
        },
        "blind_array_recovery": {
            "extrasolar_parallax_sieve_ok": bool(ok_arr_pw),
            "terrestrial_hbt_tdoa_ok": bool(ok_arr_tr),
            "fdoa_6dof_thruster_burn_ok": bool(ok_arr_fd),
        },
        "blind_sense_recovery": {
            "bragg_ocean_current_ok": bool(ok_sense_oc),
            "ionospheric_nwave_shock_ok": bool(ok_sense_sh),
            "solar_xray_flare_ok": bool(ok_sense_fl),
        },
        "frontier_observatory_recovery": {
            "spoof_audit_ok": bool(ok_audit),
            "tectonic_chapman_strip_ok": bool(ok_tectonic),
            "oceanic_sprites_ok": bool(ok_sprites),
            "continental_grid_synchrophasor_ok": bool(ok_grid),
            "tabula_rasa_alien_cosmography_ok": bool(ok_cosmo),
            "zero_anchor_parasitic_slam_ok": bool(ok_slam),
            "slam_mean_baseline_err_km": round(mean_bl_err_km, 2),
            "planetary_dark_matter_haloscope_ok": bool(ok_haloscope),
        },
        "zero_geography_coldstart_benchmarks": bench_results,
    }
    print(json.dumps(out, indent=2))
    if not all_ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# CLI Entrypoint (with optional generic BLINDFIX_SSH_HOST forwarding)
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Almanac-free, geographic-data-free, zero-bit terrestrial geolocation, orbital gravimetry, and 21 cm radiometry.")
    ap.add_argument("--port", default=None, help="Optional Flipper serial port override")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("selftest", help="Run hardware-free 9-site verification of satellite-free sky navigation, crystal-free Doppler, and gravimetry.")
    p_st.set_defaults(func=cmd_selftest)

    p_hp = sub.add_parser("hi-pilot", help="Measure absolute receiver ppm offset directly off Galactic 1,420.4058 MHz neutral hydrogen.")
    p_hp.add_argument("--lat", type=float, default=None, help="Optional observer latitude for LSR radial velocity correction")
    p_hp.add_argument("--lon", type=float, default=None, help="Optional observer longitude for LSR radial velocity correction")
    p_hp.add_argument("--cycles", type=int, default=12)
    p_hp.add_argument("--dwell", type=float, default=2.0)
    p_hp.add_argument("--throw-khz", type=float, default=560.0)
    p_hp.add_argument("--gain", type=float, default=49.6)
    p_hp.set_defaults(func=cmd_hi_pilot)

    p_pi = sub.add_parser("pilot", help="Measure Flipper sub-GHz harmonic crystal calibration tone.")
    p_pi.add_argument("--allow-tx", action="store_true")
    p_pi.set_defaults(func=cmd_pilot)

    p_la = sub.add_parser("leo-arc", help="Capture LEO L-band Doppler arc (optional --allow-tx pilot or crystal-free).")
    p_la.add_argument("--freq-mhz", type=float, default=1626.25, help="Center frequency in MHz (default: 1626.25)")
    p_la.add_argument("--segments", type=int, default=3)
    p_la.add_argument("--seg-seconds", type=float, default=45.0)
    p_la.add_argument("--gain", type=float, default=49.6)
    p_la.add_argument("--lat", type=float, default=None, help="Optional observer latitude for immediate orbit inversion")
    p_la.add_argument("--out", default="")
    p_la.add_argument("--allow-tx", action="store_true")
    p_la.add_argument("--ppm", type=float, default=None)
    p_la.add_argument("--prewarm-seconds", type=float, default=None, help="Receiver warm-up seconds before crystal-free capture (default: 45s without --allow-tx)")
    p_la.set_defaults(func=cmd_leo_arc)

    p_fo = sub.add_parser("fit-orbit", help="Run spherical & rotating-Earth Keplerian orbital inversion on saved burst JSON.")
    p_fo.add_argument("json_file")
    p_fo.add_argument("--lat", type=float, required=True)
    p_fo.add_argument("--no-pilot", action="store_true", help="Ignore stored crystal pilot measurements and solve crystal-free")
    p_fo.set_defaults(func=cmd_fit_orbit)

    p_cs = sub.add_parser("coldstart-survey", help="Record bracketed F2 skywave, meteor, and Galactic epochs plus an optional LEO pass.")
    p_cs.add_argument("--out", required=True)
    p_cs.add_argument("--freq-mhz", type=float, default=1626.25, help="LEO pass center frequency in MHz (default: 1626.25)")
    p_cs.add_argument("--segments", type=int, default=2)
    p_cs.add_argument("--seg-seconds", type=float, default=45.0)
    p_cs.add_argument("--allow-tx", action="store_true")
    p_cs.add_argument("--ppm", type=float, default=None)
    p_cs.add_argument("--prewarm-seconds", type=float, default=None)
    p_cs.add_argument("--no-satellites", action="store_true", help="Record natural ionospheric, meteor, and Galactic observables only")
    p_cs.add_argument("--natural-only", action="store_true", help="Skip 1,090 MHz secondary radar scan")
    p_cs.set_defaults(func=cmd_coldstart_survey)

    p_bc = sub.add_parser("blind-coldstart", help="Almanac-free, geographic-data-free, zero-bit whole-Earth cold-start locator.")
    p_bc.add_argument("--survey-json", required=True)
    p_bc.add_argument("--passes", nargs="*", default=[])
    p_bc.add_argument("--no-satellites", action="store_true", help="Solve purely from ionospheric, meteoric, Galactic, and diurnal sky observables")
    p_bc.add_argument("--no-pilot", action="store_true", help="Ignore crystal pilot tones and project out linear oscillator thermal drift")
    p_bc.add_argument("--natural-only", action="store_true", help="Exclude 1,090 MHz secondary radar channel")
    p_bc.set_defaults(func=cmd_blind_coldstart)

    p_cc = sub.add_parser("coldstart-campaign", help="Run an autonomous multi-hour / 24-hour sky-noise, ionospheric, and optional LEO campaign.")
    p_cc.add_argument("--out-dir", required=True)
    p_cc.add_argument("--hours", type=float, default=24.0)
    p_cc.add_argument("--hf-interval-min", type=float, default=30.0)
    p_cc.add_argument("--cluster-interval-hr", type=float, default=3.0)
    p_cc.add_argument("--freq-mhz", type=float, default=1626.25)
    p_cc.add_argument("--segments", type=int, default=3)
    p_cc.add_argument("--seg-seconds", type=float, default=45.0)
    p_cc.add_argument("--allow-tx", action="store_true")
    p_cc.add_argument("--ppm", type=float, default=None)
    p_cc.add_argument("--prewarm-seconds", type=float, default=None)
    p_cc.add_argument("--serial-lock-dir", default=None)
    p_cc.add_argument("--no-satellites", action="store_true", help="Run purely passive skywave, meteor, and Galactic campaign with zero satellite scans")
    p_cc.add_argument("--no-pilot", action="store_true", help="Solve orbital passes in crystal-free drift-projected mode")
    p_cc.add_argument("--natural-only", action="store_true")
    p_cc.set_defaults(func=cmd_coldstart_campaign)

    p_bclk = sub.add_parser("blind-clock", help="Recover absolute UTC clock offset at a known station (--lat, --lon) during a GPS/NTP blackout.")
    p_bclk.add_argument("--survey-json", required=True)
    p_bclk.add_argument("--passes", nargs="*", default=[])
    p_bclk.add_argument("--lat", type=float, required=True)
    p_bclk.add_argument("--lon", type=float, required=True)
    p_bclk.add_argument("--reference-date", default="", help="Optional YYYY-MM-DD date anchor when system calendar date is also lost")
    p_bclk.add_argument("--no-satellites", action="store_true")
    p_bclk.add_argument("--natural-only", action="store_true")
    p_bclk.set_defaults(func=cmd_blind_clock)

    p_bori = sub.add_parser("blind-origin", help="Classify and geolocate an unknown orbital, airborne, sidereal, or OTH skywave signal from (--lat, --lon).")
    p_bori.add_argument("input_file", help="Capture JSON file or raw IQ/WAV file")
    p_bori.add_argument("--lat", type=float, required=True)
    p_bori.add_argument("--lon", type=float, required=True)
    p_bori.add_argument("--freq-mhz", type=float, default=None, help="Nominal center frequency in MHz (for raw IQ/WAV files)")
    p_bori.add_argument("--rate-hz", type=int, default=2_048_000, help="Sample rate in Hz for raw IQ files (default: 2048000)")
    p_bori.add_argument("--no-pilot", action="store_true")
    p_bori.set_defaults(func=cmd_blind_origin)

    p_barr = sub.add_parser("blind-array", help="Aggregate uncontrolled public/remote radios via HBT parallax interferometry or 6-DOF FDOA.")
    p_barr.add_argument("--stations", nargs="*", default=[], help="Station specs 'lat,lon,path_or_uri' (.wav/.iq/.json, kiwi://, spyserver://, https://)")
    p_barr.add_argument("--stations-file", default=None, help="Text file of 'lat,lon,path_or_uri' specs for multi-hundred-station runs")
    p_barr.add_argument("--auto-global", action="store_true", help="Automatically discover and ingest all online open KiwiSDR/SpyServer nodes")
    p_barr.add_argument("--max-stations", type=int, default=0, help="Station cap for --auto-global (0 = all reachable online stations)")
    p_barr.add_argument("--max-parallel", type=int, default=28, help="Concurrent capture threads (default: 28)")
    p_barr.add_argument("--satnogs-obs", nargs="*", type=int, default=None, help="Optional public SatNOGS observation IDs to inspect")
    p_barr.add_argument("--freq-mhz", type=float, default=None, help="Nominal carrier frequency in MHz")
    p_barr.add_argument("--rate-hz", type=int, default=48_000, help="Default sample rate for raw headerless IQ files")
    p_barr.set_defaults(func=cmd_blind_array)

    p_baud = sub.add_parser("blind-audit", help="Audit an untrusted receiver's claimed (lat, lon) and UTC clock against physical sky observables.")
    p_baud.add_argument("--survey-json", required=True)
    p_baud.add_argument("--passes", nargs="*", default=[])
    p_baud.add_argument("--claimed-lat", type=float, required=True)
    p_baud.add_argument("--claimed-lon", type=float, required=True)
    p_baud.add_argument("--pos-tol-km", type=float, default=250.0)
    p_baud.add_argument("--clock-tol-s", type=float, default=900.0)
    p_baud.add_argument("--no-satellites", action="store_true")
    p_baud.add_argument("--no-pilot", action="store_true")
    p_baud.add_argument("--natural-only", action="store_true")
    p_baud.set_defaults(func=cmd_blind_audit)

    p_bsen = sub.add_parser("blind-sense", help="Measure HF Bragg ocean currents, solar X-ray flares, or ionospheric N-wave shockwaves.")
    p_bsen.add_argument("--iq-file", default=None, help="Coastal HF IQ or WAV file for Bragg ocean scatter")
    p_bsen.add_argument("--freq-mhz", type=float, default=None, help="HF carrier frequency in MHz for Bragg ocean scatter")
    p_bsen.add_argument("--rate-hz", type=int, default=48_000)
    p_bsen.add_argument("--shock-stations", nargs="*", default=None, help="3+ 'lat,lon,track.json' specs for N-wave shockwave triangulation")
    p_bsen.add_argument("--flare-stations", nargs="*", default=None, help="4+ 'lat,lon,series.json' specs for solar X-ray flare SWF inversion")
    p_bsen.set_defaults(func=cmd_blind_sense)

    p_bslm = sub.add_parser("blind-slam", help="Assimilate zero-coordinate, clock-skewed wild receivers via sky-seeded joint Radio SLAM.")
    p_bslm.add_argument("--nodes", nargs="+", required=True, help="4+ anonymous receiver survey+event JSON files (zero coordinates required)")
    p_bslm.add_argument("--anchor-node", type=int, default=None, help="Optional index of a single reference station")
    p_bslm.add_argument("--anchor-lat", type=float, default=None)
    p_bslm.add_argument("--anchor-lon", type=float, default=None)
    p_bslm.add_argument("--allow-3d-emitters", action="store_true", help="Solve emitter altitudes in 3D space (aircraft/satellites) alongside station coordinates")
    p_bslm.add_argument("--natural-only", action="store_true")
    p_bslm.set_defaults(func=cmd_blind_slam)

    p_bcos = sub.add_parser("blind-cosmography", help="Tabula Rasa reconstruction of planet & host star from (c, nu_HI) alone.")
    p_bcos.add_argument("archive_json", help="Archive JSON containing galactic_series, solar_series, orbital_passes, and hi_21cm_epochs")
    p_bcos.set_defaults(func=cmd_blind_cosmography)

    p_btec = sub.add_parser("blind-tectonic", help="Strip global Chapman solar weather across 6+ stations to isolate localized crustal F2 anomalies.")
    p_btec.add_argument("--stations", nargs="*", default=[], help="6+ 'lat,lon,epochs.json' station specs")
    p_btec.add_argument("--stations-file", default=None, help="Text file of 'lat,lon,epochs.json' specs for hundred-station runs")
    p_btec.set_defaults(func=cmd_blind_tectonic)

    p_bspr = sub.add_parser("blind-sprites", help="Locate oceanic Gigantic Jets & Red Sprites via sferic TDOA and Early/Fast skywave corridors.")
    p_bspr.add_argument("--paths", nargs="+", required=True, help="3+ 'tx_lat,tx_lon,rx_lat,rx_lon,path_or_uri' specs")
    p_bspr.add_argument("--rate-hz", type=int, default=48_000, help="Default sample rate in Hz for headerless IQ streams")
    p_bspr.set_defaults(func=cmd_blind_sprites)

    p_bgrd = sub.add_parser("blind-grid", help="Map-free continental power-grid synchrophasor, island clusterer, and generator-trip locator.")
    p_bgrd.add_argument("--stations", nargs="*", default=[], help="4+ 'lat,lon,iq_or_json' specs")
    p_bgrd.add_argument("--stations-file", default=None, help="Text file of 'lat,lon,iq_or_uri' specs for multi-hundred-station runs")
    p_bgrd.add_argument("--auto-global", action="store_true", help="Automatically harvest all online KiwiSDR/SpyServer streams")
    p_bgrd.add_argument("--freq-khz", type=float, default=198.0, help="Target RF frequency in kHz for --auto-global AM-clutter grid extraction")
    p_bgrd.add_argument("--max-stations", type=int, default=0, help="Station cap for --auto-global (0 = all reachable online stations)")
    p_bgrd.add_argument("--max-parallel", type=int, default=28, help="Concurrent capture threads (default: 28)")
    p_bgrd.add_argument("--rate-hz", type=int, default=48_000, help="Default sample rate in Hz for headerless IQ streams")
    p_bgrd.set_defaults(func=cmd_blind_grid)

    p_bhal = sub.add_parser("blind-haloscope", help="Planetary-scale ultralight dark-photon & axion haloscope across 3D Chapman cavity modes and N-station streams.")
    p_bhal.add_argument("--stations", nargs="*", default=[], help="Station specs 'lat,lon,path_or_uri' (.cf32/.wav/.json, kiwi://, spyserver://, https://)")
    p_bhal.add_argument("--stations-file", default=None, help="Text file of 'lat,lon,path_or_uri' lines for 100-900+ station haloscope runs")
    p_bhal.add_argument("--auto-global", action="store_true", help="Automatically discover and ingest all online open KiwiSDR & SpyServer receivers")
    p_bhal.add_argument("--network", default="all", choices=["all", "kiwi", "spyserver"], help="Public network pool for --auto-global")
    p_bhal.add_argument("--max-stations", type=int, default=0, help="Station cap for --auto-global (0 = maximum reachable online pool)")
    p_bhal.add_argument("--min-spacing-km", type=float, default=0.0, help="Minimum inter-station spacing in km (0 = keep all antennas)")
    p_bhal.add_argument("--seconds", type=float, default=9.0, help="Capture duration in seconds per wave for --auto-global")
    p_bhal.add_argument("--slam-nodes", nargs="*", default=None, help="Optional anonymous zero-coordinate station JSONs assimilated via blind-slam")
    p_bhal.add_argument("--modes-only", action="store_true", help="Solve 3D spherical-shell Chapman cavity & Alfvén fast-wave haloscope eigenmodes only")
    p_bhal.add_argument("--freq-hz", type=float, default=18_500.0, help="Nominal passband center frequency in Hz (default: 18500.0)")
    p_bhal.add_argument("--rate-hz", type=float, default=400.0, help="Default baseband sample rate in Hz for raw IQ files")
    p_bhal.add_argument("--utc", type=float, default=None, help="Observation Unix UTC timestamp override")
    p_bhal.add_argument("--t-sys-k", type=float, default=300.0, help="Effective system noise temperature in Kelvin")
    p_bhal.add_argument("--nfft", type=int, default=0, help="Optional explicit FFT length per coherence block")
    p_bhal.add_argument("--cells", type=int, default=20, help="Radial cells for 3D spherical-shell curl-curl solver")
    p_bhal.add_argument("--l-max", type=int, default=3, help="Maximum spherical-harmonic degree for 3D cavity solver")
    p_bhal.add_argument("--max-parallel", type=int, default=28, help="Maximum concurrent network stream connections (default: 28)")
    p_bhal.set_defaults(func=cmd_blind_haloscope)

    p_bhar = sub.add_parser("blind-harvest", help="Harvest the maximum global pool of online KiwiSDR + SpyServer IQ streams with automatic crystal deskewing.")
    p_bhar.add_argument("--out-dir", required=True, help="Output directory for synchronized .cf32 streams, stations.txt, and manifest.json")
    p_bhar.add_argument("--freq-khz", type=float, default=20.0, help="Center frequency in kHz (for LF/HF KiwiSDR + SpyServer)")
    p_bhar.add_argument("--freq-mhz", type=float, default=None, help="Alternative center frequency in MHz (overrides --freq-khz when set)")
    p_bhar.add_argument("--seconds", type=float, default=8.0, help="Capture seconds per wave")
    p_bhar.add_argument("--network", default="all", choices=["all", "kiwi", "spyserver"], help="Public directory pool to harvest")
    p_bhar.add_argument("--max-stations", type=int, default=0, help="Station cap (0 = harvest every reachable open receiver worldwide)")
    p_bhar.add_argument("--min-spacing-km", type=float, default=0.0, help="Optional minimum geodesic spacing in km")
    p_bhar.add_argument("--gps-only", action="store_true", help="Restrict to hardware GPSDO-disciplined receivers only")
    p_bhar.add_argument("--max-parallel", type=int, default=28, help="Concurrent sockets per wave (default: 28)")
    p_bhar.set_defaults(func=cmd_blind_harvest)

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
