# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, orbital Doppler gravimetry, and 1,420.4058 MHz neutral hydrogen radiometry using a stock RTL2832U/R820T software-defined radio and an optional Flipper Zero sub-GHz transceiver. Every constant in the source code is a universal physical or astronomical parameter, namely $(c, GM_\oplus, \Omega_\oplus)$, the WGS84 ellipsoid and $(J_2, J_3)$ zonal gravity constants, J2000 solar and Galactic coordinate elements, thermospheric EUV tangent altitude `160 km`, F2 peak altitude `290 km`, neutral scale height `55 km`, and the 21 cm hyperfine rest frequency, with zero satellite almanacs, zero decoded packet bits, zero hardcoded satellite channel steps, and zero embedded political, coastal, electrical-grid, or broadcast-band maps. When `--allow-tx` is passed, the oscillator calibration routine probes the attached Flipper Zero (`0483:5740`) for an unlocked sub-GHz carrier (`433.92 MHz` third harmonic at `1,301.76 MHz` or `315.00 MHz` fourth harmonic at `1,260.00 MHz`) and measures the L-band harmonic inside the RTL-SDR passband via a 131,072-point Welch FFT with parabolic log-power interpolation, fitting Newton's cooling exponential across captures to remove local-oscillator thermal drift; `--ppm` supports passive operation with an RTL-SDR alone.

Orbital gravimetry and blind cold-start positioning operate strictly on physical-layer RF envelopes and carrier frequencies. `leo-arc` extracts short L-band bursts on a stock indoor whip using a 2D matched-filter waterfall trigger, continuous-wave preamble tone estimator, and fourth-power BPSK/QPSK carrier recovery. Multi-channel FDMA bursts are folded onto a single reference carrier without frequency-grid lookup tables by segmenting bursts in a 2D kinematic time-frequency graph and estimating each secondary sub-band's multiplicative carrier ratio $\rho_k = f_k(t) / f_0(t)$ via seventh-order Huber–RANSAC consensus and alternating joint ratio refinement. `fit-orbit` seeds an unconstrained spherical-Earth range-rate fit to determine shell altitude before solving secular $J_2$ oblate trajectories over the rotating WGS84 ellipsoid for orbital altitude and Earth's gravitational parameter $GM_\oplus$, while `tle-locate` optionally benchmarks two-pass SGP4/J2 trajectories against an offline three-line element catalog.

For cold-start positioning without orbital catalogs, geographic maps, GPS, or decoded telemetry, `blind-coldstart` evaluates a non-perturbative 3D closed-form seed followed by multi-plane Golub–Pereyra variable-projection refinement and 24-hour spherical Chapman ionospheric inversion. In the orbital frame where pass 0 closest approach lies along $+\hat{\mathbf{x}}$ and the orbit normal is $+\hat{\mathbf{z}}$, each coplanar pass $k$ with signed off-track central angle $\tilde{\psi}_k = s_k \lvert \psi_k \rvert$ and secular oblate in-plane phase advance $\Delta u_k = \omega_u(t_k - t_0) - 2\pi m_k / N$ defines the observer's unit vector $\hat{\mathbf{q}}_k = (\cos\tilde{\psi}_k\cos\Delta u_k,\; \cos\tilde{\psi}_k\sin\Delta u_k,\; \sin\tilde{\psi}_k)$. Because the observer rotates relative to the precessing node around Earth's spin axis $\hat{\mathbf{z}}_{\mathrm{spin}}$ at constant latitude $\phi$ through known angles $\Omega_{\mathrm{eff}}(t_j - t_i)$ with $\Omega_{\mathrm{eff}} = \Omega_\oplus - \dot{\Omega}_{J_2}$, every pair and triple of coplanar passes satisfies the exact Euclidean chord and spin-axis cross-product identities:

$$
\cos\phi = \frac{\lVert \hat{\mathbf{q}}_j - \hat{\mathbf{q}}_i \rVert}{2\sin\left(\frac{1}{2}\Omega_{\mathrm{eff}}(t_j - t_i)\right)}, \qquad \hat{\mathbf{z}}_{\mathrm{spin}} = \pm\frac{(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)}{\lVert (\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0) \rVert}, \qquad \cos i = (\hat{\mathbf{z}}_{\mathrm{spin}})_z
$$

Enforcing spherical-cap consistency $(\hat{\mathbf{z}}_{\mathrm{spin}}\cdot\hat{\mathbf{q}}_0)^2 + \cos^2\phi = 1$ across candidate slot counts $N$ selects $(N, \lvert \phi \rvert, i)$ in closed form without small-angle approximations across prograde mid-inclination (`53°`), polar (`86.4°`), and retrograde sun-synchronous (`98.7°`) shells alike. When observations span multiple hours across two or more Walker orbital planes, overlapping windows are de-mixed by single-pass Coriolis branch (`ascending` versus `descending`), balanced across ascending and descending planes, and solved jointly with a shared global shell $(h, i, N)$, Bayesian marginalization over per-satellite station-keeping deadbands, projected per-pass transmitter offsets, and unconstrained per-plane ascending nodes $\Omega_c$ that measure inertial inter-plane node spacings $\Delta\Omega_{\mathrm{ECI}}$, while Earth's pear-shaped third zonal harmonic $J_3$ breaks North–South mirror symmetry via frozen North-Pole perigee $(\omega = +\pi/2)$ radial velocity and altitude asymmetry. Longitudinal $SO(2)$ rotational gauge symmetry is broken against UTC by fusing an 8-point `24.8–35.5 MHz` upper-HF skywave profile—using IF passband detrending, `p95`/`p99`/`bins_above_6db` occupancy metrics, and R820T PLL-lock gating evaluated against the 24-hour spherical Chapman photoionization–recombination ODE with zenith optical depth $\tau_{90} = \exp[-(h_{F2}-h_{\mathrm{EUV}})/H_n]$ —alongside four higher-frequency channels that couple into electrically short indoor whips: `49.0 / 446.5 MHz` dual-band Dicke-ratio Galactic synchrotron drift scans tracking the `23h 56m 04s` sidereal Milky Way transit, `50.3 MHz` 6-meter meteor-scatter and sporadic-E transient pings peaking near the `06:00` local solar time Earth orbital apex, unclipped `137.5 MHz` sun-synchronous Doppler S-curve node inversions, and worldwide `1,090.0 MHz` exposure-weighted sub-window occupancy plus fourth-order Wick/Campbell shot-noise cumulants $\kappa_4$ (`--natural-only` excludes the `1,090 MHz` channel). Temporal MUF slope across bracketed epochs separates afternoon and dusk recombination $(\dot{\mathrm{MUF}} < 0)$ from morning photoionization $(\dot{\mathrm{MUF}} > 0)$, returning at most two exact equatorial-reflection conjugates (`N` and `S` in `conjugate_solutions`) from a single short window and resolving a unique global pin once separated diurnal epochs break solar-declination day-length symmetry.

## Requirements and Verification

Runtime execution requires Python 3.10 or newer, `numpy`, `scipy` (optional; falls back to an internal damped Gauss-Newton solver), `pyserial` when `--allow-tx` drives a Flipper Zero over USB CDC, and the `rtl_sdr` command-line utility on `PATH` or pointed to by `RTL_SDR`. Hardware-free verification runs via `python blindfix.py selftest`, which tests multi-channel RANSAC fusion and planetary gravimetry alongside six geographic-data-free `blind-coldstart` syntheses spanning Socorro (`+34.08°, -107.62°`, dusk, ascending 780 km `86.4°` `N=11` ring), Munich (`+48.14°, +11.58°`, dusk, descending 780 km `86.4°` `N=11` ring), Wellington (`-41.29°, +174.78°`, Southern Hemisphere dusk, ascending 1,050 km `87.9°` `N=12` ring), broad-daylight mid-morning Tokyo (`+35.68°, +139.69°`, rising `29.8 MHz` MUF, ascending 550 km `53.0°` `N=11` ring), multi-plane Santiago (`-33.45°, -70.67°`, two Walker orbital planes across six passes, ascending 780 km `86.4°` `N=11` ring), and HF-attenuated indoor Denver (`+39.74°, -104.99°`, dead shortwave fused with `50.3 MHz` meteor pings and `1,090 MHz` zero-bit envelope rates across 20 hours), exiting non-zero if any inversion falls outside tolerance.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Synthesize noisy multi-channel observations across six global sites (including multi-plane Walker clusters, HF-deaf indoor multi-band fusion, broad-daylight mid-morning, and `53°` / `86.4°` / `87.9°` shells) to verify RANSAC channel fusion, planetary `GM` gravimetry, closed-form seeding, and `blind-coldstart` geolocation without hardware. |
| `pilot` | Key a short sub-GHz OOK650 pulse train (`--allow-tx`) on an unlocked band and measure its L-band harmonic to determine SDR clock offset in ppm. |
| `leo-arc` | Capture segmented L-band IQ windows (`--freq-mhz`, default `1626.25`) bracketed by Flipper crystal pilot tones and extract carrier Doppler tracks to JSON. |
| `fit-orbit` | Fuse unknown FDMA subchannels via 2D RANSAC and invert a saved `leo-arc` JSON file at `--lat` for unconstrained spherical altitude, rotating-Earth ECI altitude, and planetary gravitational parameter `GM`. |
| `coldstart-survey` | Record bracketed 8-point `24.8–35.5 MHz` F2 skywave, `50.3 MHz` meteor/Es, `137.5 MHz` SSO, and `1,090 MHz` zero-bit envelope epochs plus a calibrated LEO L-band pass on the stock whip. |
| `blind-coldstart` | Compute closed-form spherical chord and Chapman diurnal seeds, fuse multi-plane Walker `(lat, lon)` over oblate rotating WGS84 with Chapman HF and VHF/L-band diurnal curves (`--natural-only` optional), and report `conjugate_solutions`. |
| `coldstart-campaign` | Run an unattended multi-hour or 24-hour diurnal HF skywave and passive-sentry-triggered multi-plane LEO Doppler campaign (`--out-dir`, `--hours 24`), updating `live_solution.json` as epochs accumulate. |
| `tle-locate` | Solve whole-Earth observer coordinates `(lat, lon)` from two saved pass JSON files against an offline three-line TLE file `--tle`. |
| `ephem` | Compute zenith J2000 right ascension and declination, Galactic `(l, b)`, local sidereal time, and Local Standard of Rest radial velocity. |
| `hi-folded` | Run symmetric dual-LO frequency-switched 1,420.4058 MHz radiometry to extract Galactic 21 cm neutral hydrogen velocity profiles. |
| `hi-ref` / `hi-diff` | Record fixed-LO 1,420.4058 MHz power spectral density archives on Galactic plane and high-latitude halo pointings and difference them. |

## Usage

```bash
# Measure live Flipper harmonic transfer standard (or pass --ppm <val> on receive commands without a Flipper)
python blindfix.py pilot --allow-tx

# Record two to three consecutive coplanar LEO passes (~15-25 min apart) with bracketed 8-band HF skywave epochs
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --allow-tx --out survey1.json
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --allow-tx --out survey2.json
python blindfix.py blind-coldstart --survey-json survey2.json --passes survey1.json

# Single-pass orbital gravimetry and optional offline TLE benchmark
python blindfix.py fit-orbit survey2.json --lat 48.14
python blindfix.py tle-locate survey1.json survey2.json --tle catalog.tle
```

## Operational Privacy

Raw pass JSON files written by `leo-arc` and `coldstart-survey` contain UTC burst timestamps and sub-10 Hz carrier Doppler trajectories that `tle-locate` can invert against public satellite catalogs to locate the receiving antenna within several kilometers. The repository `.gitignore` excludes `.iq`, `.npz`, `.tle`, and capture JSON files by default; do not force-add personal RF captures to public repositories.
