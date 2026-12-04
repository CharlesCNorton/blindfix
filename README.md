# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, orbital Doppler gravimetry, and 1,420.4058 MHz neutral hydrogen radiometry using a stock RTL2832U/R820T software-defined radio and an optional Flipper Zero sub-GHz transceiver. Every constant in the source code is a universal physical or astronomical parameter ($c$, $GM_\oplus$, $\Omega_\oplus$, WGS84 ellipsoid constants, J2000 solar orbital elements, thermospheric EUV tangent altitude `160 km`, F2 peak altitude `290 km`, neutral scale height `55 km`, and the 21 cm hyperfine rest frequency), with zero satellite almanacs, zero decoded packet bits, zero hardcoded satellite channel steps, and zero embedded political, coastal, electrical-grid, or broadcast-band maps. When `--allow-tx` is passed, the oscillator calibration routine probes the attached Flipper Zero (`0483:5740`) for an unlocked sub-GHz carrier (`433.92 MHz` third harmonic at `1,301.76 MHz` or `315.00 MHz` fourth harmonic at `1,260.00 MHz`) and measures the L-band harmonic inside the RTL-SDR passband via a 131,072-point Welch FFT with parabolic log-power interpolation, fitting Newton's cooling exponential across captures to remove local-oscillator thermal drift; `--ppm` supports passive operation with an RTL-SDR alone.

Orbital gravimetry and blind cold-start positioning operate strictly on physical-layer RF envelopes and carrier frequencies. `leo-arc` extracts short L-band bursts on a stock indoor whip using a 2D matched-filter waterfall trigger, continuous-wave preamble tone estimator, and fourth-power BPSK/QPSK carrier recovery. Multi-channel FDMA bursts are folded onto a single reference carrier without frequency-grid lookup tables by segmenting bursts in a 2D kinematic time-frequency graph and estimating each secondary sub-band's exact multiplicative carrier ratio $\rho_k = f_k(t) / f_1(t)$ via Huber-quintic RANSAC consensus. `fit-orbit` seeds an unconstrained spherical-Earth range-rate fit to determine shell altitude before solving rotating-WGS84 Earth-centered inertial Doppler curvature for orbital altitude and Earth's gravitational parameter $GM_\oplus$, while `tle-locate` optionally benchmarks two-pass SGP4/J2 trajectories against an offline three-line element catalog.

For cold-start positioning without orbital catalogs, geographic maps, GPS, or decoded telemetry, `blind-coldstart` evaluates a non-perturbative 3D closed-form seed followed by Golub-Pereyra variable-projection refinement and 24-hour spherical Chapman ionospheric inversion. In the orbital frame where pass 0 closest approach lies along $+\hat{\mathbf{x}}$ and the orbit normal is $+\hat{\mathbf{z}}$, each pass $k$ with signed off-track central angle $\tilde{\psi}_k = s_k|\psi_k|$ and in-plane phase advance $\Delta u_k = \omega_{\text{orb}}(t_k - t_0) - 2\pi m_k / N$ defines the observer's unit vector $\hat{\mathbf{q}}_k = (\cos\tilde{\psi}_k\cos\Delta u_k,\; \cos\tilde{\psi}_k\sin\Delta u_k,\; \sin\tilde{\psi}_k)$. Because the observer rotates rigidly around Earth's spin axis $\hat{\mathbf{z}}_{\text{spin}}$ at constant latitude $\phi$ through known angles $\Omega_\oplus(t_j - t_i)$, every pair and triple of coplanar passes satisfies the exact Euclidean chord and spin-axis cross-product identities:

$$\cos\phi = \frac{\|\hat{\mathbf{q}}_j - \hat{\mathbf{q}}_i\|}{2\sin\!\bigl(\tfrac{1}{2}\Omega_\oplus(t_j - t_i)\bigr)}, \qquad \hat{\mathbf{z}}_{\text{spin}} = \pm\frac{(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)}{\bigl\|(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)\bigr\|}, \qquad \cos i = (\hat{\mathbf{z}}_{\text{spin}})_z$$

Enforcing spherical-cap consistency $(\hat{\mathbf{z}}_{\text{spin}}\cdot\hat{\mathbf{q}}_0)^2 + \cos^2\phi = 1$ across candidate slot counts $N$ selects $(N, |\phi|, i)$ in closed form without small-angle approximations, seeding 4-parameter rotating-WGS84 variable projection across prograde mid-inclination (`53°`), polar (`86.4°`), and retrograde sun-synchronous (`98.7°`) shells alike. Longitudinal $SO(2)$ rotational gauge symmetry is broken against UTC by sweeping an 8-point `24.8–35.5 MHz` upper-HF skywave profile (with automatic R820T PLL-lock gating and 5-bin median crystal-spur rejection) and evaluating a monotone cutoff-interval likelihood against the 24-hour integrated spherical Chapman photoionization–recombination ODE ($\tau_{90} = \exp[-(h_{F2}-h_{\text{EUV}})/H_n]$), paired with the closed-form spherical navigational triangle hour-angle solution $\cos H_\pm = (\sin\text{El}_\odot^* - \sin(\pm|\phi|)\sin\delta_\odot)/(\cos\phi\cos\delta_\odot)$. Temporal MUF slope across bracketed epochs separates afternoon/dusk recombination ($\dot{\text{MUF}} < 0$) from morning photoionization ($\dot{\text{MUF}} > 0$), returning at most two exact equatorial-reflection conjugates (`N` and `S` in `conjugate_solutions`) from a single short window and resolving a unique global pin once a second diurnal HF sample breaks solar-declination day-length symmetry.

## Requirements and Verification

Runtime execution requires Python 3.10 or newer, `numpy`, `scipy` (optional; falls back to an internal damped Gauss-Newton solver), `pyserial` when `--allow-tx` drives a Flipper Zero over USB CDC, and the `rtl_sdr` command-line utility on `PATH` or pointed to by `RTL_SDR`. Hardware-free verification runs via `python blindfix.py selftest`, which tests multi-channel RANSAC fusion and $GM_\oplus$ gravimetry alongside four geographic-data-free `blind-coldstart` syntheses spanning Socorro (`+34.08°, -107.62°`, dusk, ascending 780 km `86.4°` `N=11` ring), Munich (`+48.14°, +11.58°`, dusk, descending 780 km `86.4°` `N=11` ring), Wellington (`-41.29°, +174.78°`, Southern Hemisphere dusk, ascending 1,050 km `87.9°` `N=12` ring), and broad-daylight mid-morning Tokyo (`+35.68°, +139.69°`, rising `29.8 MHz` MUF, ascending 550 km `53.0°` `N=11` ring), exiting non-zero if any inversion falls outside tolerance.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Synthesize noisy multi-channel observations across four global sites (including broad-daylight mid-morning and `53°` / `86.4°` / `87.9°` shells) to verify RANSAC channel fusion, $GM_\oplus$ gravimetry, closed-form seeding, and Chapman `blind-coldstart` geolocation without hardware. |
| `pilot` | Key a short sub-GHz OOK650 pulse train (`--allow-tx`) on an unlocked band and measure its L-band harmonic to determine SDR clock offset in ppm. |
| `leo-arc` | Capture segmented L-band IQ windows (`--freq-mhz`, default `1626.25`) bracketed by Flipper crystal pilot tones and extract carrier Doppler tracks to JSON. |
| `fit-orbit` | Fuse unknown FDMA subchannels via 2D RANSAC and invert a saved `leo-arc` JSON file at `--lat` for unconstrained spherical altitude, rotating-Earth altitude, and $GM_\oplus$. |
| `coldstart-survey` | Record bracketed 8-point `24.8–35.5 MHz` F2 skywave ionization epochs (with PLL-lock gating) and a calibrated LEO L-band pass on the stock whip. |
| `blind-coldstart` | Compute closed-form Clairaut–Coriolis and spherical-triangle seeds, refine whole-Earth `(lat, lon)` against the 24-hour spherical Chapman ODE, and report `conjugate_solutions`. |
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
