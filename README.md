# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, orbital Doppler gravimetry, and 1,420.4058 MHz neutral hydrogen radiometry using a stock RTL2832U/R820T software-defined radio and an optional Flipper Zero sub-GHz transceiver. Every constant in the source code is a universal physical or astronomical parameter ($c$, $GM_\oplus$, $\Omega_\oplus$, WGS84 ellipsoid constants, J2000 solar orbital elements, thermospheric EUV and F2 scale heights, and the 21 cm hyperfine rest frequency), with zero satellite almanacs, zero decoded packet bits, and zero embedded political, coastal, electrical-grid, or broadcast-band maps. When `--allow-tx` is passed, the oscillator calibration routine probes the attached Flipper Zero (`0483:5740`) for an unlocked sub-GHz carrier (`433.92 MHz` third harmonic at `1,301.76 MHz` or `315.00 MHz` fourth harmonic at `1,260.00 MHz`) and measures the L-band harmonic inside the RTL-SDR passband via a 131,072-point Welch FFT with parabolic log-power interpolation, fitting Newton's cooling exponential across captures to remove local-oscillator thermal drift; `--ppm` supports passive operation with an RTL-SDR alone.

Orbital gravimetry and blind cold-start positioning operate strictly on physical-layer RF envelopes and carrier frequencies. `leo-arc` extracts short L-band bursts on a stock indoor whip using a 2D matched-filter waterfall trigger, continuous-wave preamble tone estimator, and fourth-power BPSK/QPSK carrier recovery, inferring channel spacing directly from empirical burst medians without band-plan lookup tables. `fit-orbit` seeds an unconstrained spherical-Earth range-rate fit to determine shell altitude before solving rotating-WGS84 Earth-centered inertial Doppler curvature for orbital altitude and Earth's gravitational parameter $GM_\oplus$. When an offline three-line element file is supplied for benchmarking, `tle-locate` propagates SGP4/J2 trajectories in Earth-centered Earth-fixed coordinates across all ordered satellite pairs to solve observer latitude and longitude from two passes.

For cold-start positioning without orbital catalogs, geographic maps, GPS, or decoded telemetry, `coldstart-survey` and `blind-coldstart` combine orbital mechanics with spherical solar-ionospheric physics across the whole-Earth grid. Consecutive passes from an uncataloged coplanar orbital ring satisfy integer slot symmetry $u_k = u_1 - 2\pi m_k / N$ while the station rotates eastward at $\Omega_\oplus R_\oplus \cos\phi$; seeding orbital period from single-pass spherical curvature and projecting out per-pass transmit carrier offsets via Golub-Pereyra variable projection jointly recovers ring population $N$, shell altitude $h$, inclination $i$, ascending versus descending branch, and observer $|\phi|$. Longitudinal $SO(2)$ rotational gauge symmetry is broken against UTC by sampling 26.2–34.0 MHz F2-layer skywave propagation across the spherical-shell EUV grazing shadow ($\text{El}_{\odot,\text{shutoff}} = -\arccos[(R_\oplus + 160\text{ km})/(R_\oplus + 290\text{ km})] = -11.34^\circ$) shifted to the sunward 12-degree oblique reflection midpoint ($+7.61^\circ$), weighted by the exact analytical Jacobian $|\partial\text{El}_\odot/\partial\lambda|$. Temporal MUF slope $\Delta P_{\text{HF}}/\Delta t$ across bracketed capture epochs separates sunset recombination ($\dot{\text{El}}_\odot < 0$) from sunrise photoionization ($\dot{\text{El}}_\odot > 0$). A single short session yields at most two exact equatorial-reflection conjugate solutions (`N` and `S` in `conjugate_solutions`), and adding a second 8-second HF ionization sample separated by several hours resolves the hemisphere sign through solar-declination day-length asymmetry ($D(\phi, \delta_\odot) = \frac{2}{\Omega_\oplus}\arccos(-\tan\phi\tan\delta_\odot)$).

## Requirements and Verification

Runtime execution requires Python 3.10 or newer, `numpy`, `scipy` (optional; falls back to an internal damped Gauss-Newton solver), `pyserial` when `--allow-tx` drives a Flipper Zero over USB CDC, and the `rtl_sdr` command-line utility on `PATH` or pointed to by `RTL_SDR`. Hardware-free verification runs via `python blindfix.py selftest`, which tests single-pass $GM_\oplus$ gravimetry alongside three geographic-data-free `blind-coldstart` syntheses spanning Socorro (`+34.08°, -107.62°`, ascending 780 km `N=11` ring), Munich (`+48.14°, +11.58°`, descending 780 km `N=11` ring), and Wellington (`-41.29°, +174.78°`, Southern Hemisphere ascending 1,050 km `N=12` ring), exiting non-zero if any inversion falls outside tolerance.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Synthesize noisy multi-pass observations across North America, Europe, and Southern Hemisphere Oceania to verify $GM_\oplus$ gravimetry and zero-geography `blind-coldstart` geolocation without hardware. |
| `pilot` | Key a short sub-GHz OOK650 pulse train (`--allow-tx`) on an unlocked band and measure its L-band harmonic to determine SDR clock offset in ppm. |
| `leo-arc` | Capture segmented L-band IQ windows (`--freq-mhz`, default `1626.25`) bracketed by Flipper crystal pilot tones and extract carrier Doppler tracks to JSON. |
| `fit-orbit` | Invert a saved `leo-arc` JSON file at a supplied latitude `--lat` for unconstrained spherical altitude, rotating-Earth altitude, and $GM_\oplus$. |
| `coldstart-survey` | Record bracketed 26.2–34.0 MHz F2 skywave ionization epochs and a calibrated LEO L-band pass on the stock whip. |
| `blind-coldstart` | Estimate whole-Earth `(lat, lon)` and `conjugate_solutions` from one or more `coldstart-survey` / `leo-arc` JSON files with zero TLEs, zero geographic maps, and zero decoded bits. |
| `tle-locate` | Solve whole-Earth observer coordinates `(lat, lon)` from two saved pass JSON files against an offline three-line TLE file `--tle`. |
| `ephem` | Compute zenith J2000 right ascension and declination, Galactic `(l, b)`, local sidereal time, and Local Standard of Rest radial velocity. |
| `hi-folded` | Run symmetric dual-LO frequency-switched 1,420.4058 MHz radiometry to extract Galactic 21 cm neutral hydrogen velocity profiles. |
| `hi-ref` / `hi-diff` | Record fixed-LO 1,420.4058 MHz power spectral density archives on Galactic plane and high-latitude halo pointings and difference them. |

## Usage

```bash
# Measure live Flipper harmonic transfer standard (or pass --ppm <val> on receive commands without a Flipper)
python blindfix.py pilot --allow-tx

# Record two to three consecutive coplanar LEO passes (~15-25 min apart) with bracketed HF skywave epochs
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --allow-tx --out survey1.json
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --allow-tx --out survey2.json
python blindfix.py blind-coldstart --survey-json survey2.json --passes survey1.json

# Single-pass orbital gravimetry and optional offline TLE benchmark
python blindfix.py fit-orbit survey2.json --lat 48.14
python blindfix.py tle-locate survey1.json survey2.json --tle catalog.tle
```

## Operational Privacy

Raw pass JSON files written by `leo-arc` and `coldstart-survey` contain UTC burst timestamps and sub-10 Hz carrier Doppler trajectories that `tle-locate` can invert against public satellite catalogs to locate the receiving antenna within several kilometers. The repository `.gitignore` excludes `.iq`, `.npz`, `.tle`, and capture JSON files by default; do not force-add personal RF captures to public repositories.
