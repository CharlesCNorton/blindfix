# blindfix

`blindfix.py` is a single-file Python instrument for zero-almanac terrestrial geolocation, orbital Doppler gravimetry, and 1,420.4058 MHz neutral hydrogen radiometry using an RTL2832U/R820T software-defined radio and an optional Flipper Zero sub-GHz transceiver. When `--allow-tx` is passed, the oscillator calibration routine probes the attached Flipper Zero (`0483:5740`) for an unlocked ISM band (`433.92 MHz` third harmonic at `1,301.76 MHz` across US/EU/AU units, or `315.00 MHz` fourth harmonic at `1,260.00 MHz` on JP-locked units) and measures the harmonic tone inside the RTL-SDR passband via a 131,072-point Welch FFT with parabolic log-power interpolation, fitting Newton's cooling exponential across captures to remove local-oscillator thermal drift. Every receive mode also accepts `--ppm` for passive operation with an RTL-SDR alone.

Orbital gravimetry and blind cold-start positioning operate strictly on physical-layer RF envelopes and carrier frequencies without decoding satellite packet bits or reading station identifiers. `leo-arc` extracts short L-band bursts with a 2D matched-filter waterfall trigger, continuous-wave preamble tone estimator, and fourth-power BPSK/QPSK carrier recovery, after which `fit-orbit` seeds an unconstrained spherical-Earth range-rate fit to determine shell altitude before solving rotating-WGS84 Earth-centered inertial Doppler curvature for orbital altitude and Earth's gravitational parameter $GM_\oplus$. When an offline three-line element file is provided for benchmarking, `tle-locate` propagates SGP4/J2 trajectories in Earth-centered Earth-fixed coordinates across all ordered satellite pairs to solve observer latitude and longitude from two passes.

For cold-start positioning anywhere in the inhabited world without orbital catalogs, almanacs, GPS, or decoded telemetry, `coldstart-survey` and `blind-coldstart` fuse three physical observables over a global latitude-longitude grid. Consecutive passes from an uncataloged coplanar orbital ring satisfy integer slot symmetry $u_k = u_1 - 2\pi m_k / N$ while the station rotates eastward at $\Omega_\oplus R_\oplus \cos\phi$; seeding orbital period from single-pass spherical curvature and projecting out per-pass transmit carrier offsets via Golub-Pereyra variable projection jointly recovers ring population $N$, shell altitude $h$, inclination $i$, ascending versus descending branch, and observer $|\phi|$. Solar time and hemisphere are constrained from the 26–34 MHz maximum usable frequency cutoff across the spherical-shell F2 EUV grazing shadow ($\text{El}_{\odot,\text{shutoff}} = -\arccos[(R_\oplus + 160\text{ km})/(R_\oplus + 290\text{ km})] = -11.34^\circ$) shifted to the sunward 12-degree oblique F2 reflection midpoint ($+7.61^\circ$), paired with 1,090 MHz pulse density to separate evening dusk from pre-dawn twilight. Continental longitudinal ambiguity is resolved across ITU Regions 1, 2, and 3 from 50/60 Hz mains-hum envelope sidebands, cellular FDD base-station downlink continuum band contrasts (`B12/13` 742 MHz, `B28` 773 MHz, `B20` 806 MHz, `B5` 881 MHz, and `B8` 942 MHz), and VHF FM channel-raster parity (`88–108 MHz` odd/even 100 kHz spacing and `76–87.5 MHz` Japanese broadcast occupancy).

## Requirements and Verification

Runtime execution requires Python 3.10 or newer, `numpy`, `scipy` (optional; falls back to an internal damped Gauss-Newton solver), `pyserial` when `--allow-tx` drives a Flipper Zero over USB CDC, and the `rtl_sdr` command-line utility on `PATH` or pointed to by `RTL_SDR`. Hardware-free verification runs via `python blindfix.py selftest`, which tests single-pass $GM_\oplus$ gravimetry alongside three global `blind-coldstart` syntheses spanning Socorro (`+34.08°, -107.62°`, ITU Region 2, 60 Hz, ascending 780 km `N=11` ring), Munich (`+48.14°, +11.58°`, ITU Region 1, 50 Hz, descending 780 km `N=11` ring), and Wellington (`-41.29°, +174.78°`, Southern Hemisphere ITU Region 3, 50 Hz, ascending 1,050 km `N=12` ring), exiting non-zero if any inversion falls outside tolerance.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Synthesize noisy multi-pass observations across North America, Europe, and Southern Hemisphere Oceania to verify $GM_\oplus$ gravimetry and zero-almanac `blind-coldstart` geolocation without hardware. |
| `pilot` | Key a short sub-GHz OOK650 pulse train (`--allow-tx`) on an unlocked ISM band and measure its harmonic in L-band to determine SDR clock offset in ppm. |
| `leo-arc` | Capture segmented L-band IQ windows (`--freq-mhz`, default `1626.25`) bracketed by Flipper crystal pilot tones and extract carrier Doppler tracks to JSON. |
| `fit-orbit` | Invert a saved `leo-arc` JSON file at a supplied latitude `--lat` for unconstrained spherical altitude, rotating-Earth altitude, and $GM_\oplus$. |
| `coldstart-survey` | Record ITU Region 1/2/3 cellular downlink band ratios, FM channel-raster symmetry, 26–34 MHz MUF profile, 1,090 MHz pulse rate, 50/60 Hz hum, and an L-band pass. |
| `blind-coldstart` | Estimate whole-Earth `(lat, lon)` from a `coldstart-survey` JSON file and two or more coplanar pass JSON files with zero TLEs and zero decoded bits. |
| `tle-locate` | Solve whole-Earth observer coordinates `(lat, lon)` from two saved pass JSON files against an offline three-line TLE file `--tle`. |
| `ephem` | Compute zenith J2000 right ascension and declination, Galactic `(l, b)`, local sidereal time, and Local Standard of Rest radial velocity. |
| `hi-folded` | Run symmetric dual-LO frequency-switched 1,420.4058 MHz radiometry to extract Galactic 21 cm neutral hydrogen velocity profiles. |
| `hi-ref` / `hi-diff` | Record fixed-LO 1,420.4058 MHz power spectral density archives on Galactic plane and high-latitude halo pointings and difference them. |

## Usage

```bash
# Measure live Flipper harmonic transfer standard (or pass --ppm <val> on receive commands without a Flipper)
python blindfix.py pilot --allow-tx

# Record two to three consecutive coplanar LEO passes (~15-25 min apart) and invert orbit
python blindfix.py leo-arc --segments 4 --seg-seconds 45 --allow-tx --out pass1.json
python blindfix.py leo-arc --segments 4 --seg-seconds 45 --allow-tx --out pass2.json
python blindfix.py fit-orbit pass2.json --lat 48.14

# Record physical-layer environment survey + pass and run zero-almanac cold-start fix
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --allow-tx --out survey.json
python blindfix.py blind-coldstart --survey-json survey.json --passes pass1.json pass2.json

# Optional offline TLE benchmark
python blindfix.py tle-locate pass1.json pass2.json --tle catalog.tle
```

## Operational Privacy

Raw pass JSON files written by `leo-arc` and `coldstart-survey` contain UTC burst timestamps and sub-10 Hz carrier Doppler trajectories that `tle-locate` can invert against public satellite catalogs to locate the receiving antenna within several kilometers. The repository `.gitignore` excludes `.iq`, `.npz`, `.tle`, and capture JSON files by default; do not force-add personal RF captures to public repositories.
