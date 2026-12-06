# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, celestial sky-noise tomography, orbital Doppler gravimetry, and 1,420.4058 MHz neutral hydrogen radiometry from raw radio envelopes and natural cosmic emissions alone. At its baseline tier (`--no-satellites --natural-only`), the solver determines whole-Earth observer latitude, hemisphere, and longitude with zero spacecraft, zero oscillator crystal calibration, and zero manmade signals on any generic radio receiver (`cu8`, `cs8`, `cs16`, `cf32`, or stereo `.wav` IQ via `BLINDFIX_IQ_CMD`, or `rtl_sdr` by default). Every constant in the source code is a universal physical or astronomical parameter, namely $(c, GM_\oplus, \Omega_\oplus)$, the WGS84 ellipsoid and $(J_2, J_3)$ zonal gravity constants, J2000 solar and Galactic coordinate elements, thermospheric EUV tangent altitude `160 km`, F2 peak altitude `290 km`, neutral scale height `55 km`, and the 21 cm hyperfine rest frequency, with zero satellite almanacs, zero decoded packet bits, zero hardcoded channel steps, and zero embedded political, coastal, electrical-grid, or broadcast-band maps. Higher-precision orbital tiers layer optionally on top of that foundation: `--no-pilot` projects out per-pass oscillator offset and linear thermal drift in closed form without external frequency references, `hi-pilot` locks absolute receiver `ppm` directly onto Galactic `1,420.40575177 MHz` neutral hydrogen emission via symmetric dual-LO frequency switching, and `--allow-tx` optionally keys an attached Flipper Zero (`0483:5740`) sub-GHz harmonic (`1,301.76 MHz` or `1,260.00 MHz`) for sub-10 Hz intra-pass thermal tracking.

Satellite-free, crystal-independent positioning fuses three natural planetary and astrophysical observables whose bandwidths render parts-per-million local-oscillator tolerances irrelevant. First, an 8-point `24.8–35.5 MHz` (or general `2–36 MHz` shortwave) skywave profile—using IF passband detrending, `p95`/`p99`/`bins_above_6db` occupancy metrics, and PLL-lock gating—is inverted against the 24-hour spherical Chapman photoionization–recombination ODE with zenith optical depth $\tau_{90} = \exp[-(h_{F2}-h_{\mathrm{EUV}})/H_n]$, separating solar-zenith peak cutoff from seasonal day-length fraction. Second, `49.0 / 408.0 / 446.5 MHz` Dicke-ratio Galactic synchrotron drift scans binned across circular `15°` Greenwich Mean Sidereal Time Voronoi cells are matched against a 320-point Fibonacci-sphere upper-hemisphere integral of the Milky Way (`Sagittarius` bulge, `Cygnus`, `Cassiopeia`, `Vela`, and the North Polar Spur), whose `62.87°` Galactic-to-equatorial tilt solves simultaneously for observer latitude, North–South hemisphere, and `23h 56m 04s` sidereal longitude without satellites. Third, `50.3 MHz` 6-meter meteor-scatter and sporadic-E transient pings are evaluated against the 2D horizon-occulted elevation of Earth's ecliptic orbital apex $(\lambda_{\mathrm{apex}} = \lambda_\odot - \pi/2)$; because solar declination $\delta_\odot$ and apex declination $\delta_{\mathrm{apex}}$ satisfy $\sin^2\delta_\odot + \sin^2\delta_{\mathrm{apex}} = \sin^2\varepsilon > 0$ every day of the year, seasonal hemisphere symmetry breaks even on the vernal and autumnal equinoxes.

When faster or sub-10-mile orbital resolution is desired without orbital catalogs or decoded bits, `leo-arc` extracts short L-band bursts using a 2D matched-filter waterfall trigger, continuous-wave preamble estimator, and fourth-power BPSK/QPSK carrier recovery, folding unknown FDMA sub-bands onto a single reference carrier via seventh-order Huber–RANSAC multiplicative Doppler ratio estimation $\rho_k = f_k(t) / f_0(t)$, while `fit-orbit` solves secular $J_2$ oblate trajectories over the rotating WGS84 ellipsoid for shell altitude and planetary $GM_\oplus$. Inside `blind-coldstart`, coplanar passes evaluate a non-perturbative 3D closed-form seed followed by multi-plane Golub–Pereyra variable-projection refinement. In the orbital frame where pass 0 closest approach lies along $+\hat{\mathbf{x}}$ and the orbit normal is $+\hat{\mathbf{z}}$, each coplanar pass $k$ with signed off-track central angle $\tilde{\psi}_k = s_k \lvert \psi_k \rvert$ and secular oblate in-plane phase advance $\Delta u_k = \omega_u(t_k - t_0) - 2\pi m_k / N$ defines the observer's unit vector $\hat{\mathbf{q}}_k = (\cos\tilde{\psi}_k\cos\Delta u_k,\; \cos\tilde{\psi}_k\sin\Delta u_k,\; \sin\tilde{\psi}_k)$. Because the observer rotates relative to the precessing node around Earth's spin axis $\hat{\mathbf{z}}_{\mathrm{spin}}$ at constant latitude $\phi$ through known angles $\Omega_{\mathrm{eff}}(t_j - t_i)$ with $\Omega_{\mathrm{eff}} = \Omega_\oplus - \dot{\Omega}_{J_2}$, every pair and triple of coplanar passes satisfies the exact Euclidean chord and spin-axis cross-product identities:

$$
\cos\phi = \frac{\lVert \hat{\mathbf{q}}_j - \hat{\mathbf{q}}_i \rVert}{2\sin\left(\frac{1}{2}\Omega_{\mathrm{eff}}(t_j - t_i)\right)}, \qquad \hat{\mathbf{z}}_{\mathrm{spin}} = \pm\frac{(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)}{\lVert (\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0) \rVert}, \qquad \cos i = (\hat{\mathbf{z}}_{\mathrm{spin}})_z
$$

Enforcing spherical-cap consistency $(\hat{\mathbf{z}}_{\mathrm{spin}}\cdot\hat{\mathbf{q}}_0)^2 + \cos^2\phi = 1$ across candidate slot counts $N$ selects $(N, \lvert \phi \rvert, i)$ in closed form without small-angle approximations across prograde mid-inclination (`53°`), polar (`86.4°`), and retrograde sun-synchronous (`98.7°`) shells alike. When observations span multiple hours across two or more Walker orbital planes, overlapping windows are de-mixed by single-pass Coriolis branch (`ascending` versus `descending`), balanced across ascending and descending planes, and solved jointly with a shared global shell $(h, i, N)$, Bayesian marginalization over per-satellite station-keeping deadbands, orthogonal ridge projection of per-pass carrier offsets and crystal-free linear thermal drift (`--no-pilot`), and unconstrained per-plane ascending nodes $\Omega_c$ that measure inertial inter-plane node spacings $\Delta\Omega_{\mathrm{ECI}}$, while Earth's pear-shaped third zonal harmonic $J_3$ breaks North–South mirror symmetry via frozen North-Pole perigee $(\omega = +\pi/2)$ radial velocity and altitude asymmetry. Optional VHF/UHF/L-band channels augment indoor short-whip longitude via dual-shell `137.5 MHz` and `436.75 MHz` sun-synchronous 12-hour orbital-plane crossing harmonics and closed-loop Doppler S-curve node inversions gated by secular $J_2$ gravitational sun-synchronicity resonance $(\dot{\Omega}_{J_2} = \dot{\alpha}_\odot)$, plus worldwide `1,090.0 MHz` Anscombe-stabilized pulse rates and fourth-order Wick/Campbell shot-noise cumulants $\kappa_4$ integrated over equal-weight 2-hour circular UTC Voronoi phase cells (`--natural-only` excludes `1,090 MHz`, and `--no-satellites` excludes all orbital channels).

## Requirements and Verification

Runtime execution requires Python 3.10 or newer and `numpy`, with `scipy` optional (falling back to an internal damped Gauss-Newton solver), `pyserial` optional when `--allow-tx` drives a Flipper Zero, and either a custom receiver command in `BLINDFIX_IQ_CMD` or `rtl_sdr` on `PATH` / `RTL_SDR`. Hardware-free verification runs via `python blindfix.py selftest`, testing RANSAC channel fusion and planetary gravimetry alongside nine geographic-data-free `blind-coldstart` syntheses spanning pure satellite-free vernal-equinox Boulder (`+40.01°, -105.27°`, `--no-satellites --natural-only`, zero crystal calibration), HF-deaf pure Galactic-and-meteor Southern Hemisphere Hobart (`-42.88°, +147.33°`, `--no-satellites --natural-only`), crystal-free thermally drifting Lisbon (`+38.72°, -9.14°`, `--no-pilot`, `+54 kHz` offset and `+3.2 Hz/s` uncalibrated warm-up ramp), Socorro (`+34.08°, -107.62°`), descending Munich (`+48.14°, +11.58°`), Southern Hemisphere Wellington (`-41.29°, +174.78°`, 1,050 km `N=12`), mid-morning `53°` Tokyo (`+35.68°, +139.69°`), two-plane Santiago (`-33.45°, -70.67°`), and HF-attenuated indoor Denver (`+39.74°, -104.99°`), exiting non-zero if any inversion falls outside tolerance.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Synthesize noisy observations across nine global benchmarks (including satellite-free equinox and Galactic-only modes, crystal-free thermal drift, multi-plane Walker clusters, and `53°` / `86.4°` / `87.9°` shells) to verify sky navigation, gravimetry, and cold-start geolocation without hardware. |
| `hi-pilot` | Measure absolute receiver `ppm` offset directly off Galactic `1,420.4058 MHz` neutral hydrogen emission via symmetric dual-LO frequency switching. |
| `pilot` | Key a short sub-GHz OOK650 pulse train (`--allow-tx`) on an unlocked band and measure its L-band harmonic to determine receiver clock offset in ppm. |
| `leo-arc` | Capture segmented L-band IQ windows (`--freq-mhz`, default `1626.25`) in crystal-free mode or bracketed by optional crystal pilot tones and extract carrier Doppler tracks to JSON. |
| `fit-orbit` | Fuse unknown FDMA subchannels via 2D RANSAC and invert a saved `leo-arc` JSON file at `--lat` (`--no-pilot` optional) for spherical altitude, rotating-Earth ECI altitude, and planetary `GM`. |
| `coldstart-survey` | Record bracketed F2 skywave, `50.3 MHz` meteor/Es, and `49 / 408 / 446.5 MHz` Galactic Dicke epochs (`--no-satellites` / `--natural-only` optional) plus an optional LEO pass. |
| `blind-coldstart` | Solve whole-Earth `(lat, lon)` from pure celestial/ionospheric sky observables (`--no-satellites --natural-only`) or fuse multi-plane Walker passes (`--no-pilot` optional) and report `conjugate_solutions`. |
| `coldstart-campaign` | Run an unattended multi-hour or 24-hour sky-noise, ionospheric, and optional LEO Doppler campaign (`--out-dir`, `--hours 24`, `--no-satellites`), updating `live_solution.json` as epochs accumulate. |
| `tle-locate` | Solve whole-Earth observer coordinates `(lat, lon)` from two saved pass JSON files against an offline three-line TLE file `--tle`. |
| `ephem` | Compute zenith J2000 right ascension and declination, Galactic `(l, b)`, local sidereal time, and Local Standard of Rest radial velocity. |
| `hi-folded` | Run symmetric dual-LO frequency-switched 1,420.4058 MHz radiometry to extract Galactic 21 cm neutral hydrogen velocity profiles. |
| `hi-ref` / `hi-diff` | Record fixed-LO 1,420.4058 MHz power spectral density archives on Galactic plane and high-latitude halo pointings and difference them. |

## Usage

```bash
# Pure minimalist sky navigation: zero satellites, zero crystal calibration, zero manmade signals
python blindfix.py coldstart-campaign --out-dir sky_run --hours 24 --no-satellites --natural-only
python blindfix.py blind-coldstart --survey-json sky_run/hf_diurnal.json --no-satellites --natural-only

# Optional 21 cm Galactic hydrogen sky frequency calibration (or Flipper sub-GHz harmonic with --allow-tx)
python blindfix.py hi-pilot --cycles 12
python blindfix.py pilot --allow-tx

# Crystal-free (--no-pilot) or pilot-calibrated coplanar LEO Doppler cold-start
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --out survey1.json
python blindfix.py coldstart-survey --segments 3 --seg-seconds 45 --out survey2.json
python blindfix.py blind-coldstart --survey-json survey2.json --passes survey1.json --no-pilot

# Single-pass orbital gravimetry and optional offline TLE benchmark
python blindfix.py fit-orbit survey2.json --lat 48.14 --no-pilot
python blindfix.py tle-locate survey1.json survey2.json --tle catalog.tle
```

## Operational Privacy

Raw pass JSON files written by `leo-arc` and `coldstart-survey` contain UTC burst timestamps and sub-10 Hz carrier Doppler trajectories that `tle-locate` can invert against public satellite catalogs to locate the receiving antenna within several kilometers. The repository `.gitignore` excludes `.iq`, `.npz`, `.tle`, and capture JSON files by default; do not force-add personal RF captures to public repositories.
