# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, sky-noise tomography, blackout UTC clock recovery, signal-origin classification, unlocked interferometry, planetary remote sensing, and 1,420.4058 MHz neutral hydrogen spectroscopy. Every constant in the source is a universal physical or astronomical parameter — $(c, GM_\oplus, \Omega_\oplus)$, WGS84 $(a, f, J_2, J_3)$, J2000 solar and Galactic elements, thermospheric EUV/F2 scale heights (`160 / 290 / 55 km`), and the 21 cm hyperfine rest frequency $\nu_{\mathrm{HI}}$ — with zero satellite almanacs, zero decoded packet bits, and zero political, coastal, electrical-grid, or broadcast maps. Input accepts any generic IQ or stereo `.wav` receiver via `BLINDFIX_IQ_CMD` (`cu8`, `cs8`, `cs16`, `cf32`, `wav`), `rtl_sdr`, or live `kiwi://` and `spyserver://` URIs.

At its minimal pure-natural tier (`locate --no-satellites --natural-only`), single-receiver whole-Earth `(lat, lon)` and hemisphere are solved with zero spacecraft, zero crystal calibration, and zero manmade sources by stacking Spectral-Kurtosis-gated (`|SK| <= 0.20`) `26.5–35.5 MHz` D-region Lyman-$\alpha$ cosmic-noise riometer absorption, co-timed quiet-reference upper-HF and `49 / 73.8 / 151.5 / 408.0 MHz` vs `446.5 MHz` `A-B-B-A` Dicke Galactic synchrotron drift scans (with multi-session inverse-variance Huber thermal regression) matched against a 320-point Fibonacci-sphere Milky Way model, dispersed natural lightning sferic waveguide cutoffs ($f_{c1} = c / 2h$), and sidereal-difference `1,420.4058 MHz` neutral-hydrogen barycentric acceleration interferometry; for rapid 10-minute cold-start windows (`survey --fast-natural`), the solver stacks Rogers–EDGES decametric cosmic-iris and sunlit D-region $1/f^2$ radiative-transfer profiles and 20-cycle Huber Dicke drift (`3.0–29 MHz`), mains-hum-excised 2D dispersive VLF tweek hyperbolas ($m = 1, 2$) with mesospheric shadow plateauing and split-half terminator conversion drift, Bayesian positive-prior Variable Projection wideband Dicke and fixed-pair riometer drift, and crystal-shift-marginalized `21 cm` differential-rotation velocity-profile matching, while multiple 10-minute bursts spanning `>= 1 h` on the same uncalibrated antenna are solved jointly as cross-wave-centered per-band HF/VHF Dicke, `2.0–3.5 kHz` VLF waveguide-trough, tweek-cutoff, and `25.6 / 28.95 MHz` sidereal Milky Way trajectories that cancel static front-end responses and break solstice North/South solar-zenith conjugacy. Dropping `--natural-only` stacks opportunistic unmapped terrestrial scatter on the same single receiver: coherent sub-Hz `26.5–28.4 MHz` skywave terminator phase-path Doppler shifts ($\Delta f \propto +\partial_t \mathrm{MUF}$) with arithmetic switching-comb rejection and passive LO crystal deskewing against continuous local VHF/UHF carriers, vacant-channel `88–108 MHz` and `50.3 MHz` meteor-scatter flux and underdense (`12–320 ms`) ambipolar diffusion decay constants $\tau_{\mathrm{decay}}$ evaluated against Earth's ecliptic orbital apex, `26.5–35.5 MHz` spherical Chapman MUF cutoffs, and `1,090 MHz` diurnal occupancy. Optional orbital tiers extract zero-bit L-band and `137.5 / 436.75 MHz` (`--leo-bands`) LEO/sun-synchronous Doppler tracks (with conjugate-image spur rejection, Costas suppressed-carrier recovery, and same-spacecraft consecutive-orbit self-coplanar pairing) via seventh-order Huber–RANSAC FDMA ratio folding $\rho_k = f_k(t)/f_0(t)$ and solve coplanar passes via closed-form 3D Euclidean chords and Golub–Pereyra variable projection:

$$
\cos\phi = \frac{\lVert \hat{\mathbf{q}}_j - \hat{\mathbf{q}}_i \rVert}{2\sin\left(\frac{1}{2}\Omega_{\mathrm{eff}}(t_j - t_i)\right)}, \qquad \hat{\mathbf{z}}_{\mathrm{spin}} = \pm\frac{(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)}{\lVert (\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0) \rVert}, \qquad \cos i = (\hat{\mathbf{z}}_{\mathrm{spin}})_z
$$

Multi-plane campaigns (`survey --out-dir ... --hours 24`) jointly solve $(h, i, N)$ with station-keeping marginalization and pear-shaped Earth $J_3$ frozen-perigee hemisphere breaking, using `--no-pilot` (receiver pre-warming plus 52 s Newton-cooling exponential projection), `hi --calibrate-ppm` (`1,420.4058 MHz` Galactic hydrogen calibration), or `hi --flipper-pilot --allow-tx` (Flipper Zero `0483:5740` L-band harmonic pilot). On the same sky engine, `locate` recovers absolute UTC across a `±12 h` blackout (`--lat --lon`), audits spoofed receiver coordinates and tampered clocks (`--claimed-lat --claimed-lon`), benchmarks two-pass Doppler fixes against an offline `--tle`, and computes zenith J2000/Galactic coordinates and LSR radial velocity (`--ephem`), while `origin` classifies unknown orbital, airborne, sidereal, stationary, or OTH HF skywave emitters and inverts burst arcs for Keplerian altitude and planetary $GM_\oplus$. When even planetary constants are withheld, `cosmography` reconstructs an unknown world's spin sense, sidereal day, solar day, orbital year, radius $R_p$, mass $GM_p$, surface gravity $g$, oblateness $J_2$, pear asymmetry $J_3$, Clairaut hydrostatic flattening $f_p$, fluid Love number $k_2$, Darwin–Radau polar moment of inertia $C/(M_p R_p^2)$, axial obliquity $\varepsilon$, orbital eccentricity $e$, star distance, and stellar mass $GM_\star$ starting from $(c, \nu_{\mathrm{HI}})$ alone.

Across uncontrolled public or remote receivers (`kiwi://` WebSocket IQ, `spyserver://` TCP IQ, SatNOGS observations, or `.wav`/`.iq` recordings), a composable five-stage interferometric pipeline separates discovery, capture, spectral characterization, baseline vetting, and wavefront inversion so every run shares the same estimator chain. `discover` queries global directories with hardware-homogeneity filtering (`--genuine-kiwi`, separating `66.66 MHz` KiwiSDR DDC pipelines from `122.88 MHz` clones) and 12-sector azimuthal or farthest-point geodesic GDOP stratification; `harvest` (aliased as `capture`) records simultaneous cohorts resampled via 16-tap Kaiser-windowed sinc interpolation onto a sub-sample-aligned common UTC grid while parasitically deskewing free-running crystal radios onto GPSDO anchors; `inspect` stacks local-floor-normalized multi-station PSDs to reject single-site spurs and computes Gabor RMS bandwidth $\beta_{\mathrm{rms}}$ TDOA Cramér–Rao bounds, Spectral Kurtosis, and blind cyclostationary baud or radar-sweep rates; `correlate` extracts sub-band delays and LO offsets via 2D Wiener-SCOT Cross-Ambiguity Functions (`caf`), instantaneous-frequency discriminators (`fm`), or Hanbury Brown–Twiss envelopes (`hbt`) and vets baselines on the biconnected 2-core station graph via Huber–IRLS triangle cycle closure ($\tau_{ij} + \tau_{jk} - \tau_{ik} = 0$); and `array` inverts vetted delays (`--cohort`, `--delays`, or `--all-signals`) across inhomogeneous spherical 1-hop ionospheric skywave group paths $P_1(d, h_{\mathrm{ion}})$ (with midpoint solar-twilight height tilt, per-station ionospheric heights, cross-family DDC bias calibration, leave-one-out and blind sky-audit station quarantine, and Fisher uncertainty ellipses), dispersive twilight/tweek VLF waveguides, 3D spacecraft/extrasolar parallax, 6-DOF FDOA maneuver ($\Delta v$) tracking, and zero-anchor Radio SLAM (`--nodes`). Passive Earth-system modes under `sense` measure coastal HF Bragg ocean surface currents (`--mode bragg`, $\pm\sqrt{g f / \pi c}$), dayside solar X-ray flare D-region fadeouts (`--mode flare`), concentric ionospheric N-wave shockwaves (`--mode shock`), Chapman-stripped crustal or volcanic F2 precursor trends (`--mode tectonic`), oceanic Gigantic Jets and Red Sprites (`--mode sprites`), and map-free continental `50 / 60 Hz` baseband or AM-clutter power-grid torque waves and generator trips (`--mode grid`).

## Setup and Verification

Requires Python 3.10+ and `numpy` (`scipy` optional; `pyserial` optional for `--allow-tx`). `selftest` checks source invariants (every docstring one line and every module-level name bound once) and runs closed-loop algebraic unit tests synthesized from the program's own forward equations; those synthetic numbers do not represent empirical RF hardware accuracy.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Empirical Hardware Results

Field measurements below were recorded on an uncalibrated indoor 8-bit RTL2832U (`0bda:2838`) whip antenna and on coordinate-blind third-party public HF/VLF KiwiSDR and VHF/UHF SpyServer streams, with zero satellite catalogs, zero decoded packet bits, and zero geographic maps.

| Hardware & Mode | Signals Used | Span | Measured Whole-Earth Error |
|---|---|---|---|
| Indoor RTL2832U (`locate`) | L-band LEO Doppler + diurnal sky (`16` passes) | `24 h` | `377 km` MAP / `383 km` mean (`98.9%` hemisphere; `110–170 km` latitude in `2–3` passes) |
| Indoor RTL2832U (`locate --no-satellites`) | Zero satellites (meteors, HF skywave, `1,090 MHz`, Galactic) | `11–18 d` | `530–756 km` MAP (`88.2%–94.8%` hemisphere) |
| Indoor RTL2832U (`locate --no-satellites --natural-only`) | Pure natural Milky Way continuum (`0` satellites, `0` manmade) | `24 h` -> `15.9 d` | `821 km` mean at `24 h` -> `513 km` MAP at `11.4 d` -> `364 km` mean / `396 km` MAP at `15.9 d` |
| Indoor RTL2832U (`locate --no-satellites --natural-only`, short-window) | Pure natural VHF/UHF Dicke + fixed-pair cosmic riometer (`0` satellites, `0` manmade) | `3–10 min` -> `30 min` | `100.0%` true hemisphere across `3 min` (`20/20`), `5 min` (`31/31`), `10 min` (`32/32`), and `30 min` (`32/32`); `2,212–3,083 km` best MAP / `6,651–6,735 km` median (`3–10 min`) -> `3,725 km` `p25` at `30 min` (`1,870 km` best at `15 min`) |
| Public Global WebSDR Diurnal Trajectories (`locate --no-satellites --natural-only`, `4 x 10 min`) | `86` coordinate-blind global HF/VLF WebSDRs recorded across all `4` UTC waves (`59` blind holdout; `131` stations at `>= 3` waves; `0` satellites, `0` manmade) | `8.3 h` (`40 min` RF) | `76.9%` class-balanced hemisphere (`64.9%` North `50/77`, `88.9%` South `8/9`, Fisher `p = 0.0028`; `80.9%` balanced / `4/4` South on `59`-station blind holdout; `75.5%` balanced / `10/11` South across `131` `>= 3`-wave stations, `p = 0.0013`); `314 km` best mean / `447 km` best MAP (`12` `< 2,000 km`, `18` `< 2,500 km`, `30` `< 5,000 km`); `1,872 km` `p10`; `2,753 km` `p25`; `7,079 km` MAP / `7,600 km` mean median (20k permutation `p = 0.0023`, `2.86σ`) |
| Public Global WebSDR Sweep (`locate --no-satellites --natural-only`, `10 min` multi-UTC) | `624` coordinate-blind 10-minute continuous captures (`4` UTC waves `00:00–09:26 UTC`, `20 x 30 s`, `100%` duty) across open global HF/VLF KiwiSDRs & VHF/UHF SpyServers (`0` satellites, `0` manmade) | `10 min` | `69.6%` raw / `54.9%` class-balanced hemisphere (`72.2%` North `416/576`, `37.5%` South `18/48`; up to `58.3%` balanced in Wave 3); `150 km` best MAP / `492 km` best mean (`4` `< 1,000 km`, `26` `< 2,500 km`, `124` `< 5,000 km`); `3,784 km` `p10`; `5,500 km` `p25`; `7,832 km` mean / `7,855 km` MAP median (`7,143 km` Wave 1 MAP median) |
| Public Global WebSDR Sweep (`locate --no-satellites --natural-only`, `5 min`) | `146` coordinate-blind 5-minute continuous captures (`10 x 30 s`, `100%` duty) across open global HF/VLF WebSDRs (`0` satellites, `0` manmade) | `5 min` | `71.9%` true hemisphere (`1,973 km` best MAP / `2,231 km` best mean; `4,565 km` `p10`; `5,923 km` `p25`; `7,796 km` mean / `8,324 km` MAP median) |
| Public Global WebSDR Sweep (`locate --no-satellites --natural-only`, `3 min`) | `309` coordinate-blind 3-minute captures across open global HF/VLF KiwiSDRs & VHF/UHF SpyServers (`0` satellites, `0` manmade) | `3 min` | `67.5%–75.5%` true hemisphere (`76.3%` on `93`-station holdout; `393 km` best MAP / `810 km` best mean; `5,783–6,183 km` `p25`; `8,678–9,400 km` median across unknown heterogeneous antennas) |
| Public Multi-User VHF/UHF SpyServers (`--leo-bands 137.5,436.7 --no-pilot`) | Uncontrolled shared internet radios (North America, East Asia, Southern Hemisphere) | `54–106 h` | `91.2%–99.9%` true hemisphere on all three (`604 km` best fix; `5,276–8,117 km` full-run range under multi-user preemption and `45°` ORBCOMM mixing) |

## Subcommands

Every CLI invocation attaches a top-level `provenance` block classifying toolbox membership (`CORE_BLIND_SKY`, `ZERO_ANCHOR_SLAM`, `CONVENTIONAL_TDOA_TOOLBOX`, `EARTH_SYSTEM_SENSE_TOOLBOX`, `SYNTHETIC_VERIFICATION`) and emits `[ALERT]` lines on `stderr` (suppressible via `--quiet-alerts`) whenever known-station triangulation or human RF signals are used.

| Subcommand | Function |
|---|---|
| `toolbox` | List categorized toolboxes and pure-natural versus human-signal command tiers. |
| `selftest` | Check source invariants and run closed-loop synthetic forward-model unit tests (solver algebra, not empirical RF measurements). |
| `discover` | Query, filter (`--gps-only`, `--genuine-kiwi`, `--bbox`, `--near`), and GDOP-stratify (`--target`) online global KiwiSDR and Airspy SpyServer receivers. |
| `harvest` | Capture synchronized multi-station KiwiSDR + SpyServer IQ cohorts (`--max-stations 0` or `--stations-file`) with 16-tap Kaiser-sinc UTC alignment and crystal deskewing (`--out-dir`). |
| `inspect` | Segment multi-station or single-stream passband signals and compute Gabor RMS bandwidth TDOA CRLBs, Spectral Kurtosis, and cyclostationary symbol/sweep rates. |
| `correlate` | Extract sub-band delays and LO offsets (`--method {auto,caf,scot,fm,hbt}`, `--bandpass-hz`) and vet baselines by 2-core Huber–IRLS triangle cycle closure (`--out`). |
| `locate` | Solve whole-Earth cold-start (`--survey-json`), blackout UTC clock offset (`--lat --lon`), spoof/clock audit (`--claimed-lat --claimed-lon`), `--tle` Doppler fix, or zenith `--ephem`. |
| `origin` | Classify and geolocate an orbital, airborne, sidereal, stationary, or OTH HF skywave emitter from JSON, IQ/WAV, or URI (`--lat --lon`), or invert burst orbits (`--lat`). |
| `array` | Invert spherical skywave/waveguide/3D wavefronts (`--cohort`, `--delays`, `--all-signals`), HBT parallax, 6-DOF FDOA maneuver (`Δv`) state, or zero-anchor Radio SLAM (`--nodes`). |
| `survey` | Record a 10-minute continuous pure-natural burst (`--fast-natural --out`), a bracketed F2/meteor/Galactic snapshot (`--out`), a segmented LEO Doppler arc (`--leo-only --out`), or an unattended finite or indefinite (`--hours 0`) campaign (`--out-dir`, `--leo-bands`) with fsynced append-only `epochs.jsonl` / `hi_21cm_stack.jsonl` journaling, `3m -> 6m -> cruise` spin-up, optional folded `1,420.4 MHz` 21 cm HI stacking (`--with-hi`), and `convergence_history`. |
| `sense` | Passive sensing across `--mode {bragg,flare,shock,tectonic,sprites,grid}` for ocean currents, solar flares, N-wave shockwaves, crustal F2 anomalies, sprites, and `50 / 60 Hz` AC grids. |
| `hi` | Run `1,420.4058 MHz` 21 cm neutral-hydrogen spectroscopy (dual-LO folded, `--save-ref`, `--diff`) or oscillator `ppm` calibration (`--calibrate-ppm`, `--flipper-pilot --allow-tx`). |
| `cosmography` | Reconstruct an unknown planet's spin, radius, mass, gravity, $J_2 / J_3$, interior invariants, obliquity, eccentricity, and host star mass from $(c, \nu_{\mathrm{HI}})$ alone. |

## Usage

```bash
# Minimalist sky navigation (10-minute burst or multi-hour campaign), blackout UTC clock recovery, and anti-spoofing audit
python blindfix.py survey --fast-natural --duration-s 600 --no-satellites --natural-only --out sky_10m.json
python blindfix.py locate --survey-json sky_10m.json --no-satellites --natural-only
python blindfix.py survey --out-dir sky_run --hours 24 --no-satellites --natural-only
python blindfix.py locate --survey-json sky_run/hf_diurnal.json --no-satellites --natural-only
python blindfix.py locate --survey-json sky_run/hf_diurnal.json --lat 39.74 --lon -104.99
python blindfix.py locate --survey-json sky_run/hf_diurnal.json --claimed-lat 51.50 --claimed-lon -0.12

# Granular global SDR discovery, synchronized harvesting, passband inspection, cycle-closure correlation, and skywave TDOA
python blindfix.py discover --freq-khz 11175 --gps-only --genuine-kiwi --max-stations 32 --out cohort_rx.txt
python blindfix.py harvest --freq-khz 11175 --stations-file cohort_rx.txt --seconds 15 --out-dir cohort_11175
python blindfix.py inspect cohort_11175
python blindfix.py correlate --cohort cohort_11175 --bandpass-hz -1800 1800 --method auto --out delays.json
python blindfix.py array --delays delays.json --freq-mhz 11.175 --propagation skywave
python blindfix.py array --cohort cohort_11175 --all-signals
python blindfix.py array --nodes rx0.json rx1.json rx2.json rx3.json rx4.json
python blindfix.py cosmography unknown_world_archive.json

# Earth-system remote sensing and 21 cm neutral-hydrogen spectroscopy
python blindfix.py sense --mode bragg --iq-file coastal_14mhz.wav --freq-mhz 14.0
python blindfix.py sense --mode flare --stations -8.05,-34.88,fl0.json 14.72,-17.46,fl1.json 28.46,-16.25,fl2.json 38.72,-9.14,fl3.json
python blindfix.py sense --mode tectonic --stations-file tectonic_stations.txt
python blindfix.py sense --mode sprites --paths 40.68,-74.04,38.72,-9.14,p0.json 25.76,-80.19,14.72,-17.46,p1.json 18.47,-66.11,28.46,-16.25,p2.json
python blindfix.py sense --mode grid --stations 33.75,-84.39,g0.cf32 39.95,-75.17,g1.cf32 41.88,-87.63,g2.cf32 29.76,-95.37,g3.cf32 --rate-hz 400
python blindfix.py hi --lat 40.0 --lon -105.3 --cycles 10
```

## Operational Privacy

Capture JSON files written by `survey` contain UTC timestamps and carrier Doppler tracks that `locate --tle` can invert against public catalogs to locate the receiving antenna within several kilometers. `.gitignore` excludes `.iq`, `.npz`, `.tle`, `.jsonl`, `.bak`, and capture JSON files by default.
