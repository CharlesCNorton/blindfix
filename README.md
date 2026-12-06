# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, sky-noise tomography, blackout UTC clock recovery, signal-origin classification, unlocked interferometry, planetary remote sensing, and 1,420.4058 MHz neutral hydrogen spectroscopy. Every constant in the source is a universal physical or astronomical parameter — $(c, GM_\oplus, \Omega_\oplus)$, WGS84 $(a, f, J_2, J_3)$, J2000 solar and Galactic elements, thermospheric EUV/F2 scale heights (`160 / 290 / 55 km`), and the 21 cm hyperfine rest frequency $\nu_{\mathrm{HI}}$ — with zero satellite almanacs, zero decoded packet bits, and zero political, coastal, electrical-grid, or broadcast maps. Input accepts any generic IQ or stereo `.wav` receiver via `BLINDFIX_IQ_CMD` (`cu8`, `cs8`, `cs16`, `cf32`, `wav`), `rtl_sdr`, or live `kiwi://` and `spyserver://` URIs.

At its baseline tier (`locate --no-satellites --natural-only`), whole-Earth `(lat, lon)` and hemisphere are solved with zero spacecraft, zero crystal calibration, and zero manmade signals by fusing three natural observables: `24.8–35.5 MHz` skywave cutoffs inverted against a spectral longitudinal-Fourier solver for the 24-hour spherical Chapman photoionization–recombination ODE, `49 / 408 / 446.5 MHz` Dicke-ratio Galactic synchrotron drift scans matched against a 320-point Fibonacci-sphere upper-hemisphere Milky Way model, and `50.3 MHz` meteor-scatter pings evaluated against the horizon-occulted elevation of Earth's ecliptic orbital apex $(\sin^2\delta_\odot + \sin^2\delta_{\mathrm{apex}} = \sin^2\varepsilon > 0)$. Optional orbital tiers extract zero-bit L-band and `137.5 / 436.75 MHz` sun-synchronous Doppler tracks via seventh-order Huber–RANSAC FDMA ratio folding $\rho_k = f_k(t)/f_0(t)$ and solve coplanar passes via closed-form 3D Euclidean chords and Golub–Pereyra variable projection:

$$
\cos\phi = \frac{\lVert \hat{\mathbf{q}}_j - \hat{\mathbf{q}}_i \rVert}{2\sin\left(\frac{1}{2}\Omega_{\mathrm{eff}}(t_j - t_i)\right)}, \qquad \hat{\mathbf{z}}_{\mathrm{spin}} = \pm\frac{(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)}{\lVert (\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0) \rVert}, \qquad \cos i = (\hat{\mathbf{z}}_{\mathrm{spin}})_z
$$

Multi-plane campaigns (`survey --out-dir ... --hours 24`) jointly solve $(h, i, N)$ with station-keeping marginalization and pear-shaped Earth $J_3$ frozen-perigee hemisphere breaking, using `--no-pilot` (receiver pre-warming plus 52 s Newton-cooling exponential projection), `hi --calibrate-ppm` (`1,420.4058 MHz` Galactic hydrogen calibration), or `hi --flipper-pilot --allow-tx` (Flipper Zero `0483:5740` L-band harmonic pilot). On the same sky engine, `locate` recovers absolute UTC across a `±12 h` blackout (`--lat --lon`), audits spoofed receiver coordinates and tampered clocks (`--claimed-lat --claimed-lon`), benchmarks two-pass Doppler fixes against an offline `--tle`, and computes zenith J2000/Galactic coordinates and LSR radial velocity (`--ephem`), while `origin` classifies unknown orbital, airborne, sidereal, stationary, or OTH HF skywave emitters and inverts burst arcs for Keplerian altitude and planetary $GM_\oplus$. When even planetary constants are withheld, `cosmography` reconstructs an unknown world's spin sense, sidereal day, solar day, orbital year, radius $R_p$, mass $GM_p$, surface gravity $g$, oblateness $J_2$, pear asymmetry $J_3$, Clairaut hydrostatic flattening $f_p$, fluid Love number $k_2$, Darwin–Radau polar moment of inertia $C/(M_p R_p^2)$, axial obliquity $\varepsilon$, orbital eccentricity $e$, star distance, and stellar mass $GM_\star$ starting from $(c, \nu_{\mathrm{HI}})$ alone.

Across uncontrolled public or remote receivers (`kiwi://` WebSocket IQ, `spyserver://` TCP IQ, SatNOGS observations, or `.wav`/`.iq` recordings), `harvest` and `--auto-global` (`--max-stations 0` for the full online KiwiSDR and Airspy SpyServer pool) capture maximum-aperture cohorts in bounded-concurrency waves while parasitically deskewing free-running crystal radios onto GPSDO-nanosecond anchors via shared in-band carriers and HBT sferic envelopes. On those cohorts, `array` performs unlocked Hanbury Brown–Twiss intensity interferometry — separating extrasolar plane waves from curved terrestrial, LEO, GEO, and cislunar wavefronts — 6-DOF multi-station FDOA state and thruster-burn $(\Delta v)$ estimation, and zero-anchor Radio SLAM (`--nodes`) assimilating anonymous, coordinate-free, clock-skewed, crystal-drifting receivers via sky-seeded 2D/3D Huber bundle adjustment. Passive Earth-system modes under `sense` measure coastal HF Bragg ocean surface currents (`--mode bragg`, $\pm\sqrt{g f / \pi c}$), dayside solar X-ray flare D-region fadeouts (`--mode flare`), concentric ionospheric N-wave shockwaves (`--mode shock`), Chapman-stripped crustal or volcanic F2 precursor trends (`--mode tectonic`), oceanic Gigantic Jets and Red Sprites (`--mode sprites`), and map-free continental `50 / 60 Hz` baseband or AM-clutter power-grid torque waves and generator trips (`--mode grid`).

## Setup and Verification

Requires Python 3.10+ and `numpy` (`scipy` optional; `pyserial` optional for `--allow-tx`). Hardware-free verification across all navigation, interferometry, SLAM, planetary sensing, gravimetry, and Tabula Rasa cosmography engines runs via `selftest`.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Run hardware-free synthetic verification across sky navigation, crystal-free Doppler, UTC recovery, HBT interferometry, zero-anchor SLAM, Earth-system sensing, and alien cosmography. |
| `survey` | Record a bracketed F2/meteor/Galactic snapshot (`--out`), a segmented L-band LEO Doppler arc (`--leo-only --out`), or an unattended multi-hour campaign (`--out-dir --hours`). |
| `harvest` | Discover and capture all reachable online KiwiSDR + Airspy SpyServer receivers (`--max-stations 0`) with GPSDO nanosecond sync and crystal deskewing (`--out-dir`). |
| `locate` | Solve whole-Earth cold-start (`--survey-json`), blackout UTC clock offset (`--lat --lon`), spoof/clock audit (`--claimed-lat --claimed-lon`), `--tle` Doppler fix, or zenith `--ephem`. |
| `origin` | Classify and geolocate an orbital, airborne, sidereal, stationary, or OTH HF skywave emitter from JSON, IQ/WAV, or URI (`--lat --lon`), or invert burst orbits (`--lat`). |
| `array` | Run multi-station HBT wavefront-parallax interferometry, 6-DOF FDOA maneuver (`Δv`) estimation (`--stations` / `--stations-file` / `--auto-global`), or zero-anchor Radio SLAM (`--nodes`). |
| `sense` | Passive sensing across `--mode {bragg,flare,shock,tectonic,sprites,grid}` for ocean currents, solar flares, N-wave shockwaves, crustal F2 anomalies, sprites, and `50 / 60 Hz` AC grids. |
| `hi` | Run `1,420.4058 MHz` 21 cm neutral-hydrogen spectroscopy (dual-LO folded, `--save-ref`, `--diff`) or oscillator `ppm` calibration (`--calibrate-ppm`, `--flipper-pilot --allow-tx`). |
| `cosmography` | Reconstruct an unknown planet's spin, radius, mass, gravity, $J_2 / J_3$, interior invariants, obliquity, eccentricity, and host star mass from $(c, \nu_{\mathrm{HI}})$ alone. |

## Usage

```bash
# Minimalist sky navigation, blackout UTC clock recovery, and anti-spoofing audit
python blindfix.py survey --out-dir sky_run --hours 24 --no-satellites --natural-only
python blindfix.py locate --survey-json sky_run/hf_diurnal.json --no-satellites --natural-only
python blindfix.py locate --survey-json sky_run/hf_diurnal.json --lat 39.74 --lon -104.99
python blindfix.py locate --survey-json sky_run/hf_diurnal.json --claimed-lat 51.50 --claimed-lon -0.12

# Global SDR harvesting, HBT interferometry, zero-anchor Radio SLAM, and Tabula Rasa cosmography
python blindfix.py harvest --freq-khz 20.0 --seconds 8 --out-dir global_pool --max-stations 0
python blindfix.py array --stations-file global_pool/stations.txt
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

Capture JSON files written by `survey` contain UTC timestamps and carrier Doppler tracks that `locate --tle` can invert against public catalogs to locate the receiving antenna within several kilometers. `.gitignore` excludes `.iq`, `.npz`, `.tle`, and capture JSON files by default.
