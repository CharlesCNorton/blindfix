# blindfix

`blindfix.py` is a single-file Python instrument for almanac-free, geographic-data-free, zero-bit terrestrial geolocation, sky-noise tomography, blackout UTC clock recovery, signal-origin classification, planetary remote sensing, and 1,420.4058 MHz neutral hydrogen radiometry. Every constant in the source is a universal physical or astronomical parameter — $(c, GM_\oplus, \Omega_\oplus)$, WGS84 $(a, f, J_2, J_3)$, J2000 solar and Galactic elements, thermospheric EUV/F2 scale heights (`160 / 290 / 55 km`), and the 21 cm hyperfine rest frequency $\nu_{\mathrm{HI}}$ — with zero satellite almanacs, zero decoded packet bits, and zero political, coastal, electrical-grid, or broadcast maps. Input accepts any generic IQ or stereo `.wav` receiver via `BLINDFIX_IQ_CMD` (`cu8`, `cs8`, `cs16`, `cf32`, `wav`) or `rtl_sdr` by default.

At its baseline tier (`--no-satellites --natural-only`), whole-Earth `(lat, lon)` and hemisphere are solved with zero spacecraft, zero crystal calibration, and zero manmade signals by fusing three natural observables: `24.8–35.5 MHz` (or `2–36 MHz`) skywave cutoffs inverted against a spectral longitudinal-Fourier solver for the 24-hour spherical Chapman photoionization–recombination ODE, `49 / 408 / 446.5 MHz` Dicke-ratio Galactic synchrotron drift scans matched against a 320-point Fibonacci-sphere upper-hemisphere Milky Way model, and `50.3 MHz` meteor-scatter pings evaluated against the horizon-occulted elevation of Earth's ecliptic orbital apex $(\sin^2\delta_\odot + \sin^2\delta_{\mathrm{apex}} = \sin^2\varepsilon > 0)$. Optional orbital tiers extract zero-bit L-band and `137.5 / 436.75 MHz` sun-synchronous Doppler tracks via seventh-order Huber–RANSAC FDMA ratio folding $\rho_k = f_k(t)/f_0(t)$ and solve coplanar passes via closed-form 3D Euclidean chords and Golub–Pereyra variable projection:

$$
\cos\phi = \frac{\lVert \hat{\mathbf{q}}_j - \hat{\mathbf{q}}_i \rVert}{2\sin\left(\frac{1}{2}\Omega_{\mathrm{eff}}(t_j - t_i)\right)}, \qquad \hat{\mathbf{z}}_{\mathrm{spin}} = \pm\frac{(\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0)}{\lVert (\hat{\mathbf{q}}_1 - \hat{\mathbf{q}}_0) \times (\hat{\mathbf{q}}_2 - \hat{\mathbf{q}}_0) \rVert}, \qquad \cos i = (\hat{\mathbf{z}}_{\mathrm{spin}})_z
$$

Multi-plane campaigns jointly solve $(h, i, N)$ with station-keeping marginalization and pear-shaped Earth $J_3$ frozen-perigee hemisphere breaking, using `--no-pilot` (receiver pre-warming plus 52 s Newton-cooling exponential projection), `hi-pilot` (`1,420.4058 MHz` Galactic hydrogen calibration), or `--allow-tx` (Flipper Zero `0483:5740` L-band harmonic pilot). At a calibrated station, `blind-clock` recovers absolute UTC across a `±12 h` blackout and `blind-origin` classifies and locates unknown orbital, airborne, sidereal, stationary, or over-the-horizon shortwave skywave emitters. When even planetary constants are withheld, `blind-cosmography` reconstructs an unknown world's spin sense, sidereal day, solar day, orbital year, radius $R_p$, mass $GM_p$, surface gravity $g$, oblateness $J_2$, pear asymmetry $J_3$, Clairaut hydrostatic flattening $f_p$, fluid Love number $k_2$, Darwin–Radau polar moment of inertia $C/(M_p R_p^2)$, axial obliquity $\varepsilon$, orbital eccentricity $e$, star distance, and stellar mass $GM_\star$ starting from $(c, \nu_{\mathrm{HI}})$ alone.

Across uncontrolled public or remote receivers (`kiwi://` WebSocket IQ, `spyserver://` TCP IQ, SatNOGS observations, or `.wav`/`.iq` recordings), `blind-harvest` and `--auto-global` (`--max-stations 0` for the full ~950+ online KiwiSDR and Airspy SpyServer pool) capture maximum-aperture cohorts in bounded-concurrency waves while parasitically deskewing free-running crystal radios onto GPSDO-nanosecond anchors via shared in-band carriers and HBT sferic envelopes. On those cohorts, `blind-array` performs unlocked Hanbury Brown–Twiss intensity interferometry — separating extrasolar plane waves from curved terrestrial, LEO, GEO, and cislunar wavefronts — and 6-DOF multi-station FDOA state and thruster-burn $(\Delta v)$ estimation, while `blind-slam` assimilates anonymous, zero-coordinate, clock-skewed, crystal-drifting receivers by weighting each node's `blind-coldstart` sky posterior into Huber-robust 2D/3D receiver–emitter bundle adjustment with closed-form clock-offset and drift-rate projection. Scaling across hundreds of stations (`--auto-global`, `--stations-file`, or `--slam-nodes`), `blind-haloscope` forms a planetary-scale haloscope for ultralight axions $(g_{a\gamma\gamma})$ and dark photons $(\varepsilon)$: a mixed radial/vector-spherical-harmonic curl–curl and compressional Alfvén fast-wave solver computes the 3D solar-asymmetric Chapman cavity and $\mathrm{O}^+$ magnetosonic eigenmodes, form factors $C$, and Sikivie sensitivity, while a rank-$M$ Gram cross-spectral detector and Standard Halo Model de Broglie coherence kernel $(v_{\mathrm{phase}} = c^2 / v_{\mathrm{halo}} \approx 1.2 \times 10^3 c)$ reject local RFI, wideband MSK broadcasts, and subluminal/luminal waves to measure or bound $(\varepsilon, g_{a\gamma\gamma})$ and the Cygnus halo wind. Passive planetary sensing subcommands ingest raw IQ, `.wav`, `kiwi://`, `spyserver://`, or JSON streams to audit spoofed receiver coordinates and tampered clocks (`blind-audit`), measure coastal HF Bragg ocean currents $(\pm\sqrt{g f / \pi c})$, dayside solar X-ray flare D-region fadeouts, and concentric ionospheric N-wave shockwaves (`blind-sense`), strip global Chapman solar storms to isolate localized crustal F2 precursor trends (`blind-tectonic`), locate oceanic Gigantic Jets and Red Sprites via waveguide sferic TDOA and minor-arc Early/Fast corridors (`blind-sprites`), and track continental `50 / 60 Hz` baseband or AM-clutter power-grid torque waves and generator-trip wavefronts without grid maps (`blind-grid`).

## Setup and Verification

Requires Python 3.10+ and `numpy` (`scipy` optional; `pyserial` optional for `--allow-tx`). Hardware-free verification across all navigation, interferometry, SLAM, planetary sensing, and Tabula Rasa cosmography solvers runs via `selftest`.

```bash
pip install -r requirements.txt
python blindfix.py selftest
```

## Subcommands

| Subcommand | Function |
|---|---|
| `selftest` | Run hardware-free verification across sky navigation, crystal-free Doppler, UTC recovery, HBT interferometry, zero-anchor SLAM, planetary sensing, and alien cosmography. |
| `blind-coldstart` | Solve whole-Earth `(lat, lon)` from natural sky observables (`--no-satellites --natural-only`) or multi-plane orbital passes (`--no-pilot` optional). |
| `coldstart-campaign` | Run an unattended multi-hour or 24-hour sky-noise, ionospheric, and optional LEO Doppler campaign (`--out-dir`, `--no-satellites`). |
| `coldstart-survey` | Record bracketed F2 skywave, `50.3 MHz` meteor, and `49 / 408 / 446.5 MHz` Galactic epochs plus an optional LEO pass. |
| `blind-clock` | Recover absolute UTC clock offset and ISO-8601 timestamp at a known `(--lat, --lon)` during a GPS/NTP blackout. |
| `blind-origin` | Classify and geolocate an unknown orbital, airborne, sidereal, stationary, or OTH HF skywave emitter from JSON or raw IQ/WAV at `(--lat, --lon)`. |
| `blind-array` | Aggregate uncontrolled public/remote receivers (`kiwi://`, `spyserver://`, `.wav`, `.iq`, `--satnogs-obs`) via HBT wavefront-parallax interferometry or 6-DOF FDOA with thruster-burn detection. |
| `blind-slam` | Assimilate 4+ anonymous, zero-coordinate, clock-skewed receivers (`--nodes`) via autonomous sky seeding and joint receiver–emitter bundle adjustment. |
| `blind-cosmography` | Reconstruct an unknown planet's spin, radius, mass, gravity, $J_2 / J_3$, obliquity, orbit, and host star mass from $(c, \nu_{\mathrm{HI}})$ alone. |
| `blind-audit` | Audit an untrusted receiver's self-reported `(--claimed-lat, --claimed-lon)` and UTC clock against physical sky observables. |
| `blind-sense` | Measure coastal HF Bragg ocean currents (`--iq-file`), dayside solar X-ray flares (`--flare-stations`), or ionospheric N-wave shockwaves (`--shock-stations`). |
| `blind-tectonic` | Strip global Chapman solar weather across 6+ stations (`--stations`) to isolate localized crustal or volcanic F2 anomalies. |
| `blind-sprites` | Locate oceanic Gigantic Jets and Red Sprites (`--paths`) combining waveguide sferic TDOA with Early/Fast perturbed skywave corridors. |
| `blind-grid` | Auto-detect `50 / 60 Hz` combs, cluster synchronous AC interconnections, measure `0.12–0.85 Hz` torque twist waves, and triangulate generator trips (`--stations`). |
| `blind-haloscope` | Search multi-station streams (`--auto-global`, `--stations-file`, `--slam-nodes`) and 3D Chapman cavity / Alfvén fast-wave eigenmodes (`--modes-only`) for ultralight axion $(g_{a\gamma\gamma})$ and dark-photon $(\varepsilon)$ conversion. |
| `blind-harvest` | Discover and record all reachable online KiwiSDR + Airspy SpyServer receivers (`--max-stations 0`) with GPSDO nanosecond sync and crystal deskewing (`--out-dir`). |
| `hi-pilot` / `pilot` | Measure receiver `ppm` off Galactic `1,420.4058 MHz` hydrogen (`hi-pilot`) or a Flipper sub-GHz harmonic (`pilot --allow-tx`). |
| `leo-arc` / `fit-orbit` | Capture segmented L-band carrier bursts (`leo-arc`) and invert for spherical/oblate altitude and planetary `GM` (`fit-orbit`). |
| `tle-locate` / `ephem` | Benchmark two-pass geolocation against an offline `--tle` file (`tle-locate`) or print zenith J2000/Galactic coordinates and LSR velocity (`ephem`). |
| `hi-folded` / `hi-ref` / `hi-diff` | Run symmetric dual-LO frequency-switched (`hi-folded`) or fixed-LO ON/OFF (`hi-ref`, `hi-diff`) `1,420.4058 MHz` 21 cm spectroscopy. |

## Usage

```bash
# Minimalist sky navigation: zero satellites, zero crystal calibration, zero manmade signals
python blindfix.py coldstart-campaign --out-dir sky_run --hours 24 --no-satellites --natural-only
python blindfix.py blind-coldstart --survey-json sky_run/hf_diurnal.json --no-satellites --natural-only

# Location-blind parasitic Radio SLAM (zero coordinates, untrusted clocks) & Tabula Rasa cosmography
python blindfix.py blind-slam --nodes rx0.json rx1.json rx2.json rx3.json rx4.json
python blindfix.py blind-cosmography unknown_world_archive.json

# Uncontrolled HBT parallax interferometry, ocean/flare/shockwave sensing, sprites, tectonic, and grid
python blindfix.py blind-array --stations 38.43,-79.84,kiwi://host1:8073/14074/8 53.23,-2.30,kiwi://host2:8073/14074/8 18.34,-66.75,rx3.wav
python blindfix.py blind-sense --iq-file coastal_14mhz.wav --freq-mhz 14.0
python blindfix.py blind-sense --flare-stations -8.05,-34.88,fl0.json 14.72,-17.46,fl1.json 28.46,-16.25,fl2.json 38.72,-9.14,fl3.json
python blindfix.py blind-tectonic --stations 35.68,139.69,s0.json 36.20,138.25,s1.json 35.18,136.91,s2.json 38.27,140.87,s3.json 43.06,141.35,s4.json 33.59,130.40,s5.json
python blindfix.py blind-sprites --paths 40.68,-74.04,38.72,-9.14,p0.json 25.76,-80.19,14.72,-17.46,p1.json 18.47,-66.11,28.46,-16.25,p2.json
python blindfix.py blind-grid --stations 33.75,-84.39,g0.cf32 39.95,-75.17,g1.cf32 41.88,-87.63,g2.cf32 29.76,-95.37,g3.cf32 --rate-hz 400
python blindfix.py blind-harvest --freq-khz 20.0 --seconds 8 --out-dir global_pool --max-stations 0
python blindfix.py blind-haloscope --stations-file global_pool/stations.txt --freq-hz 20000 --rate-hz 12000
```

## Operational Privacy

Capture JSON files written by `leo-arc` and `coldstart-survey` contain UTC timestamps and carrier Doppler tracks that `tle-locate` can invert against public catalogs to locate the receiving antenna within several kilometers. `.gitignore` excludes `.iq`, `.npz`, `.tle`, and capture JSON files by default.
