# ANTRAPHON Empirical Hardware Benchmarks

This document records 18 hardware runs and their recorded replay results from the original iPhone bench campaign. Reproducing those rows requires the original audio and calibration snapshots.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks_minimal_dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks_minimal_light.png" />
    <img src="assets/benchmarks_minimal_light.png" alt="ANTRAPHON Empirical Hardware Benchmarks" width="100%" />
  </picture>
</p>

---

## 1. Test Apparatus & Acquisition Configuration

All 18 hardware runs below were collected on a physical dry PVC pipe using a commodity smartphone with zero dedicated sensing hardware (`$0` incremental transducer cost):

| Parameter | Value |
| :--- | :--- |
| **Test Duct** | `50.0 cm × 25.0 mm` ID dry, air-filled straight PVC pipe (open far end) |
| **Ambient Speed of Sound** | `25 °C` (`c ≈ 346.5 m/s`) |
| **Plane-Wave First-Mode Cutoff** | $f_c = 1.841\,c / (\pi D) \approx 8.12\text{ kHz}$ |
| **Sensor Hardware** | iPhone speaker + microphone over local TLS Web Audio (`phone_bridge.py`) mirrored live to desktop console (`app.py`) |
| **Sample Rate & Format** | `48,000 Hz`, float32 full-duplex PCM (`ScriptProcessorNode`) |
| **Excitation Waveform** | Farina Exponential Sine Sweep (`1.0–4.8 kHz`, matching empirical iOS browser microphone passband) |
| **Sweep Schedule** | `5` repetitions × `0.30 s` sweep (`0.15 s` gap, `~2.2 s` active acoustic acquisition after `0.55 s` hands-off start delay) |
| **Nominal Spatial Resolution** | $\Delta x_{\text{nominal}} = c / (2\,\Delta f) \approx 4.56\text{ cm}$ (`3.8 kHz` effective bandwidth) |
| **Range Origin Mode** | `direct_approximate` (open-pipe calibration without rigid-cap anchor) |
| **Detection & Safety Gates** | `6σ` signal-free noise threshold · `min_cancellation_db = 12.0 dB` · `5/5` (`>= 0.85`) WebAudio sweep agreement · standing-wave plateau guard (`median/max >= 0.78`) |

---

## 2. Headline Summary (18 Logged Hardware Runs)

| Validation Metric | Observed Result | Scope / Notes |
| :--- | :--- | :--- |
| **Total Logged Hardware Runs** | **18 runs** (4 sessions) | `5` clean empty controls · `10` physical obstruction runs · `3` fault/coupling captures |
| **Clean Empty-Pipe Controls** | **0 / 5 internal false positives** | `3/5` `no_detectable_anomaly` (`Clear`) · `1/5` `anomaly_suspected` (`Far-End Change Noted`) · `1/5` gated `inconclusive` (`11.30 dB` under `alpha=0.163`) |
| **Interior Obstruction Detection** | **4 / 4 passing localized** (`4/5` total) | Localized at `13.71 cm`, `18.77 cm`, `20.21 cm`, `29.23 cm` (`6.2 σ – 17.6 σ`); 1 capture gated `inconclusive` (`11.85 dB < 12.0 dB`) |
| **Near-End Dead-Zone Disambiguation** | **2 / 2 flagged `anomaly_suspected`** | `CHECK NEAR END`: `95.5%` far-end echo attenuation (`~3 cm` plug) & `15.5 σ` dead-zone echo (`~5 cm` block) |
| **Far-End Exit-Zone Advisory** | **3 / 3 flagged `anomaly_suspected`** | `CHECK FAR END`: `36.8%` & `41.0%` far-end attenuation + `10.1 σ` exit-zone change |
| **Fault & Coupling Rejection** | **3 / 3 returned `inconclusive`** | Shifted fixture (`0/5` sweeps), standing-wave ring (`11.28 dB`), and Sweep-0 tap transient (`4/5` agreement) |
| **Peak Direct-Path Cancellation** | **41.27 dB** | Sub-sample fractional-delay alignment (`155727Z_7731eb`) |
| **Automated Software Test Suite** | `python -m pytest -q` | Synthetic DSP, bridge, replay, fusion, and console regression checks |

---

## 3. Complete 18-Run Empirical Benchmark Ledger

During the original campaign, each row was checked by replaying the archived `raw.wav` + `scan_metadata.json` + `baseline_snapshot.npz` directly through `antraphon.storage.replay_saved_scan`.

> **Column definitions:**
> - **Sweep Spread (`max−min`)**: full peak-position range across individual aligned sweeps (`repeatability_spread_cm`); measures sweep-to-sweep **repeatability**, not independently ruler-verified localization accuracy.
> - **Peak SNR**: primary peak envelope amplitude relative to signal-free `noise_sigma` (`σ`).
> - **Far-End Drop**: measured fractional attenuation of the open-end termination reflection relative to the empty-pipe baseline (`far_end_shadowing_ratio`).

### A. Clean Empty-Pipe Controls (5 Runs — 0 / 5 Internal False Positives)

| Batch | Scan ID | Physical Condition | DSP Verdict | Occlusion / Advisory | Far-End Drop | Direct Cancel | Direct SNR | Sweeps |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| B0 | `150617Z_077490` | Empty open pipe | `no_detectable_anomaly` | `Clear` | `0.0%` | `14.27 dB` | `34.25 dB` | `5/5` |
| B0 | `150633Z_1fcbf5` | Empty open pipe (`alpha=0.163` gain drop) | `inconclusive` | `Gated (< 12.0 dB scaled cancel)` | `—` | `11.30 dB` | `29.69 dB` | `5/5` |
| B0 | `154357Z_93c83f` | Empty open pipe | `anomaly_suspected` | `Far-End Change Noted` (`24.5 σ` exit drift) | `0.0%` | `13.19 dB` | `38.12 dB` | `5/5` |
| B1 | `195922Z_8d1beb` | Empty open pipe | `no_detectable_anomaly` | `Clear` | `4.3%` | `16.70 dB` | `26.18 dB` | `5/5` |
| B2 | `201927Z_d530b0` | Empty open pipe | `no_detectable_anomaly` | `Clear` | `0.0%` | `30.25 dB` | `42.46 dB` | `5/5` |

### B. Interior Obstruction Localization (5 Runs — 4 / 4 Quality-Passing Localized, 1 Marginal Gated `inconclusive`)

| Batch | Scan ID | Physical Object (Placement Label) | DSP Verdict | Est. Location | Sweep Spread (`max−min`) | Peak SNR | Severity Grade | Direct Cancel | Direct SNR | Sweeps |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| B1 | `200146Z_6874ef` | Dense snack block near start | `inconclusive` (`RETRY`) | `—` | `—` | `—` | `Gated (< 12.0 dB floor)` | `11.85 dB` | `38.29 dB` | `5/5` |
| B1 | `195702Z_12a4ce` | Ballpoint pen (mid-pipe) | `anomaly_detected` | **`13.71 cm`** | `0.00 cm` | `17.6 σ` | `Moderate (Partial)` | `19.30 dB` | `41.09 dB` | `5/5` |
| B2 | `202018Z_7901fc` | Ballpoint pen (front `~7–10 cm`, body to `~21 cm`) | `anomaly_detected` | **`18.77 cm`** | `2.17 cm` | `6.2 σ` | `Moderate (Partial)` | `25.23 dB` | `41.30 dB` | `5/5` |
| B0 | `155110Z_6c0c12` | Ballpoint pen (mid-pipe) | `anomaly_detected` | **`20.21 cm`** | `1.44 cm` | `12.6 σ` | `Moderate (Partial)` | `30.67 dB` | `42.62 dB` | `5/5` |
| B0 | `155727Z_7731eb` | Thin cloth ID-card lanyard strap | `anomaly_detected` | **`29.23 cm`** | `0.36 cm` | `7.7 σ` | `Low (Minor Discontinuity)` | **`41.27 dB`** | `42.36 dB` | `5/5` |

### C. Near-End Dead-Zone Disambiguation (2 Runs — 2 / 2 Flagged `CHECK NEAR END`)

Objects placed inside the `0–9.1 cm` speaker-to-microphone near-end guard cannot be directly localized from a single end without directional ambiguity. ANTRAPHON detects both **strong near-end dead-zone reflections** and **measured far-end echo attenuation** to advise inspecting the entrance or running an opposite-end **Dual-End Fusion** scan.

| Batch | Scan ID | Physical Object (Placement Label) | DSP Verdict | Advisory / Severity | Near-End Peak | Far-End Drop | Direct Cancel | Direct SNR | Sweeps |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| B2 | `202205Z_c4afe1` | Plastic blockage plug (`~3 cm`, dead zone) | `anomaly_suspected` | **`Near-End Blockage Suspected (95% Shadowing)`** (`CHECK NEAR END`) | `13.2 σ` | **`95.5%`** | `15.57 dB` | `47.05 dB` | `5/5` |
| B2 | `202052Z_eee10f` | Dense snack block (`~5 cm`, dead zone) | `anomaly_suspected` | **`Near-End Echo in Dead Zone (~6.1 cm)`** (`CHECK NEAR END`) | `15.5 σ` | `0.0%` | `14.04 dB` | `42.33 dB` | `5/5` |

### D. Far-End Exit-Zone Shadowing & Change Detection (3 Runs — 3 / 3 Flagged `CHECK FAR END`)

Objects sitting within the open-termination margin (`~43–50 cm`) perturb or attenuate the open-end echo rather than forming an isolated interior peak.

| Batch | Scan ID | Physical Object (Placement Label) | DSP Verdict | Advisory / Severity | Exit Peak | Far-End Drop | Direct Cancel | Direct SNR | Sweeps |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| B0 | `160432Z_ad6650` | Ballpoint pen near exit (`~40 cm`) | `anomaly_suspected` | **`Far-End Attenuation (37%)`** (`CHECK FAR END`) | — | **`36.8%`** | `21.53 dB` | `26.76 dB` | `5/5` |
| B1 | `200307Z_e9513a` | ID strap + metal hook near exit | `anomaly_suspected` | **`Far-End Attenuation (41%)`** (`CHECK FAR END`) | `54.9 σ` | **`41.0%`** | `25.94 dB` | `40.63 dB` | `5/5` |
| B2 | `202124Z_45c0e9` | Ballpoint pen at pipe exit | `anomaly_suspected` | **`Far-End Change Noted`** (`CHECK FAR END`) | `10.1 σ` | `0.0%` | `25.36 dB` | `42.37 dB` | `5/5` |

### E. Coupling, Standing-Wave & Transient Fault Rejection (3 Runs — 3 / 3 Rejected as `inconclusive`)

| Batch | Scan ID | Fault Condition | DSP Verdict | Gate Triggered | Direct Cancel | Direct SNR | Sweeps |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| B0 | `150514Z_36c035` | Intentionally shifted phone fixture | `inconclusive` (`RETRY`) | Zero sweeps passed alignment/gain/correlation gates | `0.00 dB` | `35.66 dB` | `0/5` |
| B1 | `200044Z_07de2e` | Coupling shift causing flat standing-wave ring | `inconclusive` (`RETRY`) | Direct cancellation `11.28 dB < 12.0 dB` floor & plateau guard | `11.28 dB` | `26.71 dB` | `5/5` |
| B3 | `202405Z_49ec4a` | Empty pipe with Sweep-0 finger-tap transient | `inconclusive` (`RETRY`) | Candidate agreed on only `4/5` sweeps (`< 0.85` WebAudio agreement threshold) | `37.59 dB` | `40.30 dB` | `5/5` |

---

## 4. Scientific Boundaries & Uncertainty Notes

1. **Repeatability vs. Resolution vs. Accuracy:**
   - **Sweep Spread (`0.00 – 2.17 cm`)** measures consistency across the 5 repetitions within a single capture.
   - **Nominal Spatial Resolution (`4.56 cm`)** is bounded by the `1.0–4.8 kHz` (`3.8 kHz`) mobile excitation bandwidth.
   - **Localization Accuracy (MAE):** These 18 bench runs used approximate placement descriptions (e.g., *"mid-pipe"*, *"~5 cm"*) rather than ruler-measured front-face coordinates and ran without a rigid-cap acoustic length anchor (`range_origin_mode = direct_approximate`). Formal multi-point ruler-verified MAE validation (`cap_valid: true`) is tracked as the next physical validation milestone in [STATUS.md](../STATUS.md).
2. **False-Positive Rate Scope:** Observing `0 / 5` internal false positives across five clean empty-pipe controls confirms stable baseline cancellation under matched coupling, but is not a statistical proof of a universal `0%` false-positive rate across arbitrary environments, pipe materials, or severe fixture drift.
3. **Operational Domain:** Dry, air-filled straight pipes, HVAC ducts, and electrical conduits only. Liquid-filled pipelines, pressurized leaks, and hairline wall cracks are explicitly out of scope.

---

## 5. Reproducing Verification Locally

The raw recordings and baseline snapshots are kept outside Git. To reproduce a ledger row, obtain its bundle, extract it into a clean directory, and compare the replay verdict, available location, and sweep counts against the ledger. Record the exact code revision used for the comparison. Use the following commands for synthetic coverage or locally captured scans:

```bash
# Run deterministic unit & integration tests (no audio hardware required)
python -m pytest -q

# Run a deterministic synthetic obstruction benchmark with reverberations
python probe.py synthetic-demo --length-cm 50 --diameter-mm 25 --obstruction-cm 25 --reverberations

# Replay any locally archived hardware scan using strictly its own saved calibration metadata
python probe.py replay --wav runs/scans/<SCAN_ID>/raw.wav
```
