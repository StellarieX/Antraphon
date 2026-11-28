# ANTRAPHON Real-World Experiment & Live Demo Checklist

> Never claim physical hardware validation until the human team runs these checks on the actual pipe and laptop. Log every trial, including failed and inconclusive scans.

## 1. Physical Setup & Pre-Flight

- [ ] Measure actual dry PVC pipe length $L$ (cm) and inner diameter $D$ (mm) with a tape measure/caliper.
- [ ] If using a standoff coupling tube, measure its actual length $S$ (cm) and ensure a smooth joint.
- [ ] Record room temperature ($^\circ\text{C}$) if known; otherwise note the $20^\circ\text{C}$ default assumption.
- [ ] Place pipe on a stable surface away from loud ventilation or vibrating desks.
- [ ] Disable Windows microphone/speaker audio enhancements, AGC, noise suppression, and AEC if available; record any setting that cannot be disabled.
- [ ] Set laptop speaker volume to a modest, comfortable level (20–40%) with no mic monitoring feedback.
- [ ] Run `python probe.py devices` and choose non-Bluetooth input/output devices on the same Windows WASAPI host API.
- [ ] Run `python probe.py selftest --input-id <IN> --output-id <OUT>`:
  - [ ] No clipping, no silence, no PortAudio overflow/underflow flags.
  - [ ] Check recovered direct-path step vs. expected `+6.0 dB` (warning if deviation `> 1.5 dB`).

## 2. Calibration Gate

- [ ] Position speaker and microphone near the pipe entrance (or coupling chamber) without sealing the speaker diaphragm or blocking the mic. Mark exact placement with tape.
- [ ] Run `python probe.py calibrate --length-cm <L> --diameter-mm <D> --standoff-cm <S> --input-id <IN> --output-id <OUT>`.
- [ ] Confirm `valid: true`, direct cancellation depth (target ~18–20 dB; inspect actual value), and raw sweep drift (`sweep_drift_db` within $\pm 3\text{ dB}$).
- [ ] Place a rigid removable cap squarely on the far end without moving the entrance fixture, then run `python probe.py calibrate-cap`.
- [ ] Record whether the cap anchor succeeded (`cap_valid: true`) or fell back to direct-path origin.

## 3. Physical Validation Trials (Log Every Attempt)

Record every trial in a table (`trial_id`, `true_distance_cm`, `dsp_status`, `estimated_location_cm`, `error_cm`, `spread_cm`, `cancellation_db`, `notes`):

- [ ] **Empty-pipe false-positive check (5 independent scans):** target $\ge 4/5$ `no_detectable_anomaly`; report any invalid/inconclusive scans separately.
- [ ] **Known rigid stopper at 2–3 well-separated resolvable positions (3 scans each):** verify estimated location tracks stopper movement consistently (aspirational target: median absolute error $\le 10\text{ cm}$, adapted to measured bandwidth and pipe length).
- [ ] **Blind test:** remove and reinsert stopper at a hidden position; run scan before revealing true distance; compute error.
- [ ] **Coupling disturbance test:** intentionally shift fixture or cup mic; confirm system reports `inconclusive` or warns rather than fabricating a clean location.
- [ ] **Ambient speech test:** speak moderately near setup and report honestly whether averaging preserves detection.
- [ ] Save at least 2–3 successful real scan folders under `runs/scans/` as legitimate **Replay Mode** backup recordings.

## 4. Fallback Plan if Physical Acoustics Fail

1. Inspect `runs/smoke.wav` and raw correlation peak; adjust coupling geometry, volume (never painful/clipping), or try narrower band (`--f-start 800 --f-end 3000`).
2. If state changes are repeatably visible in differential energy but delay estimation is unreliable, report comparative anomaly detection only and disable distance claims.
3. If live laptop coupling fails completely, demonstrate the archived/synthetic pipeline explicitly labeled as `REPLAY` or `SYNTHETIC` and report the hardware blocker honestly.

## 5. Live Demo Sequence

1. Explain the problem: inspecting dry air-filled pipes without specialized ultrasonic/NDT hardware.
2. Show the physical pipe, fixture, and laptop speaker/mic placement.
3. Show empty-pipe calibration and baseline reflectogram.
4. Invite a judge to place the rigid stopper at an undisclosed resolvable distance.
5. Run `Run Live Scan`; show authoritative DSP status, estimated location, pipe schematic, and 3-panel acoustic plots; reveal and measure the true distance and report exact error.
6. With opt-in enabled (or offline fallback if internet is down), show the structured diagnostic interpretation, limitations, and recommended next test.
7. Export the complete scan ZIP bundle.
