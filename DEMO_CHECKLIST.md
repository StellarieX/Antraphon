# ANTRAPHON Physical Validation & Live Demonstration Checklist

> Log every physical trial—including inconclusive scans—in the Blind Verification Scorecard so reported MAE and false-positive rates reflect real measured hardware performance.

## 1. Physical Setup & Pre-Flight

- [ ] Measure actual dry PVC pipe length $L$ (cm) and inner diameter $D$ (mm) with a ruler/caliper (default bench setup: `50 cm × 25 mm ID`, `25 °C`).
- [ ] Stabilize both the smartphone/laptop and the pipe on a flat desk using a cardboard cradle, guide books, or tape marks so the `~5 mm` mouth gap does not shift between calibration and scan.
- [ ] **Smartphone Full-Duplex Mode (Recommended):**
  - [ ] Start `python -m streamlit run app.py --server.port 8501` and `python phone_bridge.py --host YOUR_LAPTOP_IP --port 8502`. Use the laptop's IPv4 address on the shared network and open the current desktop pairing QR code.
  - [ ] Open `http://localhost:8501` on the laptop and scan the QR code in Safari (`https://<LAN_IP>:8502`, same Wi-Fi or Personal Hotspot).
  - [ ] Set phone media volume to `50–70%` and tap **Check Coupling Quality (1s)** → confirm `GOOD`, SNR `>= 25 dB`, and `0%` clipping.
- [ ] **Native Laptop Mode (Windows WASAPI / macOS Core Audio):**
  - [ ] Disable OS Audio Enhancements, AGC, Noise Suppression, and AEC where available; avoid Bluetooth headsets.
  - [ ] Run `python probe.py devices` and `python probe.py selftest --input-id <IN> --output-id <OUT>` (verify `+6.0 dB` linearity step within `± 1.5 dB` and zero clipping).

## 2. Empty-Pipe Calibration & Rigid-Cap Anchor

- [ ] Keep both pipe ends open, confirm `50 cm` / `25 mm` / `1000–4800 Hz` (mobile) or `1000–6400 Hz` (desktop), and tap **1. Calibrate Empty Pipe**.
- [ ] Confirm `valid: true`, `5/5` sweeps kept, and strong direct-window cancellation (`>= 18 dB`; `30–40 dB` achievable with stabilized desk fixture).
- [ ] *(Recommended)* Hold a flat rigid book or stiff card firmly over the far end without touching the entrance end, and tap **Attach Far-End Rigid Cap Anchor** (`cap_valid: true` switches range mode from `direct_approximate` to `cap_anchored`).

## 3. Systematic Validation Trials (Blind Verification Scorecard)

Insert obstructions from the **far end** using a ruler/rod so the phone-to-pipe coupling gap stays undisturbed:

- [ ] **Empty-pipe specificity (3–5 scans):** confirm `CLEAR` (`0%` false-positive rate).
- [ ] **Severity ladder inside resolvable window (`12–38 cm` on a `50 cm` pipe):**
  - [ ] **Low:** thin cloth strap / narrow insert at `~25–30 cm` → verify `Low (Minor Discontinuity)`.
  - [ ] **Moderate:** rigid ballpoint pen at `~20 cm` and `~35 cm` → verify `Moderate (Partial)` and overlay both in **Multi-Scan Comparison**.
  - [ ] **High:** crumpled tissue/paper plug filling `~70%` of bore at `~25 cm` → verify `High (Substantial Blockage)` and strong far-end shadowing.
- [ ] **Near-exit & Dual-End Acoustic Fusion test:**
  - [ ] Place pen near `~40 cm` from End A and scan → verify **`CHECK FAR END`** (`Far-End Attenuation`).
  - [ ] Scan from the opposite open end (**End B**) and open the **Dual-End Fusion** tab → verify End B directly pinpoints the obstruction and fuses both profiles in End-A coordinates.
- [ ] **Safety-gate verification:** shift the phone/pipe slightly off-axis and scan → verify ANTRAPHON reports **`RETRY` (`inconclusive`)** rather than fabricating a distance.

## 4. Live Inspection Demonstration Flow (2 Minutes)

1. **Context:** Contrast invasive `$5k–$50k` CCTV crawlers / borescopes with ANTRAPHON’s non-invasive, 2-second commodity-audio reflectometry.
2. **Calibration:** Show the empty-pipe baseline (`40+ dB` direct cancellation capability) and masked near-end/far-end margins on the **Acoustic X-Ray**.
3. **Blind Localization:** Have an observer place an obstruction at an undisclosed position (`15–35 cm`), tap **2. Scan Pipe** on the iPhone, and watch the live distance, spread, and severity appear on the laptop console.
4. **Dual-End Fusion & Tracking:** Show **Multi-Scan Comparison** (obstruction moved between positions) or **Dual-End Fusion** (cross-verified from opposite ends).
5. **Auditability & Out-of-Pipeline AI:** Export the printable **HTML Field Inspection Report** and **AI-Ready ZIP Bundle** (`ai_packet.json`, `diagnostic_sheet.png`, `FRONTIER_AI_PROMPT.txt`).
- **Blind validation across sessions.** Assign one person to place the stopper or leave the pipe empty. Save the scan before they reveal the condition and ruler measurement. Record a session label and retain suspected and inconclusive outcomes. Repeat with the fixture removed and refitted, including a next-day session and fresh calibration. Use the scorecard's remounted filter and report the number of localized scans alongside mean absolute error.
- **Windows hardware check.** Run `python probe.py selftest` with the target WASAPI devices. Verify that capture completes, the UI shows a useful error when a capture fails, and a subsequent valid capture can start. Record the device and driver version in the test notes.
