# FlowTwin — Adaptive Manufacturing Intelligence (Round 2 · submission candidate v0.9)

FlowTwin is a prototype-safe digital twin for a mixed-model vehicle assembly line. It is designed for imperfect factories: telemetry is uneven, legacy/manual stations are common, and operational recommendations must remain explainable and human-gated.

## What the prototype demonstrates

- 42-station mixed-model line across Body Construction, Paint & Coat, and Final Assembly.
- Live WebSocket production stream with synthetic but realistic-ish station telemetry.
- Hybrid anomaly detection using Isolation Forest + SPC-style process rules.
- Queue / takt forecasting with a lightweight learned model.
- Virtual sensing for stations with incomplete instrumentation.
- Confidence-aware predictions and explicit abstention when evidence is insufficient.
- Predictive propagation chain showing likely downstream exposure.
- Ripple Forecast with uncertainty band and recommended counterfactual intervention path.
- Counterfactual simulation for do-nothing, technician, dynamic rebalance, and upstream throttle actions.
- Hidden-defect genealogy and targeted affected-unit cohort tracing.
- Twin Replay for a deterministic bottleneck incident walkthrough.
- Validation panel with precision, recall, false-alarm rate, calibration, and evaluated prediction count.
- Floor operations, plant planning, and leadership case views from the same underlying twin.
- Advisory-first safety posture: no direct PLC write in the prototype.

## Architecture

```text
Synthetic / PLC / MES-style signals
                |
                v
      Confidence + provenance layer
                |
        Virtual sensor inference
                |
       Hybrid anomaly + rules
                |
        Forecast / queue model
                |
        Propagation graph model
                |
     Counterfactual twin simulator
                |
      Human-gated recommendation
                |
      Outcome validation + audit
```

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000`.

## Recommended demo flow

1. Start in **Normal** mode to establish the healthy baseline.
2. Switch to **Emerging Bottleneck**.
3. Use the deterministic source station (ST 11) and open the Ripple Forecast.
4. Run **What-if** and compare the four interventions.
5. Approve the advisory; the prototype records a human-gated approval and does not write to a PLC.
6. Switch to **Hidden Defect** and trace the affected cohort.
7. Switch to **Sensor Outage** and show **REVIEW REQUIRED** / abstention behavior.
8. Show Plant Planning and Leadership Case views to explain recurrence, rollout readiness, and the business case.

## Important prototype assumptions

The dataset is synthetic and the economic outputs are illustrative. Production deployment would require plant-specific data mapping, calibration, validation against observed outcomes, OT integration review, cybersecurity controls, and formal operational approval.

## Dependencies

- Python 3.10+
- FastAPI
- Uvicorn
- NumPy
- scikit-learn

## Project structure

```text
flowtwin/
├── backend/
│   ├── __init__.py
│   └── main.py
├── frontend/
│   └── index.html
├── docs/
│   ├── ARCHITECTURE.md
│   └── DEMO_SCRIPT.md
├── data/
├── README.md
└── requirements.txt
```


## v0.7 flagship incident build

This iteration focuses on a single coherent incident narrative for evaluation: source station, evidence, forecast, propagation, counterfactual futures, human-gated advisory and validation all reference the same twin state. The UI also exposes data provenance and abstention behavior for low-observability conditions.

### Demo runbook
1. Start in **Normal / Monitor**.
2. Switch to **Emerging bottleneck**.
3. Select the red source station and inspect telemetry/provenance.
4. Use **Replay incident** to show the sequence.
5. Open **Run what-if** and compare the four futures.
6. Approve the advisory (prototype-safe; no direct PLC write).
7. Switch to **Hidden defect** and open **Trace affected cohort**.
8. Switch to **Sensor outage** and demonstrate abstention when evidence is insufficient.
9. Finish in Plant Planning and Leadership Case for recurrence, retrofit and ROI.


## Competition Demo Mode
Use **★ Competition Demo · 90s incident** from the scenario selector. It loads a deterministic Station 29 incident and keeps the incident source consistent across the twin, telemetry, ripple forecast, propagation chain, counterfactual simulation and decision trace.


## Competition readiness

The prototype is intentionally scoped as an illustrative proof-of-concept. The synthetic dataset is reproducible, the competition incident is deterministic, and operational actions remain advisory-only. No production PLC is written by this repository.

### Judge-facing story

**SEE** → live 42-station twin

**FORECAST** → risk trajectory + uncertainty band + propagation chain

**SIMULATE** → four counterfactual interventions

**TRACE** → targeted quality cohort

**TRUST** → confidence, provenance, abstention and validation

**SCALE** → planning, rollout readiness and editable ROI assumptions

### Reproducibility

Use **★ Competition Demo · 90s incident** for the deterministic walkthrough. Normal telemetry is still streamed through the WebSocket, but the competition scenario pins the causal story to Station 29 so the same source is referenced across the UI.
