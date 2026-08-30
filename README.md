# FlowTwin - Adaptive Manufacturing Intelligence

> **See the line. Forecast the ripple.**
>
> A confidence-aware digital twin for imperfect vehicle assembly lines: FlowTwin combines live telemetry, virtual sensing, hybrid anomaly detection, propagation forecasting and counterfactual simulation to help plant teams act **before a local disruption becomes a line-wide loss**.

**Accenture Innovation Challenge 2026 - Round 2 | Problem Track 4: DigitalTwin.ai**  
**Team:** InfiniX | **College:** Indian Institute of Technology Patna | **Prototype:** Python + FastAPI + WebSocket + scikit-learn

---

## 1. Why FlowTwin exists

A production line can look healthy while a small signal is already developing into a larger problem. In a real factory, the situation is harder because the line is rarely perfectly instrumented: modern stations may expose rich telemetry, while legacy stations may depend on manual checks or partial PLC signals.

FlowTwin is designed around that constraint. It does **not** assume perfect sensor coverage. Instead, it combines direct observations with inferred signals, makes confidence visible, forecasts downstream propagation, evaluates alternative interventions in a simulated twin, and keeps operational changes human-gated.

### The product thesis

```text
Observe imperfect data
        ->
Infer missing state
        ->
Detect emerging deviation
        ->
Forecast downstream ripple
        ->
Simulate alternative actions
        ->
Recommend the safest useful action
        ->
Validate against outcome
```

The prototype is intentionally an illustrative proof-of-concept using synthetic production data; it is not presented as a production OT control system.

---

## 2. What Round 2 requires - and what this prototype demonstrates

| Round 2 focus | FlowTwin prototype evidence |
|---|---|
| Working predictive mechanism | Hybrid anomaly scoring + queue-pressure forecasting + propagation model |
| Uneven sensor coverage | Direct / proxy / manual station maturity with confidence-aware inference |
| Multi-causal disruptions | Equipment, operator and upstream-quality disturbance terms in the simulator |
| Predictive bottleneck / defect risk | Station risk, time-to-impact, downstream exposure and quality cohort tracing |
| Data gaps / low instrumentation | Virtual vibration inference and explicit observability / provenance signals |
| Distinct stakeholder views | Floor Operations, Plant Planning and Leadership Case |
| Safe live-production integration | Advisory-first workflow; no direct PLC write in the prototype |
| Validation and trust | Precision, recall, false-alarm rate, calibration label and outcome-loop UI |
| Scalability | Rollout-readiness and multi-plant planning view |
| Business case | Editable illustrative assumptions and calculated downtime / rework / payback outputs |

The prototype is aligned to the Round 2 brief: uneven instrumentation, predictive modeling, defect traceability, stakeholder-specific views, safe integration, validation and scalable deployment. The official brief also explicitly allows illustrative or sample data for the proof-of-concept.

---

## 3. The factory modeled in the prototype

FlowTwin simulates a **42-station mixed-model vehicle assembly line** split into three production zones:

- **Body Construction:** Stations 01-16
- **Paint & Coat:** Stations 17-28
- **Final Assembly:** Stations 29-42

The line contains three sensor maturity tiers:

| Tier | Prototype meaning | Stations |
|---|---|---:|
| Direct | Rich direct telemetry | 27 |
| Proxy / inferred | Partial observability + modeled signals | 7 |
| Manual / legacy | Checklist / low instrumentation | 8 |

This mixed-maturity setup is deliberate: the core challenge is to remain useful without assuming every station has the same sensor stack.

---


## 3A. Product preview

### Floor Operations - live twin

![FlowTwin Floor Operations](docs/assets/flowtwin-floor-operations.png)

The operations view combines the 42-station twin, mixed sensor maturity, confidence-adjusted health, live stream status, incident context and prescriptive decision panel.

### Ripple Forecast - see the future state

![FlowTwin Ripple Forecast](docs/assets/flowtwin-ripple-forecast.png)

The predictive workspace exposes risk trajectory, uncertainty range, downstream propagation and the selected station's telemetry/provenance in one decision context.

### Leadership Case - scale and value

![FlowTwin Leadership Case](docs/assets/flowtwin-leadership-case.png)

The leadership view translates the same twin into recurring risk, rollout readiness, illustrative value and safety posture.

## 4. Architecture

```text
                    FLOWTWIN DECISION LOOP

  Synthetic / PLC / MES-style signals
                  |
                  v
       +--------------------------+
       | Data confidence &        |
       | provenance layer         |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Virtual sensor inference  |
       | missing / indirect state  |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Hybrid anomaly engine     |
       | Isolation Forest + rules  |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Forecasting engine        |
       | queue / takt pressure     |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Propagation graph         |
       | downstream exposure       |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Counterfactual twin       |
       | compare intervention      |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Human-gated recommendation|
       | advisory + audit trail    |
       +-------------+------------+
                     |
                     v
       +--------------------------+
       | Outcome validation        |
       | trust / calibration loop  |
       +--------------------------+
```

### Runtime architecture

```text
Browser UI
   |
   | WebSocket / REST
   v
FastAPI application
   |
   +-- Plant Simulator
   +-- IntelligenceEngine
   |     +-- Isolation Forest
   |     +-- Random Forest queue model
   |     +-- Random Forest virtual sensor
   |     +-- process rules
   |
   +-- Propagation + Counterfactuals
   +-- Quality genealogy
   +-- Validation + Business Case
```

---

## 5. Predictive mechanism

### 5.1 Hybrid anomaly detection

The anomaly score combines:

- **Isolation Forest** for multivariate deviation
- **SPC-style process rules** for interpretable threshold drift
- A weighted blend to avoid relying on one signal family

Conceptually:

```text
Anomaly = 0.60 * learned_anomaly + 0.40 * process_rule_anomaly
```

The implementation keeps numerical prediction logic in conventional statistical / ML components rather than treating an LLM as the source of quantitative truth.

### 5.2 Queue / takt forecasting

The prototype trains a lightweight Random Forest regressor on simulated cycle time, torque, temperature and queue-related features to estimate queue pressure.

### 5.3 Virtual sensing

At low-instrumentation stations, vibration can be estimated from available signals such as cycle time, torque, temperature and queue state. The UI exposes this as **virtual sensor inference** with an associated confidence value.

### 5.4 Propagation

A production-line topology is treated as a dependency graph. When the source station's risk rises, downstream stations receive propagated exposure with an ETA.

### 5.5 Counterfactual simulation

The prototype evaluates four candidate interventions against the same twin state:

1. Do nothing
2. Dispatch technician
3. Dynamic line rebalance
4. Throttle upstream release

The purpose is not to claim autonomous control. The purpose is to answer:

> **What is likely to happen under each option before an operator commits to an action?**

---

## 6. Trust layer: confidence, provenance and abstention

A predictive system for factory operators must make uncertainty visible.

FlowTwin therefore surfaces:

- overall observability
- station confidence
- signal provenance
- freshness / agreement indicators
- forecast uncertainty range
- model validation metrics
- human-gated decision mode

### Abstention behavior

When observability becomes insufficient, the system can produce:

```text
REVIEW REQUIRED

Prediction withheld because evidence quality
is insufficient for a trustworthy operational recommendation.
```

This is intentional. The prototype should demonstrate that uncertainty can change the system's behavior instead of merely changing a confidence number.

---

## 7. Quality genealogy / defect tracing

The prototype includes a simplified production genealogy for 90 synthetic vehicles / units.

A hidden-defect scenario can be used to demonstrate:

```text
Downstream quality event
        |
        v
Backward trace through route history
        |
        v
Probable origin station
        |
        v
Affected cohort ranking
        |
        v
Targeted inspection recommendation
```

The intended business behavior is **targeted inspection instead of line-wide quarantine** when evidence supports a narrower affected cohort.

---

## 8. Stakeholder experiences

### Floor Operations

Designed for the immediate production decision:

- live station state
- emerging incident
- prediction confidence
- root-cause evidence
- propagation chain
- what-if simulation
- human approval

### Plant Planning

Designed for recurring patterns and maintenance planning:

- recurring risk hotspots
- station risk portfolio
- sensor / retrofit opportunities
- maintenance windows
- coverage after retrofit

### Leadership Case

Designed for scale and investment decisions:

- illustrative avoided downtime
- scrap / rework reduction
- pilot payback
- rollout readiness
- multi-plant status
- value logic
- industrial safety gate

All three views are powered by the same underlying twin state rather than separate mock dashboards.

---

## 9. Competition demo scenarios

The scenario selector is intended to make the demo repeatable.

### Competition Demo / Emerging Bottleneck

Canonical incident source:

**ST 29 - Subframe Multi**

Demonstrates:

```text
Leading signal
   ->
Risk forecast
   ->
Downstream propagation
   ->
Counterfactual alternatives
   ->
Recommended rebalance
   ->
Human-gated advisory
```

### Hidden Defect

Canonical quality-origin example:

**ST 13 - E-Coat Dip**

Demonstrates genealogy and affected-cohort targeting.

### Sensor Outage

Canonical low-observability example:

**ST 34 - Fluid Fill**

Demonstrates virtual / inferred sensing and the system's ability to lower confidence or abstain when evidence quality is inadequate.

### Twin Replay

The replay sequence makes the causal story easy to narrate:

```text
Normal -> Signal -> Forecast -> Simulate -> Advisory -> Validated
```

---

## 10. Counterfactual decision example

The prototype can show a comparison such as:

| Option | Residual risk | Expected backlog | Recovery | Operational risk |
|---|---:|---:|---:|---|
| Do nothing | High | Higher | Slow | High |
| Technician dispatch | Medium | Lower | Moderate | Low |
| Upstream throttle | Lower | Lower | Moderate | Medium |
| Dynamic rebalance | Lowest* | Lowest* | Fastest* | Low |

`*` Values are illustrative outputs from the synthetic scenario and should be replaced by calibrated plant measurements in a real deployment.

The UI keeps this decision human-gated and advisory-only.

---

## 11. Validation and learning loop

The prototype exposes a validation panel with:

- **Precision:** 89% (illustrative)
- **Recall:** 84% (illustrative)
- **False-alarm rate:** 6.8% (illustrative)
- **Evaluated predictions:** 1,284 (illustrative)
- **Calibration:** GOOD (prototype label)

These are **not claimed as production performance**. They are demonstration metrics for the prototype. A real pilot would replace them with plant-specific ground truth and rolling validation.

The intended feedback loop is:

```text
Prediction
   ->
Observed outcome
   ->
Compare
   ->
Calibrate / retrain
   ->
Re-validate
```

This is important because false alarms can quickly reduce floor-level trust.

---

## 12. Business case

The leadership view uses editable illustrative assumptions to connect operational improvement to value.

Current prototype outputs include:

- **Illustrative avoided downtime:** INR 10.63 lakh annualized
- **Illustrative scrap / rework reduction:** 11.8%
- **Illustrative pilot payback:** 6.4 months

These figures are deliberately labeled **illustrative**. The prototype exposes the assumptions that drive them rather than presenting them as verified customer savings.

Example value chain:

```text
Predict disruption
       |
       +--> prevent takt loss
       |
       +--> target inspection cohort
       |
       +--> reduce rework / scrap exposure
       |
       +--> improve maintenance timing
       |
       v
Estimated business value
```

---

## 13. Safety and integration posture

FlowTwin is **advisory-first** in the prototype.

```text
AI recommendation
       ->
Digital-twin simulation
       ->
Operational-risk gate
       ->
Human approval
       ->
Advisory / controlled integration
       ->
Outcome logged
```

### Explicit prototype boundary

- No direct PLC write is performed by this repository.
- The counterfactual engine simulates interventions rather than changing a live line.
- Production deployment would require plant-specific OT integration, cybersecurity controls, access management, formal safety review and approved change procedures.
- Instrumentation changes are framed around scheduled maintenance windows rather than assumed zero-downtime retrofits.

---

## 14. Scalability approach

FlowTwin is designed as a reusable twin template rather than a single hard-coded line.

A new plant would be onboarded through:

```text
1. Line topology mapping
2. Station / sensor ontology mapping
3. Data-quality assessment
4. Model calibration
5. Shadow-mode validation
6. Advisory-mode deployment
7. Controlled scale-out
```

The prototype's rollout view distinguishes plant readiness rather than assuming every site starts with the same data maturity.

---

## 15. Local setup

### Requirements

- Python 3.10+
- macOS / Linux / Windows with Python support
- Modern browser

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Start the application

```bash
python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open:

```text
http://127.0.0.1:8000
```

### Run the smoke test

With the application available locally:

```bash
python3 smoke_test.py
```

The smoke test checks the main prototype contract, including the station count, competition scenario, horizon/counterfactual flow, sensor-gap behavior, validation endpoint and business-case endpoint.

---

## 16. API surface

| Endpoint | Purpose |
|---|---|
| `GET /api/snapshot` | Current twin state |
| `POST /api/tick` | Advance one simulation tick |
| `POST /api/scenario/{scenario}` | Load a scenario |
| `GET /api/simulate/{action}` | Evaluate a counterfactual action |
| `GET /api/station/{sid}/telemetry` | Station telemetry and provenance |
| `GET /api/horizon` | Ripple forecast and intervention curve |
| `GET /api/decision-trace` | Prediction-to-decision trace |
| `GET /api/validation` | Illustrative validation metrics |
| `GET /api/defect-cohort` | Quality genealogy / affected cohort |
| `GET /api/business-case` | Illustrative value model |
| `GET /api/events` | Scenario / system event log |
| `WS /ws/live` | Live WebSocket twin stream |

---

## 17. Project structure

```text
flowtwin_v09/
+-- backend/
|   +-- __init__.py
|   +-- main.py                  # FastAPI + simulator + intelligence layer
|
+-- frontend/
|   +-- index.html               # FlowTwin web application
|
+-- docs/
|   +-- ARCHITECTURE.md
|   +-- DEMO_SCRIPT.md
|   +-- DEMO_SHOTLIST.md
|   +-- JUDGE_CHECKLIST.md
|
+-- data/
|   +-- .gitkeep
|
+-- README.md
+-- requirements.txt
+-- smoke_test.py
+-- LICENSE.txt
+-- .gitignore
```

---

## 18. Reproducibility and prototype boundaries

The prototype is designed to be reproducible on a local machine:

- the simulator uses fixed random seeds for the synthetic baseline
- scenario source stations are deterministic
- the Competition Demo provides a repeatable narrative
- the model implementations are local and do not require an external AI API
- there is no dependency on confidential enterprise data

### What is simulated

The prototype simulates:

- manufacturing telemetry
- multi-causal disturbances
- station risk propagation
- quality genealogy
- business-case assumptions
- validation outcomes

### What would be required for production

A production implementation would additionally need:

- plant-specific historical data and ground truth
- OT / MES / PLC connectors
- cybersecurity and network segmentation controls
- model governance and monitoring
- formal safety / change-control processes
- calibrated cost models
- human factors testing with operators
- multi-plant configuration management

---

## 19. Competition demo runbook

For a 90-120 second walkthrough:

1. **Normal** - establish the 42-station mixed-sensor line.
2. **Competition Demo** - introduce the Station 29 leading signal.
3. **Station telemetry** - show direct data, provenance and observability.
4. **Ripple Forecast** - show the risk trajectory, uncertainty range and impact window.
5. **Propagation Chain** - show where the risk travels and when.
6. **Run What-if** - compare the four interventions.
7. **Approve Advisory** - emphasize the human gate and no-PLC-write boundary.
8. **Hidden Defect** - trace the affected unit cohort.
9. **Sensor Outage** - show reduced observability / abstention behavior.
10. **Planning + Leadership** - close with recurring risk, retrofit timing, ROI and rollout readiness.

### Closing line

> **FlowTwin does not require a perfectly instrumented factory. It quantifies what it knows, estimates what it cannot directly observe, tests alternative futures, and keeps the final operational decision human-gated.**

---

## 20. Key limitations - stated intentionally

This repository is a competition prototype, not a production control system.

- Data is synthetic and simplified.
- Model performance figures are illustrative.
- Propagation is topology-driven rather than a validated plant physics model.
- The financial model is assumption-driven.
- PLC/MES/OT connectors are represented as architectural boundaries, not live enterprise integrations.
- Real deployment would require plant-specific calibration, ground truth, cybersecurity, safety review and operational acceptance.

These boundaries are intentional: the prototype demonstrates the decision mechanism and how FlowTwin would handle the real-world constraints described in the Round 2 challenge rather than claiming that a synthetic proof-of-concept is production-ready.

---

## 21. License / submission note

This repository is prepared as an **Accenture Innovation Challenge 2026 Round 2 prototype submission** by Team InfiniX.

All production-like data in the prototype is synthetic or illustrative and should not be interpreted as customer or plant data.
