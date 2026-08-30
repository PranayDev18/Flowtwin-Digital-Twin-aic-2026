# FlowTwin v0.6 Architecture

## Runtime flow

Browser -> FastAPI -> Plant Simulator -> Hybrid Intelligence -> WebSocket / REST -> UI

## Intelligence layers

- Process simulation: mixed-model 42-station line across body construction, paint & coat, and final assembly.
- Anomaly detection: Isolation Forest + process rules.
- Forecasting: Random Forest queue-pressure model.
- Virtual sensing: Random Forest inference for vibration at low-instrumentation stations.
- Propagation: topology-based downstream risk model.
- Counterfactuals: deterministic intervention profiles evaluated against the current twin state.
- Quality genealogy: unit route history and affected-cohort ranking.
- Trust layer: confidence, uncertainty band, data provenance, validation metrics and explicit abstention under low observability.

## Safety posture

The prototype is advisory-first. It simulates interventions, requires human approval, and does not perform direct PLC writes.

## API

- GET /api/snapshot
- POST /api/scenario/{scenario}
- GET /api/simulate/{action}
- GET /api/station/{sid}/telemetry
- GET /api/horizon
- GET /api/decision-trace
- GET /api/validation
- GET /api/defect-cohort
- GET /api/business-case
- GET /api/events
- WS /ws/live
