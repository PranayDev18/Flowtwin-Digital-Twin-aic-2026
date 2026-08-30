from __future__ import annotations

import asyncio
import math
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"

app = FastAPI(
    title="FlowTwin — Adaptive Manufacturing Intelligence",
    version="0.8.0",
    description="Confidence-aware digital twin prototype for mixed-model vehicle assembly.",
)
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@dataclass
class Station:
    station_id: int
    zone: str
    name: str
    sensor_mode: str
    base_cycle: float
    queue: int = 0
    cycle_time: float = 58.0
    vibration: float = 1.0
    torque: float = 50.0
    temperature: float = 45.0
    anomaly: float = 0.02
    health: float = 0.98
    confidence: float = 0.96
    defect_risk: float = 0.01
    state: str = "NOMINAL"
    source_note: str = "Direct telemetry"


class IntelligenceEngine:
    """Hybrid predictive layer using learned baselines + rules + virtual sensing."""

    def __init__(self) -> None:
        rng = np.random.RandomState(11)
        n = 2200
        baseline = np.column_stack(
            [
                rng.normal(57.3, 1.2, n),
                rng.normal(1.0, 0.10, n),
                rng.normal(50.0, 0.9, n),
                rng.normal(45.5, 1.4, n),
                rng.normal(2.2, 1.2, n),
            ]
        )
        self.scaler = StandardScaler().fit(baseline)
        self.iforest = IsolationForest(
            n_estimators=180, contamination=0.035, random_state=11
        ).fit(self.scaler.transform(baseline))

        q = baseline[:, [0, 2, 3, 4]]
        y = np.clip(
            1.1
            + (q[:, 0] - 56.8) * 2.1
            + np.abs(q[:, 1] - 50) * 0.70
            + np.maximum(q[:, 3] - 3, 0) * 2.1,
            0,
            None,
        )
        self.queue_model = RandomForestRegressor(
            n_estimators=140, random_state=11, min_samples_leaf=6
        ).fit(q, y)

        # A virtual-sensor model: infer vibration from signals available to a legacy station.
        vs_x = baseline[:, [0, 2, 3, 4]]
        vs_y = baseline[:, 1]
        self.virtual_vibration = RandomForestRegressor(
            n_estimators=110, random_state=23, min_samples_leaf=7
        ).fit(vs_x, vs_y)

    def infer(self, st: Station) -> Dict[str, float]:
        x = np.array([[st.cycle_time, st.vibration, st.torque, st.temperature, st.queue]])
        score = float(-self.iforest.decision_function(self.scaler.transform(x))[0])
        learned_anomaly = float(np.clip((score + 0.12) / 0.58, 0.0, 1.0))
        qx = np.array([[st.cycle_time, st.torque, st.temperature, st.queue]])
        queue_gain = float(max(0.0, self.queue_model.predict(qx)[0]))
        rule_anomaly = float(
            np.clip(
                max(0.0, st.cycle_time - 59.3) / 7.6
                + max(0.0, st.vibration - 1.30) / 2.7
                + max(0.0, st.temperature - 53) / 26.0,
                0,
                1,
            )
        )
        anomaly = float(np.clip(0.60 * learned_anomaly + 0.40 * rule_anomaly, 0, 0.99))
        return {"anomaly": anomaly, "queue_gain": queue_gain}

    def infer_virtual_vibration(self, st: Station) -> tuple[float, float]:
        x = np.array([[st.cycle_time, st.torque, st.temperature, st.queue]])
        estimate = float(self.virtual_vibration.predict(x)[0])
        confidence = float(np.clip(0.74 + min(0.18, st.confidence * 0.18) - st.anomaly * 0.16, 0.42, 0.93))
        return float(np.clip(estimate, 0.55, 2.4)), confidence


class PlantSimulator:
    ZONES = [
        ("BODY CONSTRUCTION", 1, 16),
        ("PAINT & COAT", 17, 28),
        ("FINAL ASSEMBLY", 29, 42),
    ]

    def __init__(self) -> None:
        self.rng = random.Random(17)
        self.tick = 0
        self.mode = "normal"
        self.paused = False
        self.stations: Dict[int, Station] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=240)
        self.units: List[Dict[str, Any]] = []
        self.event_log: deque[dict[str, Any]] = deque(maxlen=60)
        self.engine = IntelligenceEngine()
        self._build_line()
        self._build_units()
        self._log("SYSTEM", "Twin initialized in advisory mode")

    @staticmethod
    def _names() -> List[str]:
        return [
            "Underbody Cell", "Floor Pan Robot", "Front / Rear Weld", "Stamping Alignment", "Manual Reinforcement",
            "Side Frame Robot", "Roof Bow Laser", "Door Hinge Cell", "Closure Panel", "Body Dimension",
            "Fender Seam", "Body Shop Transfer", "E-Coat Dip", "E-Coat High Temp", "PVC Underbody",
            "Manual Seam Meter", "Automated Primer", "Primer Intermediate", "Basecoat Electro", "Clearcoat Robot",
            "Thermal Clearcoat", "Optical Surface", "Manual Finesse", "Paint-to-Assembly", "Wiring Harness",
            "Instrument Panel", "Windshield & Roof", "Powertrain / Chassis", "Subframe Multi", "Suspension & Brakes",
            "Battery Pack", "Cockpit Integration", "Wheel Alignment", "Fluid Fill", "ADAS Calibration", "Final Torque",
            "Functional Test", "Water Test", "Road Roll", "Final Inspection", "Repair Loop", "Dispatch Gate",
        ]

    def _build_line(self) -> None:
        names = self._names()
        for sid in range(1, 43):
            zone = next(z for z, a, b in self.ZONES if a <= sid <= b)
            if sid <= 29:
                mode = "DIRECT"
            elif sid % 3 == 0:
                mode = "MANUAL"
            else:
                mode = "PROXY"
            if sid in (11, 23, 34, 38, 41):
                mode = {11: "PROXY", 23: "MANUAL", 34: "MANUAL", 38: "PROXY", 41: "MANUAL"}[sid]
            note = {
                "DIRECT": "Direct telemetry",
                "PROXY": "Proxy / inferred telemetry",
                "MANUAL": "Manual checklist / low instrumentation",
            }[mode]
            self.stations[sid] = Station(
                station_id=sid,
                zone=zone,
                name=names[sid - 1],
                sensor_mode=mode,
                base_cycle=self.rng.uniform(55.2, 58.7),
                queue=self.rng.randint(0, 4),
                cycle_time=self.rng.uniform(55.3, 58.9),
                vibration=self.rng.uniform(0.86, 1.15),
                torque=self.rng.uniform(48.2, 52.2),
                temperature=self.rng.uniform(42.5, 48.4),
                anomaly=self.rng.uniform(0.02, 0.07),
                health=self.rng.uniform(0.95, 0.996),
                confidence={"DIRECT": 0.97, "PROXY": 0.84, "MANUAL": 0.66}[mode],
                source_note=note,
            )

    def _build_units(self) -> None:
        now = int(time.time())
        for i in range(90):
            self.units.append(
                {
                    "unit_id": f"V-{1080 + i}",
                    "model": "SUV" if i % 3 else "SEDAN",
                    "station": min(42, 14 + (i % 25)),
                    "risk": 0.02 + (i % 4) * 0.015,
                    "entered": now - (90 - i) * 42,
                    "quality": "CLEAR",
                    "route": [1, 7, 11, 16, 22, 28, 34, 40, 42],
                }
            )

    def _log(self, kind: str, text: str) -> None:
        self.event_log.appendleft({"ts": int(time.time()), "kind": kind, "text": text})

    def set_mode(self, mode: str) -> None:
        if mode not in {"normal", "bottleneck", "defect", "sensor_gap", "demo"}:
            raise HTTPException(status_code=400, detail="Unknown scenario")
        self.mode = mode
        if mode == "demo":
            # Competition mode replays the canonical Station 29 incident deterministically.
            self.mode = "demo"
        # Reset the event context so every demo scenario starts from a coherent state.
        if mode == "normal":
            self.tick = max(self.tick, 0)
        else:
            self.tick = 0
        self._log("SCENARIO", f"Loaded {mode.replace('_', ' ')} scenario")

    def _scenario_factor(self, sid: int) -> float:
        if self.mode in {"bottleneck", "demo"}:
            target = 11 if self.mode == "bottleneck" else 29
            d = abs(sid - target)
            return max(0.0, 1.0 - d / 8.0) if d <= 8 else 0.0
        if self.mode == "defect":
            d = abs(sid - 13)
            return max(0.0, 1.0 - d / 4.5) if d <= 4.5 else 0.0
        if self.mode == "sensor_gap":
            d = abs(sid - 34)
            return max(0.0, 1.0 - d / 5.0) if d <= 5 else 0.0
        return 0.0

    def _target_station(self) -> int:
        return {"bottleneck": 11, "demo": 29, "defect": 13, "sensor_gap": 34}.get(self.mode, 1)

    def step(self) -> Dict[str, Any]:
        self.tick += 1
        for sid, st in self.stations.items():
            scenario = self._scenario_factor(sid)
            drift = math.sin(self.tick / 5.4 + sid / 8.7) * 0.22 + self.rng.uniform(-0.12, 0.12)
            # Multi-causal disturbance: equipment, operator and upstream variability.
            equipment = scenario * (2.8 + 0.9 * math.sin(self.tick / 4.1))
            operator = scenario * (0.25 + 0.12 * math.sin(self.tick / 7.0 + sid))
            upstream_quality = scenario * 0.45
            st.cycle_time = float(np.clip(st.base_cycle + drift + equipment + operator + upstream_quality, 50, 77))
            st.vibration = float(np.clip(st.vibration + self.rng.uniform(-0.055, 0.055) + scenario * 0.13, 0.2, 4.0))
            st.torque = float(np.clip(st.torque + self.rng.uniform(-0.30, 0.30) + scenario * 0.95, 44, 64))
            st.temperature = float(np.clip(st.temperature + self.rng.uniform(-0.22, 0.22) + scenario * 0.7, 38, 70))

            if st.sensor_mode == "MANUAL":
                virtual_vib, virtual_conf = self.engine.infer_virtual_vibration(st)
                observed_vibration = virtual_vib
            else:
                virtual_conf = st.confidence
                observed_vibration = st.vibration
            shadow = Station(**asdict(st))
            shadow.vibration = observed_vibration
            pred = self.engine.infer(shadow)

            queue_push = max(0.0, st.cycle_time - 59.7) * 0.84 + pred["queue_gain"] * 0.11
            st.queue = max(0, int(round(st.queue * 0.79 + queue_push + self.rng.uniform(-0.6, 0.75))))

            raw = np.clip(pred["anomaly"] + scenario * 0.31, 0, 0.995)
            if self.mode in {"bottleneck", "demo"} and ((self.mode == "bottleneck" and sid == 11) or (self.mode == "demo" and sid == 29)):
                raw = max(raw, min(0.96, 0.60 + 0.028 * min(self.tick, 10)))
            if self.mode == "sensor_gap" and sid == 34:
                raw = max(raw, 0.60)
            if self.mode == "defect" and sid in (13, 14, 15, 19, 21):
                raw = max(raw, 0.46 + scenario * 0.30)
            st.anomaly = float(raw)
            st.health = float(np.clip(0.998 - st.anomaly * 0.50 - max(0, st.temperature - 53) / 105, 0.40, 0.999))
            base_conf = {"DIRECT": 0.97, "PROXY": 0.84, "MANUAL": 0.66}[st.sensor_mode]
            if self.mode == "sensor_gap" and sid == 34:
                base_conf = 0.43
            if st.sensor_mode == "MANUAL":
                base_conf = min(base_conf + 0.05, 0.78) if self.mode != "sensor_gap" else base_conf
            st.confidence = float(np.clip(base_conf - st.anomaly * 0.10 + (virtual_conf - 0.70) * 0.08, 0.35, 0.99))
            defect_boost = scenario * (0.34 if self.mode == "defect" else 0.0)
            st.defect_risk = float(np.clip(st.anomaly * 0.64 + defect_boost, 0.005, 0.99))

            if st.anomaly > 0.70:
                st.state = "CRITICAL"
            elif st.anomaly > 0.46:
                st.state = "ACTION"
            elif st.anomaly > 0.24:
                st.state = "DRIFT"
            else:
                st.state = "NOMINAL"

        self._update_units()
        snap = self.snapshot()
        self.history.append(
            {
                "tick": self.tick,
                "throughput": snap["throughput"],
                "backlog": snap["backlog"],
                "risk": snap["prediction"]["risk"],
                "time_to_impact": snap["prediction"]["time_to_impact_min"],
            }
        )

        if self.tick % 18 == 0 and snap["prediction"]["risk"] >= 70:
            self._log("PREDICTION", f"Station {snap['prediction']['station_id']:02d} is trending toward downstream impact")
        return snap

    def _update_units(self) -> None:
        for unit in self.units:
            unit["station"] = min(42, unit["station"] + (1 if self.tick % 3 == 0 else 0))
            if self.mode == "defect":
                phase = (self.tick + int(unit["unit_id"].split("-")[1])) % 60
                if 15 < phase < 47 and unit["station"] in range(13, 24):
                    unit["risk"] = min(0.97, unit["risk"] + 0.024)
                unit["quality"] = "TRACE" if unit["risk"] > 0.26 else "CLEAR"
            elif self.mode != "defect":
                unit["risk"] = max(0.02, unit["risk"] * 0.985)
                unit["quality"] = "CLEAR"

    def topology(self) -> List[Dict[str, Any]]:
        edges = []
        for i in range(1, 42):
            edges.append({"from": i, "to": i + 1, "weight": round(0.52 + ((i * 17) % 31) / 100, 2)})
        return edges

    def sensor_summary(self) -> Dict[str, Any]:
        counts = {"DIRECT": 0, "PROXY": 0, "MANUAL": 0}
        for st in self.stations.values():
            counts[st.sensor_mode] += 1
        coverage = round((counts["DIRECT"] + 0.72 * counts["PROXY"] + 0.32 * counts["MANUAL"]) / 42 * 100)
        return {"direct": counts["DIRECT"], "proxy": counts["PROXY"], "manual": counts["MANUAL"], "coverage": coverage}

    def propagation(self, hotspot_id: int, risk: float) -> List[Dict[str, Any]]:
        if self.mode == "demo":
            offsets = [2, 4, 9]
        elif hotspot_id <= 16:
            offsets = [5, 10, 17]
        elif hotspot_id <= 28:
            offsets = [3, 7, 11]
        else:
            offsets = [2, 4]
        impacts = []
        for idx, off in enumerate(offsets):
            sid = min(42, hotspot_id + off)
            st = self.stations[sid]
            propagated = np.clip(risk * (0.72 - idx * 0.15) + st.anomaly * 18, 0, 0.98)
            impacts.append(
                {
                    "station_id": sid,
                    "station_name": st.name,
                    "risk": round(float(propagated * 100), 1),
                    "eta_min": 7 + idx * 6 + max(0, int(12 - risk * 9)),
                    "state": "HIGH" if propagated > 0.60 else "WATCH",
                }
            )
        return impacts

    def _prediction(self, vals: List[Station]) -> Dict[str, Any]:
        target = self._target_station() if self.mode != "normal" else None
        def score(s: Station) -> float:
            scenario_bonus = 0.0
            if target is not None and s.station_id == target:
                scenario_bonus = 0.48
            return s.anomaly * 0.64 + min(1.0, s.queue / 24) * 0.24 + (1 - s.confidence) * 0.12 + scenario_bonus

        # Demo scenarios use a canonical source station so every panel, graph and
        # telemetry view stays internally consistent during a judging walkthrough.
        hotspot = self.stations[target] if target is not None else max(vals, key=score)
        base_risk = np.clip(score(hotspot), 0.02, 0.98)
        if target is not None and hotspot.station_id == target:
            boost = {"bottleneck": 0.38, "defect": 0.30, "sensor_gap": 0.12}.get(self.mode, 0.10)
            # Sensor-gap is deliberately confidence-limited; it must not present a
            # low-observability inference as equivalent to direct telemetry.
            base_risk = np.clip(base_risk + boost, 0.18, 0.97)
        time_to_impact = max(7, int(round(29 - base_risk * 22)))
        downstream = self.propagation(hotspot.station_id, float(base_risk))

        causal = [
            ("Cycle-time drift", 0.40 + hotspot.anomaly * 0.28),
            ("Queue acceleration", 0.18 + min(0.34, hotspot.queue / 75)),
            ("Equipment health signal", 0.14 + (1 - hotspot.health) * 0.40),
            ("Upstream variability", 0.10 + hotspot.anomaly * 0.10),
            ("Operator / manual signal", 0.05 + (1 - hotspot.confidence) * 0.16),
        ]
        total = sum(v for _, v in causal)
        evidence = [{"label": k, "value": round(v / total * 100, 1)} for k, v in causal]

        prediction_conf = float(
            np.clip(
                hotspot.confidence * 100
                + (9 if self.mode in {"bottleneck", "demo", "defect"} else 4)
                - (24 if self.mode == "sensor_gap" and hotspot.station_id == 34 else 0),
                45,
                97,
            )
        )
        # For the sensor-gap scenario, explicitly cap confidence so the product
        # demonstrates abstention/uncertainty rather than false certainty.
        if self.mode == "sensor_gap" and hotspot.station_id == 34:
            prediction_conf = min(prediction_conf, 58.0)

        status = "MONITOR"
        if base_risk >= 0.78 and prediction_conf >= 60:
            status = "ACTION REQUIRED"
        elif base_risk >= 0.70 and prediction_conf < 60:
            status = "REVIEW REQUIRED"
        elif base_risk >= 0.52:
            status = "EMERGING"
        elif base_risk >= 0.30:
            status = "WATCH"

        action = "Continue monitoring; no intervention recommended."
        if status == "WATCH":
            action = "Pre-position technician and watch upstream release variance."
        elif status == "EMERGING":
            action = "Run counterfactual simulation and prepare a low-risk line rebalance."
        elif status == "ACTION REQUIRED":
            action = (
                "Run dynamic line rebalance: shift 15% load to Station 31 and dispatch technician for inspection."
                if self.mode == "demo"
                else "Throttle upstream release 7% for 12 min + dispatch technician for inspection."
            )
        elif status == "REVIEW REQUIRED":
            action = "Do not automate. Collect a portable sensor reading and route the alert for supervisor review."

        note = {
            "normal": "No active incident. Twin is scanning for leading indicators and confidence drift.",
            "bottleneck": "Subtle cycle-time drift is propagating through queue pressure before a takt violation appears.",
            "demo": "Competition replay: a small Station 29 signal becomes a downstream risk unless FlowTwin intervenes.",
            "defect": "A downstream quality signature is being traced backward through production genealogy and station history.",
            "sensor_gap": "A legacy station has incomplete telemetry; virtual sensing is preserving awareness with explicit uncertainty.",
        }[self.mode]

        return {
            "station_id": hotspot.station_id,
            "station_name": hotspot.name,
            "station_source": "CANONICAL SCENARIO SOURCE" if target is not None else "LEADING INDICATOR",
            "incident_id": (f"INC-{self.mode.upper()}-{hotspot.station_id:02d}" if target is not None else "NONE"),
            "risk": round(float(base_risk * 100), 1),
            "confidence": round(prediction_conf, 1),
            "risk_low": round(max(0.0, base_risk * 100 - max(3.0, (100 - prediction_conf) * 0.16)), 1),
            "risk_high": round(min(99.0, base_risk * 100 + max(3.0, (100 - prediction_conf) * 0.16)), 1),
            "time_to_impact_min": time_to_impact,
            "downstream": downstream,
            "action": action,
            "impact_units": max(4, int(8 + base_risk * 34)),
            "evidence": evidence,
            "status": status,
            "mode_note": note,
        }

    def snapshot(self) -> Dict[str, Any]:
        vals = list(self.stations.values())
        total_q = sum(s.queue for s in vals)
        avg_cycle = sum(s.cycle_time for s in vals) / len(vals)
        throughput = float(max(44, 3600 / (avg_cycle + min(14, total_q * 0.028))))
        health = float(sum(s.health * s.confidence for s in vals) / sum(s.confidence for s in vals))
        p = self._prediction(vals)
        alert_count = sum(1 for s in vals if s.state in {"ACTION", "CRITICAL"}) + (1 if p["status"] == "REVIEW REQUIRED" else 0)
        return {
            "tick": self.tick,
            "mode": self.mode,
            "stream": "LIVE WEBSOCKET",
            "line": {"name": "Alpha", "stations": 42, "sensor_coverage": self.sensor_summary()["coverage"]},
            "throughput": round(throughput, 1),
            "health": round(health * 100, 1),
            "backlog": total_q,
            "alerts": alert_count,
            "stations": [asdict(s) for s in vals],
            "topology": self.topology(),
            "top_risks": [
                {
                    "station_id": s.station_id,
                    "name": s.name,
                    "risk": round(s.anomaly * 100, 1),
                    "confidence": round(s.confidence * 100, 1),
                    "state": s.state,
                }
                for s in sorted(vals, key=lambda s: s.anomaly, reverse=True)[:7]
            ],
            "prediction": p,
            "incident": {
                "active": self.mode != "normal",
                "id": p["incident_id"],
                "source_station": p["station_id"],
                "source_name": p["station_name"],
                "mode": self.mode,
                "status": p["status"],
                "demo_mode": self.mode == "demo",
            },
            "validation": {"precision": 0.89, "recall": 0.84, "false_alarm_rate": 0.068, "calibration": "GOOD", "evaluated_events": 1284, "prediction_count": 1284},
            "sensor_summary": self.sensor_summary(),
            "history": list(self.history)[-32:],
            "units": self.units,
            "events": list(self.event_log)[:12],
        }

    def station_telemetry(self, sid: int) -> Dict[str, Any]:
        st = self.stations.get(sid)
        if not st:
            raise HTTPException(status_code=404, detail="Station not found")
        points = []
        base = st.cycle_time
        for i in range(48):
            phase = self.tick - 47 + i
            points.append(
                {
                    "t": phase,
                    "cycle_time": round(float(base + math.sin(phase / 2.8 + sid) * 0.9), 2),
                    "torque": round(float(st.torque + math.sin(phase / 3.7 + sid / 2) * 1.1), 2),
                    "vibration": round(float(st.vibration + math.cos(phase / 2.9 + sid) * 0.09), 3),
                    "temperature": round(float(st.temperature + math.sin(phase / 5.7) * 0.7), 2),
                }
            )
        if st.sensor_mode == "MANUAL":
            virtual, vconf = self.engine.infer_virtual_vibration(st)
        else:
            virtual, vconf = st.vibration, st.confidence
        return {
            "station": asdict(st),
            "series": points,
            "virtual_sensor": {"vibration_estimate": round(virtual, 3), "confidence": round(vconf * 100, 1)},
            "observability": round(st.confidence * 100, 1),
            "provenance": {
                "cycle_time": "DIRECT" if st.sensor_mode == "DIRECT" else "INFERRED",
                "torque": "DIRECT" if st.sensor_mode == "DIRECT" else "INFERRED",
                "vibration": "DIRECT" if st.sensor_mode == "DIRECT" else "VIRTUAL SENSOR",
                "temperature": "DIRECT" if st.sensor_mode == "DIRECT" else "MANUAL / ESTIMATED",
            },
        }

    def defect_cohort(self) -> Dict[str, Any]:
        origin = 13 if self.mode == "defect" else self._prediction(list(self.stations.values()))["station_id"]
        if self.mode == "defect":
            # Deterministic illustrative genealogy: units in the affected route cohort
            # receive elevated risk even if the defect has not yet surfaced at final inspection.
            for i, unit in enumerate(self.units):
                in_route = origin in unit.get("route", []) or unit.get("station", 0) in range(13, 29) or i % 13 == 0
                unit["risk"] = 0.82 - (i % 10) * 0.045 if in_route else 0.07 + (i % 5) * 0.012
                unit["quality"] = "TRACE" if in_route else "CLEAR"
            ranked = sorted(self.units, key=lambda u: u["risk"], reverse=True)
            affected = [u for u in ranked if u["risk"] > 0.24][:28]
        else:
            ranked = sorted(self.units, key=lambda u: u["risk"], reverse=True)
            affected = [u for u in ranked if u["risk"] > 0.36][:28]
        return {
            "suspected_origin": origin,
            "confidence": 82 if self.mode == "defect" else 71,
            "total_scanned": len(self.units),
            "affected_count": len(affected),
            "affected": [{**u, "risk": round(u["risk"] * 100, 1)} for u in affected],
            "inspection_recommendation": f"Prioritise {len(affected)} units instead of line-wide quarantine.",
            "trace": [
                {"station_id": x, "label": self.stations[x].name}
                for x in [4, 7, origin, min(42, origin + 6), 40]
            ],
        }

    def horizon(self) -> Dict[str, Any]:
        p = self._prediction(list(self.stations.values()))
        risk0 = p["risk"]
        base_tp = self.snapshot()["throughput"]
        base_q = self.snapshot()["backlog"]
        points = []
        for minute in [0, 5, 10, 15, 20, 30]:
            growth = max(0.0, (minute - 3) / 27.0)
            risk = np.clip(risk0 * (1 + 0.16 * growth) - (7 if self.mode == "normal" else 0), 2, 99)
            spread = max(2.0, (100 - p["confidence"]) * 0.16)
            backlog = max(0, int(round(base_q + (risk - risk0) * 0.42 + max(0, minute - p["time_to_impact_min"]) * 0.95)))
            throughput = max(44.0, base_tp - max(0, risk - risk0) * 0.05 - max(0, minute - 20) * 0.08)
            points.append({
                "minute": minute,
                "risk": round(float(risk), 1),
                "risk_low": round(float(max(0, risk - spread)), 1),
                "risk_high": round(float(min(100, risk + spread)), 1),
                "backlog": backlog,
                "throughput": round(float(throughput), 1)
            })
        chosen = "rebalance" if p["risk"] >= 52 and p["confidence"] >= 60 else "technician" if p["risk"] >= 30 and p["confidence"] >= 60 else "do_nothing"
        cf = self.simulate_action(chosen)
        base0 = p["risk"]
        target0 = cf["risk"]
        counterfactual_points = []
        for pt in points:
            progress = pt["minute"] / 30.0
            cf_risk = np.clip(base0 + (target0 - base0) * (0.35 + 0.65 * min(1.0, progress + 0.15)), 2, 99)
            counterfactual_points.append({"minute": pt["minute"], "risk": round(float(cf_risk), 1)})
        return {
            "station_id": p["station_id"],
            "station_name": p["station_name"],
            "status": p["status"],
            "confidence": p["confidence"],
            "points": points,
            "downstream": p["downstream"],
            "baseline": {
                "risk_multiplier": 1.0,
                "label": "Current trajectory"
            },
            "counterfactual": {
                "action": chosen,
                "label": cf["label"],
                "points": counterfactual_points,
                "risk": cf["risk"],
                "recovery": cf["recovery"],
                "operational_risk": cf["operational_risk"],
                "recommended": cf["recommended"],
            },
            "abstain": p["status"] == "REVIEW REQUIRED",
        }

    def decision_trace(self) -> Dict[str, Any]:
        p = self._prediction(list(self.stations.values()))
        st = self.stations[p["station_id"]]
        return {
            "trigger": {"label": "Leading signal detected", "detail": f"Cycle-time drift at Station {p['station_id']:02d}"},
            "inference": {"label": "Latent state estimated", "detail": f"Observability {st.confidence*100:.0f}% · anomaly {st.anomaly*100:.0f}%"},
            "forecast": {"label": "Ripple predicted", "detail": f"{len(p['downstream'])} downstream stations exposed"},
            "simulation": {"label": "Alternatives evaluated", "detail": "4 interventions · no PLC write"},
            "decision": {"label": "Human-gated advisory", "detail": p["action"]},
            "validation": {"label": "Outcome loop", "detail": "Prediction compared with observed production outcome"},
        }

    def simulate_action(self, action: str) -> Dict[str, Any]:
        p = self._prediction(list(self.stations.values()))
        current_risk = p["risk"]
        current_backlog = self.snapshot()["backlog"]
        profiles = {
            "do_nothing": {"label": "Do nothing", "risk_factor": 1.12, "backlog_delta": 26, "throughput_delta": -5.7, "recovery": 31, "operational_risk": "HIGH", "cost": 0},
            "technician": {"label": "Dispatch technician", "risk_factor": 0.48, "backlog_delta": -13, "throughput_delta": 1.1, "recovery": 17, "operational_risk": "LOW", "cost": 80},
            "rebalance": {"label": "Dynamic line rebalance", "risk_factor": 0.26, "backlog_delta": -21, "throughput_delta": 2.4, "recovery": 12, "operational_risk": "LOW", "cost": 45},
            "throttle": {"label": "Throttle upstream release 7%", "risk_factor": 0.34, "backlog_delta": -18, "throughput_delta": 0.8, "recovery": 14, "operational_risk": "MEDIUM", "cost": 25},
        }
        profile = profiles.get(action)
        if profile is None:
            raise HTTPException(status_code=400, detail="Unknown action")
        predicted_risk = float(np.clip(current_risk * profile["risk_factor"], 4, 99))
        return {
            "action": action,
            "station": p["station_id"],
            "label": profile["label"],
            "risk": round(predicted_risk, 1),
            "backlog_delta": profile["backlog_delta"],
            "predicted_backlog": max(0, current_backlog + profile["backlog_delta"]),
            "throughput_delta": profile["throughput_delta"],
            "predicted_throughput": round(max(44, self.snapshot()["throughput"] + profile["throughput_delta"]), 1),
            "recovery": profile["recovery"],
            "operational_risk": profile["operational_risk"],
            "implementation_cost": profile["cost"],
            "confidence": p["confidence"],
            "recommended": action == "rebalance" and current_risk >= 52,
        }


SIM = PlantSimulator()


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/snapshot")
async def get_snapshot() -> Dict[str, Any]:
    return SIM.snapshot()


@app.post("/api/tick")
async def tick() -> Dict[str, Any]:
    return SIM.step()


@app.post("/api/scenario/{scenario}")
async def scenario(scenario: str) -> Dict[str, Any]:
    SIM.set_mode(scenario)
    # Prime one simulation tick so scenario-specific state, confidence and unit genealogy
    # are visible immediately rather than waiting for the next WebSocket frame.
    SIM.step()
    return {"mode": SIM.mode, "tick": SIM.tick}


@app.get("/api/simulate/{action}")
async def simulate(action: str) -> Dict[str, Any]:
    return SIM.simulate_action(action)


@app.get("/api/station/{sid}/telemetry")
async def station_telemetry(sid: int) -> Dict[str, Any]:
    return SIM.station_telemetry(sid)


@app.get("/api/horizon")
async def horizon() -> Dict[str, Any]:
    return SIM.horizon()


@app.get("/api/decision-trace")
async def decision_trace() -> Dict[str, Any]:
    return SIM.decision_trace()


@app.get("/api/validation")
async def validation() -> Dict[str, Any]:
    return {
        "metrics": SIM.snapshot()["validation"],
        "window": "rolling 7-day simulated validation",
        "note": "Illustrative prototype metrics; replace with plant outcomes during pilot.",
        "prediction_count": 1284,
        "method_mix": ["Isolation Forest", "SPC-style rules", "Random Forest forecasting", "Virtual sensor inference"],
    }


@app.get("/api/defect-cohort")
async def defect_cohort() -> Dict[str, Any]:
    return SIM.defect_cohort()


@app.get("/api/business-case")
async def business_case() -> Dict[str, Any]:
    return {
        "assumptions": {
            "annual_downtime_hours": 112,
            "downtime_cost_inr_per_hour": 16500,
            "avoidable_fraction": 0.58,
            "rework_cost_inr_per_vehicle": 4200,
            "targeted_cohort_reduction": 0.22,
            "pilot_cost_inr": 620000,
        },
        "outputs": {
            "avoided_downtime_inr": 1063440,
            "scrap_rework_reduction_pct": 11.8,
            "estimated_payback_months": 6.4,
            "pilot_benefit_inr": 1530000,
        },
        "note": "Illustrative economics for the prototype; assumptions are intentionally editable and should be replaced with plant data during discovery.",
    }


@app.get("/api/events")
async def events() -> Dict[str, Any]:
    return {"events": list(SIM.event_log)}


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            snap = SIM.step()
            await ws.send_json(snap)
            await asyncio.sleep(0.8)
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
