"""The Catch & Respond watcher.

It replays a run's measurements strictly in time order (it never looks ahead) and keeps a
certainty per fault as log-odds. Each check adds evidence to one fault and one evidence
family; within a family only the strongest piece counts, so the same signal seen at two
checkpoints is not counted twice. Tiers: Watch < 0.6 <= Warn < 0.9 <= Alarm.

The normal reference always leaves out the run being watched (leave-one-out), so a normal
train run is judged exactly like an unseen run.
"""
import json, math, os
import numpy as np
from separation import Normal, table, normal_runs_for, flatten

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(os.path.dirname(HERE), "report", "features.json")
ROWS = "ABCDEFGH"
FAULTS = ["tip_miss", "missing_tips", "low_water", "low_dye", "prefilled_wells", "plates_swapped", "other"]
PRIOR = -2.0               # log-odds before any evidence: P = 0.12 per fault
WARN, ALARM = 0.6, 0.9
HOLE_FULL, HOLE_SD = 115.0, 10.0   # tip-hole brightness with a tip, and its spread (normal runs)
# checks that compare absolute amounts of colour with the reference runs: only valid for the same dye colour
ABSOLUTE_COLOUR = {"dye_trough_start", "colour_deficit", "one_row", "plate_confirms"}
COLOUR_CAP = 1.0   # prior -2 + 1 = -1 -> P 0.27, always Watch
LATE_DARK_FULL = 1.0          # late-column darkening z at which low-water evidence counts in full
LOW_WATER_UNCONFIRMED = 1.0   # cap on low-water evidence before the late columns can be checked (Watch)
DEFICIT_FEATURES = {"03_dilution": ["D1_total"], "04_copy": ["D3_total", "D1_total"],
                    "05_end": ["D3_total", "D1_total", "D3_cols[3]"]}


def ev(z, z0, slope=1.2, lo=-1.0, hi=8.0):
    """Evidence (log-odds) from a z-score in the fault's direction: zero at z0, capped."""
    return float(np.clip(slope * (z - z0), lo, hi))


def prob(logit):
    return 1 / (1 + math.exp(-logit))


class Watcher:
    def __init__(self, run, runs):
        self.run = run
        self.T = table(runs)
        self.models = {}
        self.normals = {}
        for ck in {ck for (_, ck) in self.T}:
            nr = [r for r in normal_runs_for(ck, runs) if r != run["run"]]
            self.models[ck] = Normal(self.T, nr)
            self.normals[ck] = nr
        self._loo = {}
        self.same_colour, self.hue_angle = True, 0.0
        self.capped = {}                              # family -> why its evidence can't go past Watch
        self.evidence = {f: {} for f in FAULTS}     # fault -> family -> (logit, text, t)
        self.detail = {}
        self.timeline = []                            # (t, {fault: P}) after every event
        self.log = []

    # ---- bookkeeping ----
    def add(self, fault, family, logit, text, t):
        if not self.same_colour and family in ABSOLUTE_COLOUR and logit > COLOUR_CAP:
            # the reference runs used a different dye colour, so absolute colour amounts can't be compared
            logit, text = COLOUR_CAP, text + f" (capped at Watch: this run's dye is {self.hue_angle:.0f}° away from the reference dye)"
        if family in self.capped and logit > COLOUR_CAP:
            logit, text = COLOUR_CAP, text + f" (capped at Watch: {self.capped[family]})"
        old = self.evidence[fault].get(family)
        if old is None or logit > old[0]:
            self.evidence[fault][family] = (logit, text, t)
        self.log.append((t, fault, family, round(logit, 2), text))

    def P(self, fault):
        return prob(PRIOR + sum(v[0] for v in self.evidence[fault].values()))

    def z(self, ck, f):
        d = self.T.get((self.run["run"], ck), {})
        return None if f not in d else self.models[ck].z(ck, f, d[f])

    def z0(self, ck, f, base):
        """Evidence starts only beyond what normal runs reach: the largest |z| of a held-out normal
        run (leave-one-out among the reference runs, never including the run being watched)."""
        if (ck, f) not in self._loo:
            worst = 0.0
            nr = self.normals.get(ck, [])
            for held in nr:
                if (held, ck) not in self.T or f not in self.T[(held, ck)]:
                    continue
                m = Normal(self.T, [r for r in nr if r != held])
                zz = m.z(ck, f, self.T[(held, ck)][f])
                if zz is not None:
                    worst = max(worst, abs(zz))
            self._loo[(ck, f)] = worst
        return max(base, self._loo[(ck, f)] + 0.5)

    def explained(self):
        """Faults already at Warn or above (later plate deficits are blamed on these first)."""
        return [f for f in FAULTS if self.P(f) >= WARN]

    # ---- checks, one per kind of event ----
    def on_step_failed(self, e):
        tipish = "tip" in e["error"].lower() or "3003" in e["error"]
        self.add("tip_miss" if tipish else "other", "robot_error", 12.0, f"robot reported {e['command']} failed: {e['error']}", e["t"])

    def on_preflight(self, e):
        t = e["t"]
        self.same_colour = e.get("dye_same_colour", True)
        self.hue_angle = e.get("dye_hue_angle", 0.0)
        if not self.same_colour:
            self.log.append((t, "-", "dye_colour", 0, f"dye colour differs from the reference runs by {self.hue_angle:.0f}°: colour-amount checks capped at Watch; tip, deck and dye-left checks unaffected"))
        holes = e.get("tip_holes")
        if holes:
            empty = [r for r, v in holes.items() if v < 60]
            if empty:
                zmin = min((HOLE_FULL - holes[r]) / HOLE_SD for r in empty)
                fault = "tip_miss" if len(empty) == 8 else "missing_tips"
                self.add(fault, "tip_holes", ev(zmin, 3), f"{len(empty)} of 8 tips missing in the tip column (rows {' '.join(empty)})", t)
                if fault == "missing_tips":
                    self.detail["missing_tips"] = " ".join(empty)
        zl = [self.z("preflight", f"layout.{s}") for s in ("D1", "D3")]
        zl = [x for x in zl if x is not None]
        if zl and min(zl) < 0:
            self.add("plates_swapped", "deck_layout", ev(-min(zl), 4), f"deck slots D1/D3 look unlike the normal deck (z {min(zl):.1f})", t)
        zd = [self.z("preflight", f) for f in ("trough_dye_iphone.mean", "trough_dye_robot")]
        zd = [x for x in zd if x is not None]
        if zd:
            zz = float(np.mean(zd))
            z0 = max(self.z0("preflight", "trough_dye_iphone.mean", 4), self.z0("preflight", "trough_dye_robot", 4))
            self.add("low_dye", "dye_trough_start", ev(-zz, z0, lo=-0.3), f"dye well colour at start, z {zz:.1f} (normal runs vary a lot here)", t)

    def on_after_dye(self, e):
        z = self.z("after_dye", "dye_left_ratio")
        if z is not None:
            self.add("low_dye", "dye_drawn", ev(-z, self.z0("after_dye", "dye_left_ratio", 3)), f"dye left in the trough after the first draw: {e['dye_left_ratio']:.0%} (z {z:.1f})", e["t"])

    def on_plate(self, e):
        ck, t = e["kind"], e["t"]
        if ck == "01_water" or self.run["columns"] != 6:
            return   # no dye on the plates yet / no 6-column reference for a 12-column run
        plate, rows_f = ("D1", "D1_rows") if ck == "03_dilution" else ("D3", "D3_rows")
        rz = [self.z(ck, f"{rows_f}[{i}]") for i in range(1, 9)]
        if any(x is None for x in rz):
            return
        # colour deficit: the average of a few whole-plate colour measures (averaging cuts the noise)
        dfeat = DEFICIT_FEATURES[ck]
        s = float(np.mean([self.z(ck, f) for f in dfeat]))
        low_rows = [ROWS[i] for i, x in enumerate(rz) if x < -4]
        worst = -min(rz)
        why = self.explained()
        text = f"{plate} plate at {ck}: colour deficit z {s:.1f}; rows below normal {' '.join(low_rows) or 'none'} (worst z {-worst:.1f})"
        if "missing_tips" in why or "low_dye" in why:   # already explained: confirm, don't invent a new fault
            for f in ("missing_tips", "low_dye"):
                if f in why and (s < -1.5 or worst > 4):
                    self.add(f, "plate_confirms", ev(max(worst, -s * 2), 3, hi=3), text + " (consistent with the fault already found)", t)
            return
        if len(low_rows) == 1 and s > -1.5:
            # one row short and the rest normal: what water put by hand into a well would look like
            self.add("prefilled_wells", "one_row", ev(worst, 4), text + ": one row short of dye, rest of the plate normal", t)
            if ck in ("04_copy", "05_end"):
                gz = np.array([[self.z(ck, f"D3_grid[{i * 6 + j + 1}]") or 0 for j in range(6)] for i in range(8)])
                idx = np.argsort(gz.ravel())[:2]
                self.detail["prefilled_wells"] = " ".join(f"{ROWS[i // 6]}{i % 6 + 1}" for i in sorted(idx))
        if s < -1.0:
            # Less colour overall is not enough: too little water in the trough starves the second water
            # trip (columns 5-6), so those columns end up MORE concentrated (darker) than normal. A plate
            # that is short of colour with normal or paler late columns is something else.
            if ck == "03_dilution":
                # the clear plate isn't filled yet, so the fingerprint can't be checked: hint only
                self.add("low_water", "colour_deficit", ev(-s, 1.0, slope=2.0, hi=LOW_WATER_UNCONFIRMED),
                         text + ": plate short of colour; low water not confirmed until the late columns can be checked", t)
            else:
                late = float(np.mean([self.z(ck, f"D3_dark_cols[{i}]") or 0 for i in (5, 6)]))
                k = float(np.clip(late / LATE_DARK_FULL, 0, 1))
                if k > 0:
                    self.add("low_water", "colour_deficit", k * ev(-s, 1.0, slope=2.0),
                             text + f"; late columns 5-6 darker than normal (z {late:+.1f}), the sign of too little water for the second water trip", t)
                else:
                    self.log.append((t, "low_water", "colour_deficit", 0.0,
                                     text + f"; but late columns 5-6 are not darker (z {late:+.1f}), so this is not the low-water pattern"))

    # ---- replay ----
    def feed(self, e):
        """One new measurement (live use: events arrive one at a time, in time order)."""
        k = e["kind"]
        if k != "step_failed":
            self.T[(self.run["run"], k)] = {"t": e["t"], **flatten(e)}
        if k == "step_failed":
            self.on_step_failed(e)
        elif k == "preflight":
            self.on_preflight(e)
        elif k == "after_dye":
            self.on_after_dye(e)
        else:
            self.on_plate(e)
        self.timeline.append((e["t"], k, {f: round(self.P(f), 3) for f in FAULTS}))

    def replay(self):
        for e in sorted(self.run["events"], key=lambda e: e["t"]):
            self.feed(e)
        return self.result()

    def result(self):
        alarm = None
        for t, k, ps in self.timeline:
            hit = [f for f in FAULTS if ps[f] >= ALARM]
            if hit:
                f = max(hit, key=lambda f: ps[f])
                alarm = {"t": t, "fault": f, "P": ps[f], "at": k}
                break
        final = {f: self.P(f) for f in FAULTS}
        top = max(final, key=final.get)
        # name a fault at Warn or above; claim an alarm time only if it reached Alarm during the run
        fault = alarm["fault"] if alarm else ("normal" if final[top] < WARN else top)
        tier = "alarm" if alarm else ("warn" if final[top] >= WARN else "watch")
        return {"run": self.run["run"], "fault": fault, "certainty": final.get(fault, 1 - final[top]) if fault != "normal" else 1 - final[top],
                "top_fault": top, "top_P": final[top], "tier": tier,
                "alarm_s": alarm["t"] if alarm else None, "alarm_at": alarm["at"] if alarm else None,
                "detail": self.detail.get(fault, ""), "timeline": self.timeline,
                "evidence": {f: {fam: [round(v[0], 2), v[1], v[2]] for fam, v in d.items()} for f, d in self.evidence.items() if d},
                "phase": None}


# ---------------- respond ----------------
# phase boundaries from the twin's normal timeline (train_02): what is already spoiled by time t
WATER_START, DYE_START, CARRY_START = 21.4, 75.0, 90.9


def decide(fault, alarm_s):
    """Action for an alarm, depending on what the run has already used up by then."""
    if fault in (None, "normal") or alarm_s is None:
        return "none"
    t = alarm_s
    if fault == "tip_miss":
        return "retry"                          # pick up from the next full column
    if fault == "plates_swapped":
        return "pause" if t < WATER_START else "call_human"
    if fault == "missing_tips":
        return "pause" if t < WATER_START else "call_human"   # swap to a full column before any liquid moves
    if fault == "low_water":
        return "pause" if t < DYE_START else "call_human"     # top up before dye goes in
    if fault == "low_dye":
        return "pause" if t < CARRY_START else "call_human"   # top up before the carry starts
    if fault == "prefilled_wells":
        return "pause" if t < WATER_START else "call_human"
    return "pause"


def watch_all(runs, names=None):
    out = []
    for m in runs:
        if names and m["run"] not in names:
            continue
        res = Watcher(m, runs).replay()
        res["action"] = decide(res["fault"], res["alarm_s"])
        out.append(res)
    return out


if __name__ == "__main__":
    runs = json.load(open(FEAT))
    for r in watch_all(runs):
        print(f"{r['run']:34} -> {r['fault']:15} tier {r['tier']:5} P {r['top_P']:.2f} ({r['top_fault']}) alarm {r['alarm_s']} at {r['alarm_at']} detail '{r['detail']}' action {r['action']}")
