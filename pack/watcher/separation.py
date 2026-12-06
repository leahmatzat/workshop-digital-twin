"""Separation report: which measurements tell each fault apart from normal, and how early.

For every scalar feature (a profile bin counts as one feature) at every checkpoint:
  z = (value - normal median) / noise
where noise is a robust spread of the normal runs, floored by the typical spread of that
feature family (3 normal runs alone give an over-confident spread).
Leave-one-out over the normal runs gives each feature's false-alarm risk: the largest |z| a
held-out normal run reaches. A feature is useful only if faults clear that margin.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(os.path.dirname(HERE), "report", "features.json")
ABS_FLOOR = {"layout": 0.01, "trough_dye_iphone": 0.75, "dye_left_ratio": 0.03}  # per-family floor on the noise (layout and ratio are 0-1 scores)
FAMILY_WEIGHT = 1.0  # spread is at least the family's median spread: bins of one profile share their noise
SKIP = {"t", "kind", "dye_axis_robot", "dye_axis_iphone", "iphone_shift", "iphone_t", "command", "error", "tip_holes"}


def flatten(ev):
    """{feature name: value} for one event."""
    out = {}
    for k, v in ev.items():
        if k in SKIP:
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                out[f"{k}.{kk}"] = float(vv)
        elif isinstance(v, list):
            for i, vv in enumerate(v):
                out[f"{k}[{i + 1}]"] = float(vv)
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def table(runs):
    """{(run, checkpoint): {feature: value}}"""
    T = {}
    for m in runs:
        for ev in m["events"]:
            if ev["kind"] in ("step_failed",):
                continue
            T[(m["run"], ev["kind"])] = {"t": ev["t"], **flatten(ev)}
    return T


def family(f):
    return f.split("[")[0].split(".")[0]


class Normal:
    """Normal reference for every (checkpoint, feature), with a robust, floored spread."""

    def __init__(self, T, normal_runs):
        self.ref = {}
        keys = {(ck, f) for (r, ck), d in T.items() if r in normal_runs for f in d if f != "t"}
        spreads = {}
        for ck, f in keys:
            vals = np.array([T[(r, ck)][f] for r in normal_runs if (r, ck) in T and f in T[(r, ck)]])
            if len(vals) < 2:
                continue
            med = float(np.median(vals))
            s = max(float(np.std(vals, ddof=1)), 1.4826 * float(np.median(np.abs(vals - med))))
            self.ref[(ck, f)] = [med, s, len(vals)]
            spreads.setdefault((ck, family(f)), []).append(s)
        for (ck, f), v in self.ref.items():   # floor: half the family's median spread, and an absolute floor
            fam = np.median(spreads[(ck, family(f))])
            v[1] = max(v[1], FAMILY_WEIGHT * fam, ABS_FLOOR.get(family(f), 0.75))

    def z(self, ck, f, x):
        if (ck, f) not in self.ref:
            return None
        med, s, n = self.ref[(ck, f)]
        return (x - med) / s


def normal_runs_for(ck, runs):
    """Pre-flight features compare against every normal run; plate features only against 6-column ones."""
    return [m["run"] for m in runs if m["label"].get("fault") == "normal" and (ck in ("preflight", "after_dye") or m["columns"] == 6)]


def build(runs):
    T = table(runs)
    cks = sorted({ck for (_, ck) in T})
    models = {ck: Normal(T, normal_runs_for(ck, runs)) for ck in cks}
    # leave-one-out false-alarm risk
    loo = {}
    for ck in cks:
        nr = normal_runs_for(ck, runs)
        for held in nr:
            mdl = Normal(T, [r for r in nr if r != held])
            for f, x in T.get((held, ck), {}).items():
                if f == "t":
                    continue
                z = mdl.z(ck, f, x)
                if z is not None:
                    loo[(ck, f)] = max(loo.get((ck, f), 0), abs(z))
    return T, models, loo


def separation(runs):
    T, models, loo = build(runs)
    faults = [m for m in runs if m["label"].get("fault") not in (None, "normal")]
    rows = []
    for m in faults:
        for (r, ck), d in T.items():
            if r != m["run"]:
                continue
            for f, x in d.items():
                if f == "t":
                    continue
                z = models[ck].z(ck, f, x)
                if z is None:
                    continue
                risk = loo.get((ck, f), 99)
                rows.append({"fault": m["label"]["fault"], "run": r, "checkpoint": ck, "t": d["t"], "feature": f,
                             "value": x, "z": z, "loo_normal_max": risk, "margin": abs(z) - risk})
    return rows, T, models, loo


if __name__ == "__main__":
    runs = json.load(open(FEAT))
    rows, *_ = separation(runs)
    for fault in sorted({r["fault"] for r in rows}):
        best = sorted([r for r in rows if r["fault"] == fault], key=lambda r: -r["margin"])[:8]
        print("==", fault)
        for r in best:
            print(f"  {r['checkpoint']:12} t={r['t']:5.0f} {r['feature']:28} z={r['z']:7.1f} normal LOO max {r['loo_normal_max']:5.1f} margin {r['margin']:6.1f}")
