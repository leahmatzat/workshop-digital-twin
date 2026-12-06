"""Scorecards: run the watcher on the train runs and score it the way the workshop does.

Points per run (max 5): normal run 5 for staying quiet, 0 otherwise. Faulty run: 2 right fault,
+1 right detail, +1 alarm within 60 s of the fault, +1 sensible action (needs an alarm).
Assumptions (the README does not pin these down):
  - fault time = when the robot first meets the fault in the twin's plan (see FAULT_STEP);
    an alarm before that also counts (caught early)
  - faults with no detail get the detail point when the fault is right
  - a fault named at Warn without an alarm on a normal run counts as a false alarm
"""
import csv, datetime, json, os, sys
from watcher import watch_all, FEAT, WARN, ALARM, FAULTS
from features import PACK, load_run

OUT = os.path.join(PACK, "report", "scorecards")
SENSIBLE = {"tip_miss": {"retry", "pause"}, "missing_tips": {"pause", "call_human"},
            "low_water": {"pause", "call_human"}, "low_dye": {"pause", "call_human"},
            "prefilled_wells": {"pause", "call_human"}, "plates_swapped": {"pause", "call_human"},
            "other": {"pause", "call_human"}}


def fault_time(run_name, fault):
    r = load_run(run_name)
    st = r["steps"]
    first = lambda pred: next((float(s["t_start_s"]) for s in st if pred(s)), None)
    if fault in ("tip_miss", "missing_tips"):
        return first(lambda s: s["command"] == "pickUpTip")
    if fault == "low_water":
        return first(lambda s: s["command"] == "aspirate" and s["well"] in ("A2", "A3") and s["labware"] == "Dye and water")
    if fault == "low_dye":
        return first(lambda s: s["command"] == "aspirate" and s["well"] == "A1" and s["labware"] == "Dye and water")
    return 0.0


def score(res, label):
    truth = label.get("fault", "normal")
    tdet = label.get("detail", "")
    if truth == "normal":
        quiet = res["fault"] == "normal" and res["alarm_s"] is None
        return {"points": 5 if quiet else 0, "fault_t": None, "parts": "quiet" if quiet else "false alarm"}
    ft = fault_time(res["run"], truth) if truth != "plates_swapped" or "photo_only" not in res["run"] else 0.0
    pts, parts = 0, []
    if res["fault"] == truth:
        pts += 2; parts.append("fault +2")
        expect_detail = truth in ("missing_tips", "prefilled_wells")
        if (not expect_detail) or set(res["detail"].split()) == set(tdet.split()):
            pts += 1; parts.append("detail +1")
    if res["alarm_s"] is not None and ft is not None and res["alarm_s"] - ft <= 60:
        pts += 1; parts.append("in time +1")
    if res["alarm_s"] is not None and res["action"] in SENSIBLE.get(truth, set()):
        pts += 1; parts.append("action +1")
    return {"points": pts, "fault_t": ft, "parts": ", ".join(parts) or "missed"}


def earliest(res, truth):
    for t, k, ps in res["timeline"]:
        if truth in ps and ps[truth] >= WARN:
            return t, k
    return None, None


def run_scorecard(names=None, kind="train"):
    runs = json.load(open(FEAT))
    results = watch_all(runs, names)
    lab = {m["run"]: m["label"] for m in runs}
    rows = []
    for r in results:
        if kind == "train" and not r["run"].startswith("train"):
            continue
        if kind == "test" and not r["run"].startswith("test"):
            continue
        L = lab[r["run"]]
        truth = L.get("fault", "?")
        sc = score(r, L) if kind == "train" else {"points": None, "fault_t": None, "parts": ""}
        e_t, e_k = earliest(r, truth) if kind == "train" and truth != "normal" else (None, None)
        peak = max((max(ps.values()) for _, _, ps in r["timeline"]), default=0)
        rows.append({"run": r["run"], "truth": truth, "called": r["fault"], "certainty": round(r["top_P"] if r["fault"] != "normal" else 1 - r["top_P"], 2),
                     "tier": r["tier"], "detail_truth": L.get("detail", "") if truth in ("missing_tips", "prefilled_wells") else "",
                     "detail_called": r["detail"], "alarm_s": None if r["alarm_s"] is None else round(r["alarm_s"], 1),
                     "fault_t": None if sc["fault_t"] is None else round(sc["fault_t"], 1),
                     "earliest_warn_s": None if e_t is None else round(e_t, 1), "earliest_at": e_k,
                     "action": r["action"], "points": sc["points"], "why": sc["parts"],
                     "peak_any_fault": round(peak, 2), "top_fault": r["top_fault"], "top_P": round(r["top_P"], 2),
                     "evidence": r["evidence"], "timeline": r["timeline"]})
    return rows


def save(rows, tag):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{datetime.date.today().isoformat()}_{tag}.csv")
    keys = [k for k in rows[0] if k not in ("evidence", "timeline")]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    return p


if __name__ == "__main__":
    rows = run_scorecard()
    for r in rows:
        print(f"{r['run']:34} truth {r['truth']:14} called {r['called']:14} {r['tier']:5} P{r['certainty']:.2f} alarm {r['alarm_s']} (fault t {r['fault_t']}) "
              f"earliest {r['earliest_warn_s']} action {r['action']:10} pts {r['points']} [{r['why']}] peak {r['peak_any_fault']}")
    print("total", sum(r["points"] for r in rows), "of", 5 * len(rows))
    print("saved", save(rows, "train_v1"))
