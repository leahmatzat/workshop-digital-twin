"""Write the regions, twin, separation, watcher and training-scorecard sections of the report."""
import json, sys
import numpy as np
from report import set_section
from separation import separation, FEAT
from scorecard import run_scorecard, save
from watcher import WARN, ALARM, PRIOR

FAULT_NAMES = {"tip_miss": "tip miss", "missing_tips": "missing tips", "low_water": "low water", "low_dye": "low dye",
               "prefilled_wells": "prefilled wells", "plates_swapped": "plates swapped", "other": "other", "normal": "normal"}


def regions():
    set_section("regions", "Camera regions",
        "Where the watcher looks. The robot camera does not move between runs (phase correlation shift under 0.15 px across all 12 runs), so fixed regions work; the iPhone is hand-placed and shifts by a few pixels, so each iPhone frame is aligned to a reference first.",
        [{"type": "img", "src": "img/regions.jpg", "caption": "Robot camera, end of a normal run. Regions found from where dye appears between the start and end photos of the normal runs."},
         {"type": "table", "columns": ["Region", "What it measures", "Resolution"], "rows": [
             ["Tip column (8 holes)", "Is each tip there before the run starts (dark hole = no tip)", "about 8 px between holes"],
             ["Dye well (D2 well 1)", "How much dye is in the trough; iPhone front view is sharper", "robot 40×56 px; iPhone 48×100 px"],
             ["D1 deep-well plate, columns 1–6", "Colour added during the dilution, per row and per column", "about 7 px per column"],
             ["D3 clear plate, columns 1–6", "Colour copied to the clear plate, per row, column and well", "about 6×6 px per well"],
             ["Exposure patch (bare deck, C3)", "Corrects the camera's exposure, which shifts ~5% between photos", ""]]},
         {"type": "img", "src": "img/tips.jpg", "caption": "Tip column at the start photo (t ≈ 7–16 s). Claret circles = holes read as empty. train_06: B D G; test_D: A E H; train_05: all 8."},
         {"type": "img", "src": "img/dye.jpg", "caption": "iPhone view of the dye well at the start and after the first dye draw. Normal 6-column runs keep 70–76% of the colour; test_A's well is empty (3%)."},
         ], stage=2, order=1, log="Camera regions mapped from the data; robot camera confirmed fixed across runs.")


def twin(runs):
    set_section("twin", "Twin reference",
        "The twin's expectation for each checkpoint is built from the normal runs, and every measurement is scored as a z-score against it. With only three normal 6-column runs the spread is the weak point, so it is guarded three ways.",
        [{"type": "table", "columns": ["Guard", "Why"], "rows": [
            ["Leave-one-out: a normal run is never in its own reference", "Otherwise every normal run looks perfectly normal"],
            ["Noise floor: each measure's spread is at least its family's median spread (rows share noise)", "Two or three runs can agree by luck and give a tiny spread"],
            ["Exposure correction against bare deck", "Without it, train_07 looked 10σ different at a point where no dye had moved: a fake low-water signal"],
            ["Pre-flight features use all 4 normal runs; plate features only the 6-column ones", "The 12-column run has a different plate pattern"]]},
         {"type": "list", "items": [
            "Dye colour is not a concentration scale at this resolution: concentrated dye goes dark, so a low-water plate reads less coloured, not more. The watcher uses darkness as well as colour.",
            "The dye well's colour at the start varies a lot between normal runs (train_01 is as pale as test_A), but the share of colour left 6 s after the first draw is steady (70–76% in the 6-column normal runs, 60% in the 12-column one). The dye's colour is learned from the dye well itself, so blue dye works as well as pink.",
            "Wrong volumes are only visible through their effect on colour; the logs record what was commanded, not what moved."]},
         {"type": "timeline", "total": 320, "phases": [
             {"name": "tip pick-up", "t0": 9.6, "t1": 21.4}, {"name": "water", "t0": 21.4, "t1": 55.1},
             {"name": "dye", "t0": 75.1, "t1": 90.9}, {"name": "carry", "t0": 90.9, "t1": 163.9},
             {"name": "copy", "t0": 183.4, "t1": 266.6}, {"name": "return", "t0": 286.1, "t1": 298.9}],
          "marks": [{"name": "pre-flight", "t": 7}, {"name": "dye left", "t": 92}, {"name": "03_dilution", "t": 181},
                    {"name": "04_copy", "t": 284}, {"name": "05_end", "t": 316}]},
         {"type": "text", "text": "Checks the watcher runs, in time order: pre-flight deck (tips, plates, dye) at about 7 s, dye left in the trough about 25 s after the first dye draw, then the plates at each checkpoint photo."}],
        stage=3, order=2, log="Twin reference built: leave-one-out, noise floors and exposure correction.")


def sep(runs):
    rows, T, models, loo = separation(runs)
    blocks = []
    for fault in ("plates_swapped", "tip_miss", "missing_tips", "low_water"):
        fr = [r for r in rows if r["fault"] == fault and "grid" not in r["feature"]]
        best = sorted(fr, key=lambda r: -r["margin"])[:6]
        blocks.append({"type": "bars", "threshold": None,
                       "rows": [[f"{r['checkpoint']} · {r['feature']}", abs(r["z"]), "good" if r["margin"] > 3 else "warn" if r["margin"] > 0 else "bad"] for r in best],
                       "caption": f"{FAULT_NAMES[fault]}: strongest measurements, |z| against normal. Teal = clears the worst held-out normal run by more than 3; amber = by less; claret = no better than normal noise."})
    # signal scorecard
    srows = []
    for fault in sorted({r["fault"] for r in rows}):
        for r in sorted([r for r in rows if r["fault"] == fault and "grid" not in r["feature"]], key=lambda r: -r["margin"])[:3]:
            srows.append([FAULT_NAMES[fault], r["feature"], r["checkpoint"], round(r["t"]), round(r["z"], 1), round(r["loo_normal_max"], 1),
                          {"v": round(r["margin"], 1), "tone": "good" if r["margin"] > 3 else "warn" if r["margin"] > 0 else "bad"}])
    blocks.insert(0, {"type": "table", "columns": ["Fault", "Measurement", "Checkpoint", "t s", "z", "Worst normal |z|", "Margin"],
                      "numeric": [3, 4, 5, 6], "rows": srows,
                      "caption": "Signal scorecard. Margin = how far the fault run sits beyond the worst held-out normal run. The tip-hole check is not here: empty and filled holes differ by about 9σ, so it is a rule, not a z-score."})
    set_section("separation", "Separation report",
        "Which measurements actually tell each fault apart from normal, and how early. This is what decided the watcher's rules.",
        blocks + [{"type": "list", "items": [
            "Plates swapped: separates hugely at 7 s (deck similarity z −32).",
            "Missing tips and tip miss: the tip holes decide it at pre-flight; the plate rows confirm it later (z −13).",
            "Low water: nothing separates early. The best single measures clear normal noise by only 2–4σ, at the end of the run, and single wells are noisy. The watcher therefore averages a few whole-plate colour measures and only reaches Warn.",
            "Low dye and prefilled wells have no train example; their checks come from the twin (dye drawn vs expected; one row short with the rest normal)."]}],
        stage=4, order=3, log="Separation report: plates/tips separate at pre-flight, low water only weakly at the end.")


def watcher_and_scorecard():
    rows = run_scorecard()
    path = save(rows, "train_v1")
    total = sum(r["points"] for r in rows)
    set_section("watcher", "Watcher and certainty",
        "Each check adds evidence (log-odds) to one fault; within an evidence family only the strongest piece counts, so one signal seen at two checkpoints is not double-counted. Start: P = 0.12 per fault.",
        [{"type": "table", "columns": ["Tier", "Certainty", "What happens", "Counts as alarm"], "rows": [
            [{"v": "Watch", "tone": "muted"}, "below 0.6", "logged only", "no"],
            [{"v": "Warn", "tone": "warn"}, "0.6 – 0.9", "fault named in the hand-in, shown to the host with evidence", "no"],
            [{"v": "Alarm", "tone": "bad"}, "0.9 and up, or a robot error", "alarm time set, action proposed to the host", "yes"]]},
         {"type": "table", "columns": ["Check", "When", "Evidence for"], "rows": [
            ["Robot step failed (error 3003)", "as it happens", "tip miss (hard fact)"],
            ["Tip holes empty in the tip column", "pre-flight ~7 s", "all 8: tip miss; 1–7: missing tips + which rows"],
            ["Deck slots D1/D3 unlike the normal deck", "pre-flight", "plates swapped"],
            ["Dye well colour at start", "pre-flight", "low dye (weak: normal runs vary)"],
            ["Share of dye left after the first draw", "~92 s (6 s after the draw)", "low dye (strong)"],
            ["One plate row short of colour, rest normal", "03_dilution / 04_copy / 05_end", "prefilled wells + the two weakest wells"],
            ["Whole plate short of colour, tips and dye fine", "03_dilution / 04_copy / 05_end", "low water"]]},
         {"type": "table", "columns": ["Fault caught", "Before the dye goes in", "After"], "rows": [
            ["tip miss", "retry on the next full column", "retry"], ["missing tips", "pause: swap to a full column", "call a human"],
            ["plates swapped", "pause: swap them back", "call a human"], ["low water", "pause: top up trough 2 (before ~75 s)", "call a human"],
            ["low dye", "pause: top up trough 1 (before ~91 s)", "call a human"], ["prefilled wells", "pause: fresh plate", "call a human"]],
          "caption": "Respond: pause while nothing is spoiled, call a human once the plate is already wrong."}],
        stage=5, order=4, log="Watcher built: evidence families, three tiers, time-aware actions.")

    def tone_pts(p): return {"v": p, "tone": "good" if p == 5 else "warn" if p >= 3 else "bad"}
    table = [[r["run"].replace("_photo_only", ""), FAULT_NAMES.get(r["truth"], r["truth"]),
              {"v": FAULT_NAMES.get(r["called"], r["called"]), "tone": "good" if r["called"] == r["truth"] else "bad"},
              {"v": r["tier"], "tone": {"alarm": "bad", "warn": "warn"}.get(r["tier"], "muted")}, f"{r['certainty']:.2f}",
              f"{r['detail_truth']} / {r['detail_called']}" if r["detail_truth"] else "", r["alarm_s"] if r["alarm_s"] is not None else "",
              r["fault_t"] if r["fault_t"] is not None else "", r["earliest_warn_s"] if r["earliest_warn_s"] is not None else "",
              r["action"], tone_pts(r["points"]), f"{r['peak_any_fault']:.2f}"] for r in rows]
    series = []
    for r in rows:
        if r["truth"] == "normal":
            pts = [(t, max(ps.values())) for t, k, ps in r["timeline"]]
            name = f"{r['run'][6:].replace('_normal','').replace('_12col',' 12col')} (normal, highest fault)"
        else:
            pts = [(t, ps.get(r["truth"], 0)) for t, k, ps in r["timeline"]]
            name = f"{r['run'][6:].replace('_photo_only','')} → P({FAULT_NAMES[r['truth']]})"
        series.append({"name": name, "points": [(min(t, 330), p) for t, p in pts]})
    # calibration: certainty band vs correct
    bands = {"alarm (≥0.9)": [0, 0], "warn (0.6–0.9)": [0, 0], "watch / normal": [0, 0]}
    for r in rows:
        b = "alarm (≥0.9)" if r["tier"] == "alarm" else "warn (0.6–0.9)" if r["tier"] == "warn" else "watch / normal"
        bands[b][0] += 1; bands[b][1] += int(r["called"] == r["truth"])
    cal = [[b, n, c, f"{c / n:.0%}" if n else ""] for b, (n, c) in bands.items()]
    set_section("scorecard", "Training scorecard",
        f"{total} of {5 * len(rows)} points on the {len(rows)} train runs. Every fault is named correctly and no normal run alarms; the highest any fault reached on a normal run was {max(r['peak_any_fault'] for r in rows if r['truth'] == 'normal'):.2f}.",
        [{"type": "table", "columns": ["Run", "Truth", "Called", "Tier", "Certainty", "Detail truth / called", "Alarm s", "Fault s", "Earliest warn s", "Action", "Points", "Peak normal-run P"],
          "numeric": [4, 6, 7, 8, 10, 11], "rows": table,
          "caption": f"Saved as {path.split('pack/')[-1]}. Fault s = when the robot first meets the fault in the twin's plan; an alarm before it counts as caught early."},
         {"type": "lines", "xmax": 330, "series": series,
          "caption": "Certainty over run time on each train run. Fault runs show P(true fault); normal runs show the highest P of any fault. Missing tips, tip miss and swapped plates cross Alarm before the robot reaches them; low water only reaches Warn, at the end."},
         {"type": "table", "columns": ["Certainty band", "Runs", "Called correctly", "Rate"], "numeric": [1, 2, 3], "rows": cal,
          "caption": "Calibration on the train runs. Only 8 runs, and the rules were designed while looking at them, so this is an optimistic check, not proof."},
         {"type": "list", "items": [
            "Lost points: low water is named but never alarmed (no timing or action point). Catching it early needs a view of trough 2's level during the water draw (~22–55 s); neither camera resolves clear water in a clear trough well enough yet.",
            "Margins are thin where they matter: train_07 reaches only 0.66 (Warn starts at 0.60), and the 12-column run cannot be checked on the plates (no 12-column reference).",
            "Proposed next improvements, from this round: (1) a side-on iPhone crop of trough 2 during the water draw, (2) more normal runs to tighten the spread (each one narrows every threshold), (3) synthetic low-dye and prefilled frames to test those rules, which have no real example."]}],
        stage=6, order=5,
        headline=f"Training round: {total}/{5 * len(rows)} points. Tips, tip miss and swapped plates are caught before the robot reaches them; low water is named, but only at Warn and only at the end.",
        log=f"Training scorecard: {total}/{5 * len(rows)}, no false alarms on normal runs.")
    return rows


if __name__ == "__main__":
    runs = json.load(open(FEAT))
    regions(); twin(runs); sep(runs); watcher_and_scorecard()
    print("report updated")
