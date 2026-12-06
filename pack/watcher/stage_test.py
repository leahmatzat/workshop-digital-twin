"""Test calls: run the frozen watcher on test_A..D, write the hand-in CSV, and report it."""
import csv, json, os
from report import set_section
from scorecard import run_scorecard, save
from watcher import FEAT
from features import PACK
from build_report import FAULT_NAMES

HANDIN = os.path.join(PACK, "watcher_runs.csv")
BASELINE = {"test_A": ("other", "318.9", "pause"), "test_B": ("other", "320.8", "pause"),
            "test_C": ("other", "317.0", "pause"), "test_D": ("other", "320.4", "pause")}


def main():
    rows = run_scorecard(kind="test")
    save(rows, "test_v1")
    with open(HANDIN, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "fault", "detail", "alarm_s", "action"])
        for r in rows:
            w.writerow([r["run"], r["called"], r["detail_called"], "" if r["alarm_s"] is None else r["alarm_s"], r["action"]])
    table, story, series = [], [], []
    for r in rows:
        table.append([r["run"], {"v": FAULT_NAMES[r["called"]], "tone": "muted" if r["called"] == "normal" else "bad"},
                      r["detail_called"], {"v": r["tier"], "tone": {"alarm": "bad", "warn": "warn"}.get(r["tier"], "muted")},
                      f"{r['top_P']:.2f}" if r["called"] != "normal" else f"{r['top_P']:.2f} (highest fault)",
                      r["alarm_s"] if r["alarm_s"] is not None else "", r["action"],
                      " · ".join(BASELINE[r["run"]][::2])])
        strongest = sorted(((v[0], v[1], v[2], f) for f, d in r["evidence"].items() for v in d.values() if v[0] > 0), key=lambda x: -x[0])[:3]
        story.append(f"{r['run']}: " + ("; ".join(f"{s[1]} (t {s[2]:.0f} s, +{s[0]:.1f} for {FAULT_NAMES[s[3]]})" for s in strongest) or "no check moved off normal"))
        top = r["called"] if r["called"] != "normal" else r["top_fault"]
        series.append({"name": f"{r['run']} → P({FAULT_NAMES[top]})", "points": [(t, ps[top]) for t, k, ps in r["timeline"]]})
    set_section("test", "Test calls",
        "The watcher, frozen after the training round, run on the four unlabelled test runs. Hand-in written to pack/watcher_runs.csv (rename to <team>_runs.csv).",
        [{"type": "table", "columns": ["Run", "Called", "Detail", "Tier", "Certainty", "Alarm s", "Action", "Baseline starter said"],
          "numeric": [4, 5], "rows": table,
          "caption": "The baseline starter alarms on every test run at the very end and names each one 'other'."},
         {"type": "lines", "xmax": 330, "series": series,
          "caption": "Certainty over run time for each test run's leading fault."},
         {"type": "list", "items": story},
         {"type": "img", "src": "img/plates_test.jpg", "caption": "End photos of the test runs (deep-well plate left, clear plate right in each tile)."},
         {"type": "table", "columns": ["Open case", "What we see", "Why the watcher stays quiet"], "rows": [
             ["test_B", "A dip in clear-plate row B at the end: z −3.1 with row noise pooled across the plate, about −6 if each row gets its own (tiny) spread, and −4 on the baseline's band. Overall colour only slightly low (z −0.8). More dye left in the trough after the first draw than normal 6-column runs (80% vs 70–76%).",
              "With pooled noise the dip is inside what three normal runs can rule out, so it stays at Watch. The dye-left reading may just mean the trough started fuller (its start reading, 27, is above the normal 6-column runs' 19–24). If it is prefilled wells, the weakest wells are G3 (z −5.6) and B2 (z −4.1), but at about 6×6 px per well that is low certainty. Shown to the host, not alarmed.",
             ["test_C", "The plates end with less colour than any normal run (clear plate z −2.6), and the dye well kept the least colour after the first draw apart from test_A (62% vs 70–76%). It was first called low water, which was wrong.",
              "Low water has a fingerprint in this protocol: the second water trip (columns 5–6) runs short, so those columns come out darker than normal (train_07: late-column darkness z +1.5 and +2.7). test_C's late columns are paler instead (z −1.1 and −0.9), so it is not low water. Less colour overall without that pattern stays at Watch."]]]},
         {"type": "text", "text": "The live round runs through watcher/live_watch.py: see the Live round section below."}],
        stage=7, order=6,
        headline="Training 38/40, no false alarms. Test calls: test_D missing tips A E H (10.9 s), test_A low dye (92 s), test_B and test_C quiet, each with an open question.",
        log="Test calls written: watcher_runs.csv.")
    for r in rows:
        print(r["run"], r["called"], r["detail_called"], r["tier"], r["top_P"], r["alarm_s"], r["action"])
    print("wrote", HANDIN)


if __name__ == "__main__":
    main()
