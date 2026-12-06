"""Stage 0: setup report. Environment, data inventory, and the twin's phase timeline."""
import os, sys, platform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "starter"))
import cv2, numpy as np
from common import load_run, run_names
from report import set_section
from twin_timeline import phases_from_steps

names = [n for n in run_names() if not n.startswith(".")]
rows = []
for n in names:
    r = load_run(n)
    lab = r["info"].get("label", {})
    end = max((float(s["t_end_s"] or 0) for s in r["steps"]), default=None)
    fail = [s for s in r["steps"] if s["status"] == "failed"]
    split = "train" if n.startswith("train") else "test"
    fault = lab.get("fault", "?") if split == "train" else "unknown"
    tone = "good" if fault == "normal" else "muted" if fault in ("?", "unknown") else "bad"
    rows.append([n, split, {"v": fault, "tone": tone}, lab.get("detail", "") if split == "train" else "",
                 r["info"].get("columns", ""), r["info"].get("tip_column_used", ""),
                 "" if end is None else f"{end:.0f}", len(r["steps"]),
                 f"error {fail[0]['error'].split()[-1]} at {float(fail[0]['t_start_s']):.0f}s" if fail else "",
                 len([k for k in r["videos"] if k.startswith("robot")]), len(r["photos"])])

ref = load_run("train_02_normal")
phases, marks = phases_from_steps(ref["steps"])
total = max(float(s["t_end_s"]) for s in ref["steps"])

set_section("setup", "Setup",
    "Environment installed and checked, every run inventoried, and the protocol's normal timeline extracted from a normal run's step log.",
    [
        {"type": "table", "columns": ["Item", "Status"], "rows": [
            ["Python", platform.python_version()], ["OpenCV", cv2.__version__], ["numpy", np.__version__],
            ["Tip-count starter (count_tips.py)", {"v": "runs, mean train error 0.20 tips", "tone": "good"}],
            ["Video", "robot camera 960×540 @ 15 fps (split into parts), iPhone 960×720 @ 15 fps"],
            ["Checkpoint photos", "1920×1080 robot camera: 00_start, 01_water, 03_dilution, 04_copy, 05_end"]]},
        {"type": "table", "columns": ["Run", "Set", "Label", "Detail", "Cols", "Tip col", "Length s", "Steps", "Robot error", "Video parts", "Photos"],
         "numeric": [4, 5, 6, 7, 9, 10], "rows": rows,
         "caption": "Only tip_miss leaves a trace in the robot's own step log. Every other run has 109 steps and finishes in about 319 s."},
        {"type": "timeline", "total": total, "phases": phases, "marks": marks},
        {"type": "text", "text": "Normal 6-column run (train_02), from steps.csv. Claret ticks are the checkpoint photos; the watcher compares the deck against the twin at each one."},
        {"type": "list", "items": [
            "Logs record the volume each command asked for, never what moved: aspirates happen at a fixed height with no liquid tracking.",
            "The tip sensor reads one value for all 8 channels, so missing_tips is invisible to it.",
            "So the camera has to do most of the work, and most faults are set up before the run starts: the 00_start photo is the first chance to catch them."]},
    ], stage=1, order=0,
    headline="Setup done. The robot's own logs only catch 1 of the 7 fault types, so the watcher leans on the cameras.",
    log="Setup: environment checked, 12 runs inventoried, normal timeline extracted.")
print("ok")
