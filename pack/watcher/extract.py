"""Measure every run once and cache the numbers (report/features.json).

Each measurement is tagged with the run time at which the watcher could first have it, so the
watcher can replay them in order without ever looking ahead.
"""
import json, os, sys
import cv2, numpy as np
from features import (PACK, load_run, tip_holes, deck_layout, trough_dye_robot, iphone_sync, iphone_frame,
                      iphone_align, trough_dye_iphone, plate_profiles, gradient_shape, well_grid, learn_dye_axis)
import features
sys.path.insert(0, os.path.join(PACK, "starter"))
from common import run_names  # noqa: E402

OUT = os.path.join(PACK, "report", "features.json")
# normal deck: the average start photo of the normal runs
REF_START = np.mean([cv2.imread(os.path.join(PACK, "runs", r, "photos", "00_start.jpg")).astype(np.float32)
                     for r in ("train_01_normal_12col", "train_02_normal", "train_03_normal", "train_04_normal")], 0).astype(np.uint8)


def step_time(run, pred):
    s = next((s for s in run["steps"] if pred(s)), None)
    return None if s is None else float(s["t_end_s"])


def measure(name):
    r = load_run(name)
    m = {"run": name, "label": r["info"].get("label", {}), "columns": r["info"].get("columns"),
         "tip_column": r["info"].get("tip_column_used"), "events": []}
    if not r["steps"]:  # photo-only example (train_08): deck check only
        start = cv2.imread(r["photos"]["robot_camera"])
        learn_dye_axis(start, "robot")
        m["events"].append({"t": 7.0, "kind": "preflight", "layout": deck_layout(start, REF_START),
                            "trough_dye_robot": trough_dye_robot(start)})
        return m
    photos = {k: cv2.imread(p) for k, p in r["photos"].items()}
    start = photos["00_start"]
    t_photo = {s["message"].replace("_done", ""): float(s["t_end_s"]) for s in r["steps"] if s["command"] == "captureImage"}
    t_sync = step_time(r, lambda s: s["message"].startswith("SYNC")) or 7.0

    # pre-flight: robot photo at 00_start + iPhone frame just after the flashes.
    # The dye's colour is learned here, from the dye well against the clear wells beside it.
    sync = iphone_sync(r)
    iph, shift = iphone_align(iphone_frame(r, t_sync + 1.0, sync))
    learn_dye_axis(start, "robot"); learn_dye_axis(iph, "iphone")
    (ax_robot, ang_r, same_r), (ax_iph, ang_i, same_i) = features.snap_dye_axis("robot"), features.snap_dye_axis("iphone")
    pre = {"t": t_photo.get("00_start", t_sync + 3), "kind": "preflight",
           "tip_holes": tip_holes(start, m["tip_column"]) if m["tip_column"] and m["tip_column"] <= 12 else None,
           "layout": deck_layout(start, REF_START), "trough_dye_robot": trough_dye_robot(start),
           "trough_dye_iphone": trough_dye_iphone(iph), "iphone_shift": shift[:2], "iphone_t": t_sync + 1.0,
           "dye_axis_robot": ax_robot.tolist(), "dye_axis_iphone": ax_iph.tolist(),
           "dye_hue_angle": max(ang_r, ang_i), "dye_same_colour": bool(same_r and same_i)}
    m["events"].append(pre)

    # robot's own step log: failures are hard facts
    for s in r["steps"]:
        if s["status"] == "failed":
            m["events"].append({"t": float(s["t_start_s"]), "kind": "step_failed", "command": s["command"], "error": s["error"]})

    # iPhone dye-well level after the dye aspirate (should drop by 8 x 400 uL)
    t_dye = step_time(r, lambda s: s["command"] == "aspirate" and s["well"] == "A1" and s["labware"] == "Dye and water")
    if t_dye:
        f, _ = iphone_align(iphone_frame(r, t_dye + 6, sync))    # reading is stable 4-6 s after the draw ends
        after = trough_dye_iphone(f)
        m["events"].append({"t": t_dye + 6, "kind": "after_dye", "trough_dye_iphone": after,
                            # share of the dye-well colour still there after 8 x 400 uL were drawn: steady in normal runs
                            "dye_left_ratio": after["mean"] / max(pre["trough_dye_iphone"]["mean"], 1e-3)})

    # later checkpoints: plate profiles vs the start
    for ph in ("01_water", "03_dilution", "04_copy", "05_end"):
        if ph in photos and ph in t_photo:
            p = plate_profiles(photos[ph], start)
            ev = {"t": t_photo[ph], "kind": ph, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in p.items()}}
            ev["D1_grad"] = gradient_shape(p["D1_cols"]); ev["D3_grad"] = gradient_shape(p["D3_cols"])
            ev["D3_grid"] = well_grid(photos[ph], start).ravel().tolist()
            m["events"].append(ev)
    m["events"].sort(key=lambda e: e["t"])
    return m


REF_RUNS = ("train_01_normal_12col", "train_02_normal", "train_03_normal", "train_04_normal")
REF_FILE = os.path.join(PACK, "report", "reference_dye.json")


def reference_axes():
    """Pass 1: the dye colour of the normal runs, per camera (median of their learned axes)."""
    axes = {"robot": [], "iphone": []}
    for n in REF_RUNS:
        r = load_run(n)
        start = cv2.imread(r["photos"]["00_start"])
        t_sync = step_time(r, lambda s: s["message"].startswith("SYNC")) or 7.0
        iph, _ = iphone_align(iphone_frame(r, t_sync + 1.0))
        axes["robot"].append(learn_dye_axis(start, "robot").tolist())
        axes["iphone"].append(learn_dye_axis(iph, "iphone").tolist())
    ref = {k: np.median(np.array(v), 0).tolist() for k, v in axes.items()}
    json.dump(ref, open(REF_FILE, "w"), indent=1)
    return ref


if __name__ == "__main__":
    features.REF_AXIS.update(reference_axes())
    print("reference dye axes", features.REF_AXIS)
    names = [n for n in run_names() if not n.startswith(".")]
    allm = []
    for n in names:
        allm.append(measure(n))
        print("measured", n)
    json.dump(allm, open(OUT, "w"), indent=1)
    print("wrote", OUT)
