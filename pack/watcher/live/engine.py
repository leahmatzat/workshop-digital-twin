"""The live engine: steps + camera frames in, watcher events out.

It turns the feeds into the same events extract.py makes from recorded runs, at the moment the
watcher could first have them, and feeds them to the Watcher one at a time:

  preflight    just before the 00_start photo: tip holes, deck layout, dye colour and dye level
  step_failed  as soon as the robot reports it
  after_dye    6 s after the first dye draw: share of the dye well still coloured (iPhone)
  01_water ... plate colour just before each checkpoint photo (robot stream)

Robot stream frames are warped into the photo's 1920x1080 coordinates (stream_to_photo.npy,
found with SIFT on train_02), so every region and measure from features.py applies unchanged.
The stream's latency and the iPhone's clock are both found from the three light flashes.
"""
import json, os, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import features  # noqa: E402
from features import (tip_holes, deck_layout, trough_dye_robot, iphone_align, trough_dye_iphone,  # noqa: E402
                      plate_profiles, gradient_shape, well_grid, learn_dye_axis, PACK)
from watcher import Watcher, decide, FAULTS, WARN, ALARM  # noqa: E402

STREAM_COLOUR_CAP = "colour amounts from the robot stream are too coarse (normal runs spread widely)"
STREAM_TO_PHOTO = np.load(os.path.join(HERE, "stream_to_photo.npy"))
REF_START = None
DECK_CLEAR = 0.80          # deck-layout correlation a frame needs to count as an unobstructed view
CHECKPOINTS = {"01_water": "01_water", "03_dilution": "03_dilution", "04_copy": "04_copy", "05_end": "05_end"}


def ref_start():
    global REF_START
    if REF_START is None:
        REF_START = np.mean([cv2.imread(os.path.join(PACK, "runs", r, "photos", "00_start.jpg")).astype(np.float32)
                             for r in ("train_01_normal_12col", "train_02_normal", "train_03_normal", "train_04_normal")],
                            0).astype(np.uint8)
    return REF_START


def to_photo(frame):
    """A robot stream frame (any size) in photo coordinates."""
    if frame.shape[1] == 1920:
        return frame
    if frame.shape[1] != 960:
        frame = cv2.resize(frame, (960, 540))
    return cv2.warpPerspective(frame, STREAM_TO_PHOTO, (1920, 1080), flags=cv2.INTER_LINEAR)


def clear_score(photo_frame):
    d = deck_layout(photo_frame, ref_start())
    return min(d["D1"], d["D3"])


def best_view(frames, k=3):
    """The clearest deck view among (t, frame): median of the k frames that look most like the bare
    deck (the arm or a hand over the plates lowers the score). None if nothing is clear."""
    if not frames:
        return None, None, None                       # no frames at all: the stream was down
    scored = []
    for t, f in frames:
        p = to_photo(f)
        scored.append((clear_score(p), t, p))
    best = max(s[0] for s in scored)
    scored = [s for s in scored if s[0] >= DECK_CLEAR]
    if not scored:
        return None, None, best
    top = sorted(scored, key=lambda s: -s[0])[:k]
    return np.median(np.stack([s[2] for s in top]), 0).astype(np.uint8), float(np.mean([s[1] for s in top])), top[0][0]


def match_flashes(onsets, offs, lag_range=(-1e9, 1e9), tol=0.35):
    """Offset that best lines up dark-frame onsets with the robot's lights-off times."""
    best = None
    for o in onsets[:1]:
        for t in offs:
            lag = o - t
            if not lag_range[0] <= lag <= lag_range[1]:
                continue
            n = sum(any(abs((oo - lag) - tt) < tol for tt in offs) for oo in onsets)
            if best is None or n > best[0]:
                best = (n, lag)
    return None if best is None else best[1]


def dark_onsets(frames, thresh=45):
    out, prev = [], False
    for t, f in frames:
        dark = f[::8, ::8].mean() < thresh
        if dark and not prev:
            out.append(t)
        prev = dark
    return out


class Engine:
    """Drive with step() calls (one per completed robot step) and tick(now) as run time passes."""

    def __init__(self, reference_runs, robot=None, iphone=None, columns=6, tip_column=None, name="live",
                 on_event=None, on_alarm=None, status_path=None, photos=None, photo_reference=None):
        """photos: optional callable(step) -> 1920x1080 checkpoint photo or None (the robot's own
        captureImage, e.g. from the HTTP API). With photo_reference (the photo-path features), plate
        checks use the photos and are judged against photos; otherwise they use the stream and their
        colour-amount evidence is capped at Watch."""
        self.robot, self.iphone, self.photos = robot, iphone, photos
        self.run = {"run": name, "label": {}, "columns": columns, "tip_column": tip_column, "events": []}
        ref = list(reference_runs)
        if photos is not None and photo_reference is not None:
            # plate checkpoints from the photo path, everything else from the stream path
            byrun = {m["run"]: m for m in photo_reference}
            ref = [dict(m, events=[e for e in m["events"] if e["kind"] in ("preflight", "after_dye", "step_failed")]
                        + [e for e in byrun.get(m["run"], {"events": []})["events"] if e["kind"] in CHECKPOINTS])
                   for m in ref]
        self.use_photos = photos is not None and photo_reference is not None
        self.photo_start = None
        self.watcher = Watcher(self.run, ref + [self.run])
        if not self.use_photos:
            for fam in ("colour_deficit", "one_row"):
                self.watcher.capped[fam] = STREAM_COLOUR_CAP
        self.steps, self.pending, self.events = [], [], []
        self.t_flash, self.offs, self.t_sync, self.start_frame, self.pre = None, [], None, None, None
        self.on_event, self.on_alarm, self.status_path = on_event, on_alarm, status_path
        self.alarmed, self.notes, self.now = None, [], 0.0
        self.tip_frame = None

    # ---------------- inputs ----------------
    def step(self, s):
        self.steps.append(s)
        t0, t1 = float(s["t_start_s"]), float(s["t_end_s"])
        cmd, msg = s["command"], s.get("message", "") or ""
        self.tick(t0)
        if cmd == "setRailLights":
            self.offs.append(t0)
        if s.get("status") == "failed":
            self.emit({"t": t0, "kind": "step_failed", "command": cmd, "error": s.get("error", "")})
        if cmd == "comment" and msg.startswith("SYNC"):
            self.t_sync = t1
            self.sync_cameras()
        if cmd == "captureImage":
            ph = msg.replace("_done", "")
            if ph == "00_start":
                self.preflight(t0, t1)
                if self.use_photos:
                    self.photo_start = self.photos(s)
            elif ph in CHECKPOINTS:
                self.plate(ph, t0, t1, s)
        if cmd == "pickUpTip":
            self.started(s, t1)          # reported on completion: the tip check counts from then
        if cmd == "aspirate" and s.get("labware") == "Dye and water" and s.get("well") == "A1" and not any(p[1] == "after_dye" for p in self.pending) \
                and not any(e["kind"] == "after_dye" for e in self.events):
            self.pending.append((t1 + 6.0, "after_dye"))
        self.tick(t1)

    def started(self, s, t=None):
        """A step that has started (the motion log and the HTTP API show these). If the tip column
        was not given up front, check the holes of the column the robot is going to, on the deck
        view saved before it moved."""
        if s["command"] != "pickUpTip" or self.run["tip_column"] or self.start_frame is None or not s.get("well"):
            return
        t = float(s["t_start_s"]) if t is None else t
        col = int(s["well"][1:])
        self.run["tip_column"] = col
        self._tips_only({"t": round(t, 2), "tip_holes": tip_holes(self.start_frame, col)})

    def tick(self, now):
        self.now = max(self.now, now)
        for p in sorted(self.pending):
            if p[0] <= self.now:
                self.pending.remove(p)
                if p[1] == "after_dye":
                    self.after_dye(p[0])
        self.write_status()

    # ---------------- sync ----------------
    def sync_cameras(self):
        """Line each camera up with the step clock using the flashes (lights-off = setRailLights at even index)."""
        offs = self.offs[0::2] or self.offs
        if not offs:
            return
        for cam, src in (("robot", self.robot), ("iphone", self.iphone)):
            if src is None:
                continue
            if hasattr(src, "raw_between"):                       # live: wall-clock frames
                frames = src.raw_between(time.time() - 30, time.time())
                lag = match_flashes(dark_onsets(frames), offs)
                if lag is not None:
                    src.offset, src.latency = lag, 0.0
                    self.notes.append(f"{cam} synced to the flashes")
                else:
                    self.notes.append(f"{cam}: flashes not seen, sync unknown")
            else:                                                 # replay: file time vs run time
                lo, hi = min(offs) - 4.0, max(offs) + 10.0
                lag = match_flashes(dark_onsets(src.file_frames(lo, hi)), offs, lag_range=(-4.0, 8.0))
                if lag is not None:
                    src.latency = lag
                    self.notes.append(f"{cam} lag {lag:+.1f} s (from the flashes)")
                else:
                    self.notes.append(f"{cam}: flashes not seen, using the file offsets")

    # ---------------- triggers ----------------
    def robot_view(self, t_from, t_to, after=None):
        """Clearest deck view in [t_from, t_to]; if the stream was down then, try `after` (a window just
        after the photo, while the deck is still as photographed)."""
        if self.robot is None:
            return None, None, None
        view = best_view(self.robot.frames_between(t_from, t_to))
        if view[0] is None and after is not None:
            later = best_view(self.robot.frames_between(*after))
            if later[0] is not None or view[2] is None:
                return later
        return view

    @staticmethod
    def why(score):
        return "robot stream had no frames" if score is None else f"arm or hand over the deck (best deck match {score:.2f})"

    def preflight(self, t0, t1):
        view, tv, score = self.robot_view(max(t0 - 3.0, (self.t_sync or t0) - 0.5), t0 - 0.1, after=(t1 + 0.3, t1 + 2.0))
        if view is None:
            self.notes.append(f"pre-flight: no clear robot view: {self.why(score)}")
            return
        self.start_frame = view
        learn_dye_axis(view, "robot")
        ev = {"t": round(t0 if tv < t0 else t1 + 2.0, 2), "kind": "preflight", "layout": deck_layout(view, ref_start()),
              "trough_dye_robot": None, "view_t": tv, "view_score": score}
        col = self.run["tip_column"]
        ev["tip_holes"] = tip_holes(view, col) if col else None
        iph = None
        if self.iphone is not None and self.t_sync is not None:
            f = self.iphone.frame_at(self.t_sync + 1.0)
            if f is not None:
                iph, shift = iphone_align(f)
                learn_dye_axis(iph, "iphone")
                ev["iphone_shift"] = [float(shift[0]), float(shift[1])]
        (ax_r, ang_r, same_r) = features.snap_dye_axis("robot")
        ev["trough_dye_robot"] = trough_dye_robot(view)
        if iph is not None:
            (ax_i, ang_i, same_i) = features.snap_dye_axis("iphone")
            ev["trough_dye_iphone"] = trough_dye_iphone(iph)
        else:
            ang_i, same_i = 0.0, True
        ev["dye_hue_angle"], ev["dye_same_colour"] = float(max(ang_r, ang_i)), bool(same_r and same_i)
        self.pre = ev
        self.emit(ev)

    def after_dye(self, t):
        if self.iphone is None or self.pre is None or "trough_dye_iphone" not in self.pre:
            return
        f = self.iphone.frame_at(t)
        if f is None:
            self.notes.append("after-dye: no iPhone frame")
            return
        after = trough_dye_iphone(iphone_align(f)[0])
        self.emit({"t": round(t, 2), "kind": "after_dye", "trough_dye_iphone": after,
                   "dye_left_ratio": after["mean"] / max(self.pre["trough_dye_iphone"]["mean"], 1e-3)})

    def plate(self, ph, t0, t1, step=None):
        if self.use_photos:
            photo = self.photos(step) if step is not None else None
            if photo is None or self.photo_start is None:
                self.notes.append(f"{ph}: robot photo not available; check skipped")
                return
            view, start, score, t_ev = photo, self.photo_start, 1.0, t1   # the photo exists once the step ends
        else:
            if self.start_frame is None:
                return
            view, tv, score = self.robot_view(t0 - 3.0, t0 - 0.1, after=(t1 + 0.3, t1 + 2.5))
            if view is None:
                self.notes.append(f"{ph}: check skipped, {self.why(score)}")
                return
            start, t_ev = self.start_frame, (t0 if tv is None or tv < t0 else t1 + 2.5)
        p = plate_profiles(view, start)
        ev = {"t": round(t_ev, 2), "kind": ph, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in p.items()}}
        ev["D1_grad"] = gradient_shape(p["D1_cols"]); ev["D3_grad"] = gradient_shape(p["D3_cols"])
        ev["D3_grid"] = well_grid(view, start).ravel().tolist()
        ev["view_score"] = score
        self.emit(ev)

    def _tips_only(self, ev):
        w = self.watcher
        old_log = len(w.log)
        holes = ev["tip_holes"]
        fake = {"t": ev["t"], "kind": "preflight", "tip_holes": holes, "dye_same_colour": w.same_colour,
                "dye_hue_angle": w.hue_angle}
        # run only the tip part of the pre-flight check
        saved = w.z
        w.z = lambda ck, f: None
        try:
            w.on_preflight(fake)
        finally:
            w.z = saved
        self.events.append(dict(fake, kind="tip_holes"))
        w.timeline.append((ev["t"], "tip_holes", {f: round(w.P(f), 3) for f in FAULTS}))
        self.check_alarm(ev["t"])

    # ---------------- outputs ----------------
    def emit(self, ev):
        ev = {k: v for k, v in ev.items() if v is not None}
        self.events.append(ev)
        self.run["events"].append(ev)
        self.watcher.feed(ev)
        if self.on_event:
            self.on_event(self, ev)
        self.check_alarm(ev["t"])

    def check_alarm(self, t):
        ps = {f: self.watcher.P(f) for f in FAULTS}
        top = max(ps, key=ps.get)
        if self.alarmed is None and ps[top] >= ALARM:
            self.alarmed = {"t": t, "fault": top, "P": ps[top], "detail": self.watcher.detail.get(top, ""),
                            "action": decide(top, t)}
            if self.on_alarm:
                self.on_alarm(self, self.alarmed)
        self.write_status()

    def state(self):
        ps = {f: round(self.watcher.P(f), 3) for f in FAULTS}
        top = max(ps, key=ps.get)
        tier = "alarm" if ps[top] >= ALARM else "warn" if ps[top] >= WARN else "watch"
        return {"run": self.run["run"], "now_s": round(self.now, 1), "certainty": ps, "top_fault": top, "tier": tier,
                "alarm": self.alarmed, "detail": self.watcher.detail.get(top, ""),
                "evidence": [list(x) for x in self.watcher.log[-12:]], "notes": self.notes[-8:],
                "events": [e["kind"] for e in self.events]}

    def result(self):
        r = self.watcher.result()
        r["action"] = decide(r["fault"], r["alarm_s"])
        return r

    def write_status(self):
        if self.status_path:
            tmp = self.status_path + ".tmp"
            json.dump(self.state(), open(tmp, "w"), indent=1, default=float)
            os.replace(tmp, self.status_path)
