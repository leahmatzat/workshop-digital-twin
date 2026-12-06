"""Live inputs for the watcher.

Step sources turn whatever log comes through into step dicts shaped like a row of steps.csv
(step, t_start_s, t_end_s, command, labware, well, volume_ul, message, status, error), with t in
seconds after the run started. Each has poll() -> list of steps completed since the last call.

  HttpSteps  the robot's own HTTP API (port 31950): the best source, and the only one that can pause
  CsvSteps   a steps.csv that grows as the run goes (or a finished one, for replay)
  LogSteps   the raw motion log (robot_moves.log / journalctl): no well names for comments, so the
             sync comment and photo names are inferred from the protocol's order

Frame sources hold recent frames with their run time; frame_at(t) and frames_between(t0, t1).

  StreamFrames  any cv2.VideoCapture source (URL, device index), read on a background thread
  FileFrames    recorded mp4 parts with their run-time offsets (replay)
"""
import csv, json, os, re, threading, time, urllib.request
from collections import deque
from datetime import datetime

import cv2, numpy as np

PHOTO_ORDER = ["00_start", "01_water_done", "03_dilution_done", "04_copy_done", "05_end"]


# ---------------------------------------------------------------- step sources

class CsvSteps:
    """Tail a steps.csv. With `upto` (a run-time clock function) it releases only steps that have
    finished by then, which is how a recorded run is replayed without reading ahead."""

    def __init__(self, path, upto=None):
        self.path, self.upto, self.seen = path, upto, 0

    def poll(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            rows = list(csv.DictReader(f))
        out = []
        for r in rows[self.seen:]:
            if not r.get("t_end_s"):
                break                                   # still running
            if self.upto is not None and float(r["t_end_s"]) > self.upto():
                break
            out.append(r)
        self.seen += len(out)
        return out


_LOG_TIME = re.compile(r"^(\w{3} \d{2} \d{2}:\d{2}:\d{2}\.\d+)")
_LOG_CMD = re.compile(r"command\.([A-Z_]+):\s?(.*)$")
_LOC = re.compile(r"labware=([A-H]\d+) of (.+?) on slot")
_TIP_LOC = re.compile(r"location: ([A-H]\d+) of (.+?) on slot")
_VOL = re.compile(r"volume: ([\d.]+)")
LOG_COMMANDS = {"PICK_UP_TIP": "pickUpTip", "ASPIRATE": "aspirate", "DISPENSE": "dispense", "BLOW_OUT": "blowout",
                "DROP_TIP": "dropTip", "RETURN_TIP": "dropTip", "CAPTURE_IMAGE": "captureImage",
                "COMMENT": "comment", "DELAY": "waitForDuration"}   # MIX is announced, then logged as aspirate/dispense


class LogSteps:
    """Parse the robot's motion log as it grows. A step ends when the next one starts. The run
    starts at 'StatusBarState.RUNNING'; 'ERROR_RECOVERY' fails the step in progress."""

    def __init__(self, path, upto=None, year=None):
        self.path, self.upto = path, upto
        self.year = year or datetime.now().year
        self.pos, self.t0, self.open, self.n = 0, None, None, 0
        self.delays, self.photos, self.synced = 0, 0, False
        self.ready = deque()

    def _t(self, line):
        m = _LOG_TIME.match(line)
        if not m:
            return None
        return datetime.strptime(f"{self.year} {m.group(1)}", "%Y %b %d %H:%M:%S.%f").timestamp()

    def _close(self, t_end, status="succeeded", error=""):
        if self.open:
            s = self.open
            s["t_end_s"], s["status"], s["error"] = round(t_end - self.t0, 3), status, error
            self.ready.append(s)
            self.open = None

    def _start(self, t, command, labware="", well="", volume="", message=""):
        self.open = {"step": self.n, "t_start_s": round(t - self.t0, 3), "t_end_s": None, "command": command,
                     "labware": labware, "well": well, "volume_ul": volume, "message": message, "status": "running", "error": ""}
        self.n += 1

    def feed_line(self, line):
        t = self._t(line)
        if t is None:
            return
        if "StatusBarState.RUNNING" in line and self.t0 is None:
            self.t0 = t
            return
        if self.t0 is None:
            return
        if "ERROR_RECOVERY" in line or "StatusBarState.ERROR" in line:
            cmd = (self.open or {}).get("command", "")
            self._close(t, "failed", "tipPhysicallyMissing (from motion log)" if cmd == "pickUpTip" else "error (from motion log)")
            return
        m = _LOG_CMD.search(line)
        if not m or m.group(1) not in LOG_COMMANDS:
            return
        kind, rest = m.group(1), m.group(2)
        self._close(t)
        command = LOG_COMMANDS[kind]
        lab = well = vol = msg = ""
        loc = _LOC.search(rest) or _TIP_LOC.search(rest)
        if loc:
            well, lab = loc.group(1), loc.group(2)
        v = _VOL.search(rest)
        if v and command in ("aspirate", "dispense"):
            vol = v.group(1)
        if command == "waitForDuration":
            self.delays += 1
            if not self.synced:   # the flashes: the lights are toggled just before each of these delays (not logged)
                self.ready.append({"step": self.n, "t_start_s": round(t - self.t0, 3), "t_end_s": round(t - self.t0, 3),
                                   "command": "setRailLights", "labware": "", "well": "", "volume_ul": "",
                                   "message": "", "status": "succeeded", "error": ""}); self.n += 1
        if command == "comment" and not self.synced and self.delays >= 3:
            msg, self.synced = "SYNC: lights flashed", True
        if command == "captureImage":
            msg = PHOTO_ORDER[min(self.photos, len(PHOTO_ORDER) - 1)]
            self.photos += 1
        self._start(t, command, lab, well, vol, msg)

    def poll(self):
        if os.path.exists(self.path):
            with open(self.path, errors="replace") as f:
                f.seek(self.pos)
                while True:
                    line = f.readline()
                    if not line or not line.endswith("\n"):
                        break
                    if self.upto is not None:
                        t = self._t(line)
                        if t is not None and self.t0 is not None and t - self.t0 > self.upto():
                            break
                    self.pos = f.tell()
                    self.feed_line(line)
        out = list(self.ready)
        self.ready.clear()
        return out

    def finish(self, t_end=None):
        """End of log: close the last step."""
        if self.open:
            self._close(self.t0 + (t_end if t_end is not None else self.open["t_start_s"] + 1))
        return self.poll()


class HttpSteps:
    """Poll the Opentrons HTTP API for the current run's commands. pause() is the only action it
    takes, and only when the engine was started with --allow-actions and the host approved it."""
    HEADERS = {"Opentrons-Version": "*", "Content-Type": "application/json"}
    MAP = {"pickUpTip": "pickUpTip", "aspirate": "aspirate", "dispense": "dispense", "blowout": "blowout",
           "dropTip": "dropTip", "captureImage": "captureImage", "comment": "comment", "waitForDuration": "waitForDuration",
           "setRailLights": "setRailLights", "home": "home", "loadLabware": "loadLabware", "loadPipette": "loadPipette"}

    def __init__(self, host, run_id=None, timeout=3):
        self.base = f"http://{host}:31950"
        self.run_id, self.timeout, self.done, self.t0, self.labware = run_id, timeout, set(), None, {}

    def _get(self, path):
        req = urllib.request.Request(self.base + path, headers=self.HEADERS)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    def _post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=self.HEADERS, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    @staticmethod
    def _ts(s):
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None

    def _attach(self):
        if self.run_id is None:
            runs = self._get("/runs").get("data", [])
            current = [r for r in runs if r.get("current")] or runs[-1:]
            if not current:
                return False
            self.run_id = current[0]["id"]
        run = self._get(f"/runs/{self.run_id}")["data"]
        self.t0 = self._ts(run.get("startedAt"))
        self.labware = {l["id"]: l.get("displayName") or l.get("loadName", "") for l in run.get("labware", [])}
        return self.t0 is not None

    def poll(self):
        if self.t0 is None and not self._attach():
            return []
        if not self.labware:
            self._attach()
        cmds = self._get(f"/runs/{self.run_id}/commands?pageLength=500&cursor=0").get("data", [])
        out = []
        for i, c in enumerate(cmds):
            if c["id"] in self.done or c.get("status") not in ("succeeded", "failed"):
                continue
            p = c.get("params", {})
            err = c.get("error") or {}
            out.append({"step": i, "t_start_s": round(self._ts(c.get("startedAt")) - self.t0, 3),
                        "t_end_s": round(self._ts(c.get("completedAt")) - self.t0, 3),
                        "command": self.MAP.get(c["commandType"], c["commandType"]),
                        "labware": self.labware.get(p.get("labwareId"), ""), "well": p.get("wellName", ""),
                        "volume_ul": p.get("volume", ""), "message": p.get("message", "") or p.get("fileName", ""),
                        "status": c["status"], "error": f"{err.get('errorType', '')} {err.get('errorCode', '')}".strip(),
                        "file_id": (c.get("result") or {}).get("fileId", "")})
            self.done.add(c["id"])
        return out

    def photo(self, step):
        """The robot's own checkpoint photo for a captureImage step, if the robot server keeps it as a
        data file (newer Flex software). None if it can't be had: the engine then uses the stream."""
        fid = (step or {}).get("file_id")
        if not fid:
            return None
        try:
            req = urllib.request.Request(f"{self.base}/dataFiles/{fid}/download", headers=self.HEADERS)
            with urllib.request.urlopen(req, timeout=10) as r:
                buf = np.frombuffer(r.read(), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            return img if img is not None and img.shape[1] == 1920 else (cv2.resize(img, (1920, 1080)) if img is not None else None)
        except Exception:
            return None

    def pause(self):
        return self._post(f"/runs/{self.run_id}/actions", {"data": {"actionType": "pause"}})


# ---------------------------------------------------------------- frame sources

class StreamFrames:
    """A live camera (URL or device). Frames are stamped with wall time on arrival; the engine
    turns that into run time once it knows when the run started and the stream's latency."""

    def __init__(self, src, keep_s=40, fps_hint=15):
        self.src = int(src) if str(src).isdigit() else src
        self.buf = deque(maxlen=int(keep_s * fps_hint))
        self.offset = None          # run time = wall time - offset (set by the engine)
        self.latency = 0.0          # how late frames show events (from the flashes)
        self.alive = True
        self.cap = cv2.VideoCapture(self.src)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            self.buf.append((time.time(), f))

    def size(self):
        return None if not self.buf else self.buf[-1][1].shape[1::-1]

    def _items(self):
        if self.offset is None:
            return []
        return [(w - self.offset - self.latency, f) for w, f in list(self.buf)]

    def frames_between(self, t0, t1):
        return [(t, f) for t, f in self._items() if t0 <= t <= t1]

    def frame_at(self, t, tol=0.5):
        items = self._items()
        if not items:
            return None
        t_best, f = min(items, key=lambda x: abs(x[0] - t))
        return f if abs(t_best - t) <= tol else None

    def raw_between(self, w0, w1):
        return [(w, f) for w, f in list(self.buf) if w0 <= w <= w1]

    def stop(self):
        self.alive = False


class FileFrames:
    """Recorded video parts: [(path, starts_at_s)], read on demand (no look-ahead: the engine only
    asks for times it has already reached)."""

    def __init__(self, parts, latency=0.0):
        self.parts = []
        for path, start in parts:
            cap = cv2.VideoCapture(path)
            fps, n = cap.get(cv2.CAP_PROP_FPS) or 15, cap.get(cv2.CAP_PROP_FRAME_COUNT)
            self.parts.append((cap, float(start), fps, n / fps))
        self.latency = latency

    def frame_at(self, t, tol=None):
        tv = t + self.latency
        for cap, start, fps, dur in self.parts:
            if start <= tv < start + dur - 1.0 / fps:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((tv - start) * fps)))
                ok, f = cap.read()
                return f if ok else None
        return None

    def frames_between(self, t0, t1, step=1 / 5):
        out = []
        for t in np.arange(t0, t1 + 1e-6, step):
            f = self.frame_at(float(t))
            if f is not None:
                out.append((float(t), f))
        return out

    def file_frames(self, t0, t1):
        """Every frame between file times t0 and t1 (no latency applied), for finding the flashes."""
        out = []
        for cap, start, fps, dur in self.parts:
            lo, hi = max(t0, start), min(t1, start + dur)
            if lo >= hi:
                continue
            i = int((lo - start) * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            while i < (hi - start) * fps:
                ok, f = cap.read()
                if not ok:
                    break
                out.append((start + i / fps, f))
                i += 1
        return out

    def first_dark(self, t_from, t_to, thresh=45):
        """Video time of the first lights-off frame (the sync flash), in file time."""
        for cap, start, fps, dur in self.parts:
            lo, hi = max(t_from, start), min(t_to, start + dur)
            if lo >= hi:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((lo - start) * fps))
            i = int((lo - start) * fps)
            while i < (hi - start) * fps:
                ok, f = cap.read()
                if not ok:
                    break
                if f[::8, ::8].mean() < thresh:
                    return start + i / fps
                i += 1
        return None
