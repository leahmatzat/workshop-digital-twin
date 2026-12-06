"""Watch a run live, or replay a recorded run through exactly the same live path.

Live round (pick one step source; cameras are any OpenCV source: URL, RTSP, or device number):
  python3 live_watch.py --robot-host 10.0.0.12 --robot-stream http://10.0.0.12:8080/stream.mjpg --iphone 1
  python3 live_watch.py --log robot_moves.log --robot-stream URL --iphone URL --tip-column 4
  python3 live_watch.py --steps-csv steps.csv --robot-stream URL --iphone URL

Replay a recorded run through the live path (no look-ahead; --log uses the motion log for steps):
  python3 live_watch.py --replay test_A [--log]

Build the stream reference (all train runs replayed through the live path), then check that the
live path makes the same calls as the photo path:
  python3 live_watch.py --build-reference

Robot actions are off unless --allow-actions is given; even then the host must type y for each.
Only pause is sent to the robot (POST /runs/{id}/actions). retry / skip / call_human are shown
to the host as the recommendation.
"""
import argparse, json, os, sys, time
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features  # noqa: E402
from features import load_run, PACK  # noqa: E402
from live.sources import CsvSteps, LogSteps, HttpSteps, StreamFrames, FileFrames  # noqa: E402
from live.engine import Engine  # noqa: E402

REPORT = os.path.join(PACK, "report")
STREAM_REF = os.path.join(REPORT, "features_stream.json")
PHOTO_REF = os.path.join(REPORT, "features.json")
LABELLED = ["train_01_normal_12col", "train_02_normal", "train_03_normal", "train_04_normal",
            "train_05_tip_miss", "train_06_missing_tips", "train_07_low_water"]
TESTS = ["test_A", "test_B", "test_C", "test_D"]


def load_reference(path=None):
    path = path or (STREAM_REF if os.path.exists(STREAM_REF) else PHOTO_REF)
    ref_axes = os.path.join(REPORT, "reference_dye.json")
    if os.path.exists(ref_axes):
        features.REF_AXIS.update({k: __import__("numpy").array(v) for k, v in json.load(open(ref_axes)).items()})
    return json.load(open(path)), path


def say(engine, ev):
    st = engine.state()
    top = st["top_fault"]
    print(f"  t {ev['t']:6.1f}s  {ev['kind']:11} -> {top} {st['certainty'][top]:.2f} ({st['tier']})", flush=True)


def make_alarm_handler(steps_src, allow_actions):
    def on_alarm(engine, a):
        print(f"\n*** ALARM t {a['t']:.1f}s: {a['fault']} {a['detail']} (certainty {a['P']:.2f}) -> recommended action: {a['action'].upper()}", flush=True)
        for row in engine.watcher.log[-4:]:
            print("    evidence:", row[4])
        if a["action"] == "pause" and allow_actions and isinstance(steps_src, HttpSteps):
            ans = input("    Pause the robot now? [y/N] ").strip().lower()
            if ans == "y":
                steps_src.pause()
                print("    pause sent", flush=True)
            else:
                print("    not sent", flush=True)
        elif a["action"] != "none":
            print(f"    (dry run: tell the host to {a['action']})", flush=True)
    return on_alarm


# ---------------------------------------------------------------- replay

def replay(name, reference, use_log=False, quiet=False, status_path=None, photos=False):
    """A recorded run, fed step by step through the live engine (cameras read from the mp4s)."""
    r = load_run(name)
    info = r["info"]
    d = os.path.join(PACK, "runs", name)
    robot = FileFrames([(os.path.join(d, p["file"]), p["starts_at_s"]) for p in info.get("robot_video_parts", [])])
    iphone = FileFrames([(r["videos"]["iphone"], info["iphone_video_starts_at_s"])]) if "iphone" in r["videos"] else None
    ref = [m for m in reference if m["run"] != name]        # never judge a run against itself
    eng = Engine(ref, robot=robot, iphone=iphone, columns=info.get("columns", 6),
                 tip_column=None if use_log else info.get("tip_column_used"), name=name,
                 on_event=None if quiet else say, on_alarm=None if quiet else make_alarm_handler(None, False),
                 status_path=status_path,
                 photos=(lambda s: cv2.imread(r["photos"][s["message"].replace("_done", "")])
                         if s and s["message"].replace("_done", "") in r["photos"] else None) if photos else None,
                 photo_reference=json.load(open(PHOTO_REF)) if photos else None)
    if use_log:
        src = LogSteps(os.path.join(d, "robot_moves.log"), year=2025)
        steps = src.poll() + src.finish()
    else:
        steps = CsvSteps(os.path.join(d, "steps.csv")).poll()
    for s in steps:
        if use_log and s["command"] == "pickUpTip":
            eng.started(s)                                   # the log shows the pick-up as it starts
        eng.step(s)
    eng.tick(eng.now + 10)
    return eng


def build_reference():
    """Replay every run through the live path, with the photo-path reference, and keep the live
    events as the stream reference (so live z-scores compare stream with stream)."""
    photo, _ = load_reference(PHOTO_REF)
    out = []
    for n in LABELLED + TESTS:
        eng = replay(n, photo, quiet=True)
        m = {"run": n, "label": load_run(n)["info"].get("label", {}), "columns": eng.run["columns"],
             "tip_column": eng.run["tip_column"], "events": eng.events}
        out.append(m)
        print(f"{n:24} events {[e['kind'] for e in eng.events]}  notes {eng.notes}")
    json.dump(out, open(STREAM_REF, "w"), indent=1, default=float)
    print("wrote", STREAM_REF)


# ---------------------------------------------------------------- live

def live(args):
    reference, ref_path = load_reference(args.reference)
    print(f"reference: {os.path.relpath(ref_path, PACK)} ({len(reference)} runs)")
    if args.robot_host:
        steps_src = HttpSteps(args.robot_host, args.run_id)
    elif args.log:
        steps_src = LogSteps(args.log)
    elif args.steps_csv:
        steps_src = CsvSteps(args.steps_csv)
    else:
        sys.exit("need a step source: --robot-host, --log or --steps-csv")
    robot = StreamFrames(args.robot_stream) if args.robot_stream else None
    iphone = StreamFrames(args.iphone) if args.iphone else None
    status = os.path.join(REPORT, "live_status.json")
    use_photos = isinstance(steps_src, HttpSteps) and not args.no_photos
    eng = Engine(reference, robot=robot, iphone=iphone, columns=args.columns, tip_column=args.tip_column,
                 on_event=say, on_alarm=make_alarm_handler(steps_src, args.allow_actions), status_path=status,
                 photos=steps_src.photo if use_photos else None,
                 photo_reference=json.load(open(PHOTO_REF)) if use_photos else None)
    print("plate checks: " + ("robot photos via the HTTP API (a checkpoint whose photo cannot be fetched is skipped)"
                              if use_photos else "robot stream (colour-amount evidence capped at Watch)"))
    time.sleep(2)
    for cam, src in (("robot stream", robot), ("iPhone", iphone)):
        if src is not None:
            size = src.size()
            want = {"robot stream": (960, 540), "iPhone": (960, 720)}[cam]
            print(f"{cam}: {'no frames yet' if size is None else f'{size[0]}x{size[1]}'}"
                  + ("" if size in (None, want) else f"  (recordings were {want[0]}x{want[1]}: frames are resized)"))
    print(f"watching; status in {os.path.relpath(status, PACK)}. Ctrl-C to stop.")
    last_wall, last_t = None, 0.0
    try:
        while True:
            try:
                new = steps_src.poll()
            except Exception as e:          # robot unreachable for a moment: keep going
                new = []
                eng.notes.append(f"step source: {e}")
            for s in new:
                eng.step(s)
                last_wall, last_t = time.time(), float(s["t_end_s"])
            op = getattr(steps_src, "open", None)
            if op:
                eng.started(op)
            if robot is not None and robot.offset is not None:
                now = time.time() - robot.offset
            elif last_wall is not None:
                now = last_t + (time.time() - last_wall)
            else:
                now = 0.0
            eng.tick(now)
            if new and any(s.get("message", "").startswith("RUN COMPLETE") for s in new):
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    r = eng.result()
    print(f"\nrun,fault,detail,alarm_s,action\nlive,{r['fault']},{r['detail']},{'' if r['alarm_s'] is None else round(r['alarm_s'], 1)},{r['action']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay"); ap.add_argument("--build-reference", action="store_true")
    ap.add_argument("--robot-host"); ap.add_argument("--run-id")
    ap.add_argument("--log"); ap.add_argument("--steps-csv")
    ap.add_argument("--robot-stream"); ap.add_argument("--iphone")
    ap.add_argument("--columns", type=int, default=6); ap.add_argument("--tip-column", type=int)
    ap.add_argument("--reference"); ap.add_argument("--allow-actions", action="store_true")
    ap.add_argument("--photos", action="store_true", help="replay: use the run's checkpoint photos for plate checks")
    ap.add_argument("--no-photos", action="store_true", help="live: don't fetch the robot's photos, use the stream")
    a = ap.parse_args()
    if a.build_reference:
        build_reference()
    elif a.replay:
        reference, _ = load_reference(a.reference)
        eng = replay(a.replay, reference, use_log=bool(a.log), photos=a.photos)
        r = eng.result()
        print("notes:", eng.notes)
        print(f"{a.replay}: {r['fault']} '{r['detail']}' tier {r['tier']} P {r['top_P']:.2f} alarm {r['alarm_s']} action {r['action']}")
    else:
        live(a)


if __name__ == "__main__":
    main()
