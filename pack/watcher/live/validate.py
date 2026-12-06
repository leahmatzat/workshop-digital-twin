"""Replay every run through the live path and compare its calls with the photo path's."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live_watch import replay, load_reference, LABELLED, TESTS, STREAM_REF, PHOTO_REF, REPORT
from watcher import watch_all

def main(use_log=False, photos=False):
    stream, _ = load_reference(STREAM_REF)
    photo = {r["run"]: r for r in watch_all(json.load(open(PHOTO_REF)))}
    rows = []
    for n in LABELLED + TESTS:
        eng = replay(n, stream, use_log=use_log, quiet=True, photos=photos)
        r = eng.result()
        p = photo[n]
        rows.append({"run": n, "truth": eng.run.get("label") or "", "live_fault": r["fault"], "live_detail": r["detail"],
                     "live_tier": r["tier"], "live_P": round(r["top_P"], 2), "live_top": r["top_fault"],
                     "live_alarm_s": r["alarm_s"], "live_action": r["action"],
                     "photo_fault": p["fault"], "photo_tier": p["tier"], "photo_alarm_s": p["alarm_s"], "photo_action": p["action"],
                     "notes": eng.notes})
        print(f"{n:22} live {r['fault']:14} {r['detail']:6} {r['tier']:5} P {r['top_P']:.2f} ({r['top_fault']}) alarm {r['alarm_s']} {r['action']:10} | photo {p['fault']:14} {p['tier']:5} alarm {p['alarm_s']} {p['action']}")
    json.dump(rows, open(os.path.join(REPORT, "live_validation" + ("_log" if use_log else "") + ("_photos" if photos else "") + ".json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main(use_log="--log" in sys.argv, photos="--photos" in sys.argv)
