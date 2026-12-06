"""Live round section: the adapters, and every recorded run replayed through the live path."""
import json, os
from report import set_section
from features import PACK, load_run
from build_report import FAULT_NAMES

REPORT = os.path.join(PACK, "report")


def cell(r):
    if r["live_fault"] == "normal":
        txt = "normal" + (f" (watch: {FAULT_NAMES[r['live_top']]} {r['live_P']:.2f})" if r["live_P"] > 0.2 else "")
        return {"v": txt, "tone": "muted"}
    t = f"{FAULT_NAMES[r['live_fault']]} {r['live_detail']}".strip()
    t += f" · {r['live_alarm_s']:.0f} s · {r['live_action']}" if r["live_alarm_s"] is not None else f" · {r['live_tier']}"
    return {"v": t, "tone": "bad" if r["live_tier"] == "alarm" else "warn"}


def main():
    modes = [("", "Stream + step log"), ("_photos", "Stream + robot photos"), ("_log", "Stream + motion log")]
    data = {k: json.load(open(os.path.join(REPORT, f"live_validation{k}.json"))) for k, _ in modes}
    rows = []
    for i, base in enumerate(data[""]):
        p = base
        photo = (FAULT_NAMES[p["photo_fault"]] if p["photo_fault"] != "normal" else "normal") + \
                (f" · {p['photo_alarm_s']:.0f} s" if p["photo_alarm_s"] is not None else (f" · {p['photo_tier']}" if p["photo_fault"] != "normal" else ""))
        truth = FAULT_NAMES.get(load_run(p["run"])["info"].get("label", {}).get("fault", ""), "?")
        rows.append([p["run"], truth if p["run"].startswith("train") else "unlabelled"] +
                    [cell(data[k][i]) for k, _ in modes] + [photo])
    set_section("live", "Live round",
        "The three feeds (robot camera stream, iPhone, robot log) are turned into the same events the watcher saw in training, at the moment it could first have them. Every recorded run was replayed through this live path, step by step, with no look-ahead.",
        [{"type": "table", "columns": ["Input", "How it is read", "What it gives"], "rows": [
            ["Robot log: HTTP API (best)", "Polls /runs/{id}/commands on port 31950", "Steps with wells and volumes, failures with error codes, the checkpoint photos if the robot keeps them, and the only way to pause"],
            ["Robot log: motion log", "Parses robot_moves.log as it grows; checked against steps.csv on all 11 runs", "Same steps (82 of 85 matched; the rest are end-of-run labels). Comments are blank, so the sync comment and photo names come from the protocol's order"],
            ["Robot camera stream", "Any OpenCV source; frames warped into the photo's coordinates (match r = 0.985)", "Deck view for the pre-flight checks and the plates. It runs 2.7–4.5 s behind the log, measured from the flashes in every run"],
            ["iPhone", "Any OpenCV source, aligned to the reference view each time", "Dye-well level at the start and 6 s after the first draw"]]},
         {"type": "table", "columns": ["Run", "Truth", "Stream + step log", "Stream + robot photos", "Stream + motion log", "Photo path (training)"],
          "rows": rows,
          "caption": "Each run judged against the others only (leave-one-out). Times are alarm times in run seconds."},
         {"type": "list", "items": [
             "No false alarms in any mode. Tip miss, missing tips (with the right rows) and low dye alarm exactly as in training. Tip faults alarm 2–3 s earlier, because the stream shows the deck just before the start photo is taken.",
             "Low water depends on the robot's photos. The stream is too coarse for colour amounts: one normal run reads +13.7 z at the copy step, and the stream drops out before the end photo in 3 of 11 runs. So stream-only colour-amount evidence is capped at Watch. With the photos (fetched over the HTTP API) the live path matches training: train_07 at Warn, test_C quiet.",
             "Blue dye: the dye's colour is learned from the dye well at the start, and the low-dye check is a ratio within the run, so it works for any colour. Colour-amount checks were calibrated on pink, so with blue they stay at Watch until a normal blue run is added to the reference. Tested by replaying runs flagged as a different colour: tip and dye alarms unchanged, low water capped at Watch.",
             "When the arm or a hand covers the deck, or the stream drops out, the check is skipped and the reason is shown to the host. It is never counted as a fault.",
             "Actions are dry-run by default. With --allow-actions the host is asked before each pause; only pause is ever sent to the robot. Retry, skip and call-human are shown to the host as the recommendation."]},
         {"type": "table", "columns": ["Before the round", "Command"], "rows": [
             ["Replay a recorded run through the live path", "python3 watcher/live_watch.py --replay test_A"],
             ["Live: robot API + both cameras", "python3 watcher/live_watch.py --robot-host <robot IP> --robot-stream <stream URL> --iphone <URL or device>"],
             ["Live: motion log only", "python3 watcher/live_watch.py --log robot_moves.log --robot-stream <URL> --iphone <URL> --tip-column <n>"],
             ["Dry-connect check", "Run with the feeds before the protocol starts: it prints frame sizes against the recordings (robot 960×540, iPhone 960×720)"]]}],
        stage=8, order=7,
        headline="Live adapters built and replay-tested: same calls as training, no false alarms; low water needs the robot's photos.",
        log="Live round adapters built and validated on all recorded runs.")


if __name__ == "__main__":
    main()
