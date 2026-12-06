"""The twin's plan: turn a step log into protocol phases and checkpoint times."""


def phase_of(step):
    """Which protocol phase a steps.csv row belongs to."""
    c, lw, w = step["command"], step["labware"], step["well"]
    if c in ("home", "loadLabware", "loadPipette", "setRailLights", "waitForDuration", "comment") and not lw:
        return None
    if c == "captureImage":
        return None
    if c == "pickUpTip":
        return "tip pick-up"
    if c in ("returnTip", "dropTip", "dropTipInPlace"):
        return "return tip"
    if lw == "Dye and water" and w == "A1" and c == "aspirate":
        return "dye"
    if lw == "Dye and water" and w in ("A2", "A3"):
        return "water"
    if lw == "Dilution plate" and c == "dispense" and step.get("volume_ul") == "200.0" and not _seen.get("dye"):
        return "water"
    if lw == "Copy plate" or (lw == "Dilution plate" and step.get("volume_ul") == "100.0"):
        return "copy"
    if lw == "Dye and water" and w == "A12":
        return "carry"
    if lw == "Dilution plate":
        return "carry" if _seen.get("dye_done") else "dye"
    return None


_seen = {}


def phases_from_steps(steps):
    """[{name, t0, t1}] for each protocol phase, and [{name, t}] for each photo checkpoint."""
    _seen.clear()
    out, marks = [], []
    for s in steps:
        if s["command"] == "captureImage":
            marks.append({"name": s["message"].replace("_done", ""), "t": float(s["t_start_s"])})
            continue
        p = phase_of(s)
        if p == "dye":
            _seen["dye"] = True
            if s["command"] == "dispense" and s["labware"] == "Dilution plate" and s["well"] == "A1" and s["volume_ul"] == "400.0":
                _seen["dye_done"] = True
        if p is None or s["status"] != "succeeded":
            continue
        t0, t1 = float(s["t_start_s"]), float(s["t_end_s"])
        if out and out[-1]["name"] == p:
            out[-1]["t1"] = t1
        else:
            out.append({"name": p, "t0": t0, "t1": t1})
    return out, marks


def phase_at(phases, t):
    for p in phases:
        if p["t0"] <= t <= p["t1"]:
            return p["name"]
    before = [p for p in phases if p["t1"] < t]
    return ("after " + before[-1]["name"]) if before else "pre-flight"
