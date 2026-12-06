"""What the watcher measures. Every function takes one frame (a robot photo or video frame,
or an iPhone frame) so the same code runs on recorded runs and on the live feed.

Coordinates are in the robot camera's full-resolution photo (1920x1080). Robot video frames
(960x540) are scaled up 2x before measuring. The camera does not move between runs
(phase correlation: < 0.15 px), so fixed regions are safe.
"""
import json, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PACK, "starter"))
from common import c1_hole_centers, load_run  # noqa: E402

ROWS = "ABCDEFGH"

# ---- regions, found from where dye appears between 00_start and 05_end in the normal runs ----
D1_BOX = (785, 580, 835, 666)      # deep-well plate, dyed columns 1-6 (x = columns, y = rows)
D3_BOX = (1036, 605, 1072, 668)    # clear plate, dyed columns 1-6
TROUGH_DYE = (920, 600, 960, 656)  # trough well 1 (dye) as the robot camera sees it
D3_ROW_Y = {r: 613.6 + 6.4 * i for i, r in enumerate(ROWS)}  # row centres, from train_06's pale rows B D G
TIP_THRESHOLD = 60                 # tip-hole brightness: empty holes read ~20, filled ~110
HOLES = c1_hole_centers()

# iPhone (960x720 after alignment to train_02's frame): the trough's dye well, front view
IPH_DYE = (352, 395, 400, 495)
IPH_REF_RUN, IPH_REF_T = "train_02_normal", 9.5


# ---- dye colour: learned per run, so pink, blue or any other dye works ----
# "How much dye" = the colour change projected onto the dye's own colour direction (BGR).
# The axis is scaled to length sqrt(2), so for pink dye it reads like red minus green.
PINK_AXIS = np.array([0.0, -1.0, 1.0])
TROUGH_CLEAR = (972, 605, 1012, 655)   # trough wells next to the dye well (water / empty)
IPH_CLEAR = (505, 400, 535, 490)      # far trough wells: never drawn from, so a steady baseline
_axis = {"robot": PINK_AXIS.copy(), "iphone": PINK_AXIS.copy()}


def learn_dye_axis(frame, cam="robot"):
    """Dye colour direction = mean colour of the dye well minus the clear wells beside it.
    Call once at pre-flight; every later dye measure on that camera uses it."""
    f = (to_photo_scale(frame) if cam == "robot" else frame).astype(np.float32)
    dye_box, clear_box = (TROUGH_DYE, TROUGH_CLEAR) if cam == "robot" else (IPH_DYE, IPH_CLEAR)
    v = crop(f, dye_box).reshape(-1, 3).mean(0) - crop(f, clear_box).reshape(-1, 3).mean(0)
    v = v - v.mean()   # colour only: drop the brightness part (lighting changes it; darkness is measured on its own)
    n = np.linalg.norm(v)
    if n < 3:          # no visible dye colour: keep the previous axis
        return _axis[cam]
    _axis[cam] = v / n * np.sqrt(2)
    return _axis[cam]


REF_AXIS = {}          # the reference runs' dye colour per camera (filled by extract.py / the live engine): used to compare hues
MEASURE_AXIS = {"robot": PINK_AXIS, "iphone": PINK_AXIS}   # the axis the reference stats were measured on (red minus green)
HUE_TOLERANCE = 25.0   # degrees: within this, a run's dye counts as the same colour as the reference


def snap_dye_axis(cam="robot"):
    """Use the reference dye axis when this run's dye is the same colour (keeps runs on one scale);
    keep the run's own axis when the dye is a different colour. Returns (axis, angle, same_colour)."""
    ref = REF_AXIS.get(cam)
    if ref is None:
        return _axis[cam], 0.0, True
    ang = axis_angle(_axis[cam], ref)
    if ang <= HUE_TOLERANCE:
        _axis[cam] = np.asarray(MEASURE_AXIS[cam], float)   # same dye as the reference: measure on the reference scale
        return _axis[cam], ang, True
    return _axis[cam], ang, False


def set_dye_axis(axis, cam="robot"):
    _axis[cam] = np.asarray(axis, float)


def dye_axis(cam="robot"):
    return _axis[cam]


def axis_angle(a, b):
    """Angle in degrees between two dye colours (0 = same hue)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))


def pink(img, cam="robot"):
    """Dye signal per pixel along the learned dye axis (named pink for history: it is any dye)."""
    return img.astype(np.float32) @ _axis[cam].astype(np.float32)


def gray(img):
    return img.astype(np.float32).mean(2)


def to_photo_scale(frame):
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR) if frame.shape[1] != 1920 else frame


def crop(a, box):
    x0, y0, x1, y1 = box
    return a[y0:y1, x0:x1]


def profile(a, box, axis, bins):
    """Mean of a region in `bins` equal bands: axis=0 gives a column profile, axis=1 a row profile."""
    c = crop(a, box)
    p = c.mean(axis=axis)
    return np.array([s.mean() for s in np.array_split(p, bins)])


# ---------------- pre-flight (first clear deck view, t ~ 7 s) ----------------

def tip_holes(frame, column):
    """Brightness of the 8 holes in tip-box C1 column `column` (1-12): a dark hole = no tip."""
    g = gray(to_photo_scale(frame))
    out = {}
    for r in ROWS:
        x, y = HOLES[f"{r}{column}"]
        x, y = int(round(x)), int(round(y))
        out[r] = float(g[y - 1:y + 2, x - 1:x + 2].mean())
    return out


def deck_layout(frame, ref_frame):
    """How much the D1 and D3 slots look like the normal deck (1 = identical, 0 = unrelated)."""
    a, b = gray(to_photo_scale(frame)), gray(to_photo_scale(ref_frame))
    out = {}
    for name, box in (("D1", (760, 575, 905, 675)), ("D3", (1028, 595, 1155, 675))):
        x, y = crop(a, box).ravel(), crop(b, box).ravel()
        out[name] = float(np.corrcoef(x, y)[0, 1])
    return out


def trough_dye_robot(frame):
    p = pink(to_photo_scale(frame))
    return float(crop(p, TROUGH_DYE).mean() - crop(p, TROUGH_CLEAR).mean())


# ---------------- iPhone ----------------

_iph_ref = None


def iphone_sync(run):
    """Run time of iPhone frame 0, found from the three light flashes (dark frames).
    Falls back to info.json if no flash is found."""
    info = json.load(open(os.path.join(PACK, "runs", run["name"], "info.json")))
    flash_t = next((float(s["t_start_s"]) for s in run["steps"]
                    if s["command"] == "setRailLights"), None)
    cap = cv2.VideoCapture(run["videos"]["iphone"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok or i > fps * 20:
            break
        if f[::8, ::8].mean() < 45 and flash_t is not None:   # first dark frame = first lights-off
            return flash_t - i / fps
        i += 1
    return info["iphone_video_starts_at_s"]


def iphone_frame(run, t, sync=None):
    sync = iphone_sync(run) if sync is None else sync
    cap = cv2.VideoCapture(run["videos"]["iphone"])
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (t - sync) * 1000))
    ok, f = cap.read()
    return f if ok else None


def iphone_align(frame):
    """Shift an iPhone frame so the deck sits where it does in the reference run (the phone was
    hand-placed, so it moves a few pixels between runs)."""
    global _iph_ref
    if _iph_ref is None:
        r = load_run(IPH_REF_RUN)
        _iph_ref = iphone_frame(r, IPH_REF_T)
    a = gray(_iph_ref)[300:600, 40:900]
    b = gray(frame)[300:600, 40:900]
    (dx, dy), resp = cv2.phaseCorrelate(a, b)
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0])), (dx, dy, resp)


def trough_dye_iphone(frame):
    """Dye in the iPhone's dye well, measured against the clear wells beside it (so it does not
    depend on lighting or on the dye's colour), and the share of the well that looks dyed."""
    p = pink(frame, "iphone")
    base = float(crop(p, IPH_CLEAR).mean())
    d = crop(p, IPH_DYE) - base
    return {"mean": float(d.mean()), "area": float((d > 20).mean())}


# ---------------- plate state at the later checkpoints ----------------

NEUTRAL = (1040, 430, 1130, 520)   # bare deck metal in slot C3: tracks the camera's exposure


def exposure_match(frame, start_frame):
    """Scale `frame` so its bare-deck patch is as bright as in the start photo (the camera's
    exposure shifts ~5% between checkpoint photos, which would look like liquid)."""
    f, s = to_photo_scale(frame).astype(np.float32), to_photo_scale(start_frame).astype(np.float32)
    k = crop(s, NEUTRAL).mean() / max(crop(f, NEUTRAL).mean(), 1e-3)
    return f * k, s


def plate_profiles(frame, start_frame):
    """Dye added since the start (pinkness change), as column and row profiles for both plates."""
    frame, start_frame = exposure_match(frame, start_frame)
    d = pink(frame) - pink(start_frame)
    return {
        "D1_cols": profile(d, D1_BOX, 0, 6), "D1_rows": profile(d, D1_BOX, 1, 8),
        "D3_cols": profile(d, D3_BOX, 0, 6),
        "D3_rows": np.array([d[int(y) - 2:int(y) + 3, D3_BOX[0]:D3_BOX[2]].mean() for y in D3_ROW_Y.values()]),
        "D1_total": float(crop(d, D1_BOX).mean()), "D3_total": float(crop(d, D3_BOX).mean()),
        "trough_drop": float(crop(d, TROUGH_DYE).mean()),
        # darkness added since the start: concentrated dye goes dark rather than pinker
        **_dark(frame, start_frame),
    }


def _dark(frame, start_frame):
    k = gray(start_frame) - gray(frame)
    return {"D1_dark_cols": profile(k, D1_BOX, 0, 6), "D3_dark_cols": profile(k, D3_BOX, 0, 6),
            "D3_dark_rows": np.array([k[int(y) - 2:int(y) + 3, D3_BOX[0]:D3_BOX[2]].mean() for y in D3_ROW_Y.values()]),
            "D1_dark_total": float(crop(k, D1_BOX).mean()), "D3_dark_total": float(crop(k, D3_BOX).mean())}


def gradient_shape(cols):
    """How steeply colour falls from the first to the last dyed column (normalised).
    A serial dilution halves each column, so the profile should fall; low water flattens it."""
    c = np.asarray(cols, float)
    return float((c[:3].mean() - c[3:].mean()) / (abs(c).mean() + 1e-6))


def well_grid(frame, start_frame):
    """Dye added per well on the clear plate: 8 rows x 6 columns (about 6 x 6 px per well, so noisy)."""
    f, s = exposure_match(frame, start_frame)
    d = pink(f) - pink(s)
    x0, _, x1, _ = D3_BOX
    xs = np.linspace(x0, x1, 7)
    return np.array([[d[int(y) - 2:int(y) + 3, int(xs[c]):int(xs[c + 1])].mean() for c in range(6)] for y in D3_ROW_Y.values()])
