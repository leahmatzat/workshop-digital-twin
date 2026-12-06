"""Evidence pictures for the report (report/img/)."""
import os
import cv2, numpy as np
from features import (PACK, load_run, D1_BOX, D3_BOX, TROUGH_DYE, NEUTRAL, HOLES, ROWS, IPH_DYE,
                      iphone_frame, iphone_align)

IMG = os.path.join(PACK, "report", "img")
os.makedirs(IMG, exist_ok=True)
TEAL, CLARET, AMBER, WHITE = (128, 118, 13), (61, 15, 153), (0, 176, 240), (255, 255, 255)


def label(img, text, xy=(8, 22), scale=0.6):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)


def regions():
    r = load_run("train_02_normal")
    im = cv2.imread(r["photos"]["05_end"])
    for box, col, name in ((D1_BOX, TEAL, "D1 deep-well"), (D3_BOX, TEAL, "D3 clear plate"),
                           (TROUGH_DYE, CLARET, "dye well"), (NEUTRAL, AMBER, "exposure patch")):
        x0, y0, x1, y1 = box
        cv2.rectangle(im, (x0, y0), (x1, y1), col, 2)
    for rr in ROWS:
        x, y = HOLES[f"{rr}{r['info']['tip_column_used']}"]
        cv2.circle(im, (int(x), int(y)), 3, CLARET, -1)
    c = im[400:720, 640:1240]
    c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for box, name in ((D1_BOX, "D1 deep-well"), (D3_BOX, "D3 clear"), (TROUGH_DYE, "dye well"), (NEUTRAL, "exposure patch")):
        label(c, name, ((box[0] - 640) * 2, (box[1] - 400) * 2 - 8), 0.55)
    label(c, "tip column", ((int(HOLES["A4"][0]) - 640) * 2 - 30, (int(HOLES["A4"][1]) - 400) * 2 - 14), 0.55)
    cv2.imwrite(os.path.join(IMG, "regions.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 85])


def tip_strip():
    tiles = []
    for n in ("train_02_normal", "train_06_missing_tips", "test_D", "train_05_tip_miss"):
        r = load_run(n); col = r["info"]["tip_column_used"]
        im = cv2.imread(r["photos"]["00_start"])
        xs = [HOLES[f"{rr}{col}"] for rr in ROWS]
        cx, cy = int(np.mean([p[0] for p in xs])), int(np.mean([p[1] for p in xs]))
        c = im[cy - 60:cy + 60, cx - 90:cx + 90].copy()
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for rr, (x, y) in zip(ROWS, xs):
            v = g[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2].mean()
            cv2.circle(c, (int(x) - cx + 90, int(y) - cy + 60), 4, CLARET if v < 60 else TEAL, 1)
        c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        label(c, f"{n.replace('_', ' ')}  (column {col})")
        tiles.append(c)
    cv2.imwrite(os.path.join(IMG, "tips.jpg"), np.hstack(tiles[:2]) if False else np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def dye_strip():
    tiles = []
    for n in ("train_02_normal", "test_A"):
        r = load_run(n)
        ts = next(float(s["t_end_s"]) for s in r["steps"] if s["message"].startswith("SYNC"))
        td = next(float(s["t_end_s"]) for s in r["steps"] if s["command"] == "aspirate" and s["well"] == "A1" and s["labware"] == "Dye and water")
        row = []
        for t, what in ((ts + 1, "start"), (td + 6, "6 s after first dye draw")):
            f, _ = iphone_align(iphone_frame(r, t))
            x0, y0, x1, y1 = IPH_DYE
            c = f[y0 - 40:y1 + 30, x0 - 70:x1 + 170].copy()
            cv2.rectangle(c, (70, 40), (70 + x1 - x0, 40 + y1 - y0), CLARET, 2)
            c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            label(c, f"{n.replace('_', ' ')}: {what}")
            row.append(c)
        tiles.append(np.hstack(row))
    cv2.imwrite(os.path.join(IMG, "dye.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def plate_strip(names, fname, ph="05_end"):
    tiles = []
    for n in names:
        r = load_run(n)
        im = cv2.imread(r["photos"][ph])
        c = im[585:690, 760:1100]
        c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        label(c, n.replace("_", " "))
        tiles.append(c)
    rows = [np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else np.hstack([tiles[i], np.zeros_like(tiles[i])]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(os.path.join(IMG, fname), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    regions(); tip_strip(); dye_strip()
    plate_strip(["train_02_normal", "train_07_low_water", "train_06_missing_tips", "train_04_normal"], "plates_train.jpg")
    plate_strip(["test_A", "test_B", "test_C", "test_D"], "plates_test.jpg")
    print(sorted(os.listdir(IMG)))
