import os
import time

import cv2
import numpy as np
import tensorflow as tf

# ---------------- tuning knobs ----------------
MODEL_FILE = ("digit_cnn_printed.keras" if os.path.exists("digit_cnn_printed.keras")
              else "digit_cnn.keras")
MIN_CONF = 0.90        # confidence needed for the box to turn green
HOLD_SECONDS = 0.1     # a digit must stay in the box this long to count as scanned
GRACE_SECONDS = 0.5    # it may vanish this long (blur, glare) without resetting the timer

# Sideways reading. Digits are tried upright and turned 90 degrees.
#   "either" = sideways in both directions (6 and 9 use the direction memory below)
#   "cw"     = sideways only when the top of the digit points RIGHT
#   "ccw"    = sideways only when the top of the digit points LEFT
#   "none"   = upright only
# If the ROV always sees the cards turned the same way, set "cw" or "ccw":
# then 6 and 9 can never be confused.
SIDEWAYS = "either"
MEMORY_SECONDS = 20    # how long the last sideways direction is trusted for 6 and 9
AMBIG_MARGIN = 0.05    # 6/9 reads this close in both directions count as ambiguous
UPRIGHT_BONUS = 0.02   # upright wins close calls

CAM_W, CAM_H = 1280, 720   # camera resolution
DISPLAY_W = 1000           # width of the "Digit reader" window on your screen
DETECTION_VIEW = "full"     # "full" = whole camera image with outlines, "cutouts" = only the areas around digits
MAX_DIGITS = 6             # read at most this many digits per frame (largest first)
MIN_DIGIT = 0.06           # smallest digit (longest side) as a share of the frame height
MAX_ASPECT = 7.0           # longest side / shortest side (a sideways 1 is a long bar)

# The area INSIDE the digit's own outline must look like paper:
PAPER_MIN = 100        # paper brightness (0-255)
MIN_CONTRAST = 50      # paper must be this much brighter than the ink
MAX_SAT = 80           # paper is nearly colorless (raise for tinted/underwater light)
MAX_BG_STD = 35        # paper is uniform (faces, clothes, walls are textured)
MAX_STROKE = 0.40      # thickest stroke as a share of the digit size (hair/face blobs are much thicker)
RING_SPREAD = 60       # paper around the digit must be even (90th - 10th percentile brightness)
RING_MAX_COLORED = 0.10   # at most this share of the surrounding paper may be colored
RING_MAX_SKIN = 0.03   # at most this share of the surrounding may look like skin
RING_MAX_INK = 0.06    # at most this share of the surrounding may be other dark stuff
INK_DIFF = 45          # ink must be this much darker than the paper around it (lower = more sensitive)
# ----------------------------------------------

if not os.path.exists(MODEL_FILE):
    raise SystemExit(f"{MODEL_FILE} not found. Run stage5_train.py first.")
print("Using model:", MODEL_FILE, "| sideways mode:", SIDEWAYS)
model = tf.keras.models.load_model(MODEL_FILE)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # change 0 to 1 for another camera
if not cap.isOpened():
    raise SystemExit("Could not open camera")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

# np.rot90 k that turns each orientation back to upright
# "cw"  = digit was turned clockwise (its top points right)   -> rotate back counter-clockwise
# "ccw" = digit was turned counter-clockwise (top points left) -> rotate back clockwise
ORIENT_ROT = {"upright": 0, "cw": 1, "ccw": -1}
sideways_mem = None   # (direction, time) of the last confident sideways non-6/9 digit


def make_mask(gray):
    """Ink = white. Compares each pixel to the PAPER brightness estimated with a big
    closing filter, so thick printed strokes come out solid (not hollow outlines)
    and soft shadows or bright walls don't matter."""
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    f = 0.25                                            # work at quarter size (fast)
    small = cv2.resize(blur, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ks = max(3, int(0.30 * min(small.shape)) | 1)       # bigger than any digit stroke
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)
    diff = cv2.subtract(bg, blur)
    th = ((diff > INK_DIFF) * 255).astype(np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def to_mnist(th, box):
    x, y, w, h = box
    digit = th[y:y + h, x:x + w]
    # Thicken only thin strokes (MNIST stroke ~ 11% of digit height). Bold printed digits stay as is.
    cnts, _ = cv2.findContours(digit, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    stroke = 2.0 * float((digit > 0).sum()) / max(perim, 1.0)
    want = 0.11 * max(w, h)
    if stroke < want:
        k = int(round(want - stroke)) + 1
        pad = k
        digit = cv2.copyMakeBorder(digit, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        digit = cv2.dilate(digit, np.ones((k, k), np.uint8))
        h, w = digit.shape
    scale = 20.0 / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    digit = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[(28 - nh) // 2:(28 - nh) // 2 + nh,
           (28 - nw) // 2:(28 - nw) // 2 + nw] = digit
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        shift = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        canvas = cv2.warpAffine(canvas, shift, (28, 28))
    return canvas


def preprocess(frame):
    """Scan the WHOLE frame. Return (list of (28x28 image, box, area), threshold mask)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1]
    th = make_mask(gray)
    H, W = th.shape

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        long_side, short_side = max(w, h), max(1, min(w, h))
        if long_side < MIN_DIGIT * H or long_side > 0.90 * H:
            continue
        if long_side / short_side > MAX_ASPECT:
            continue
        if SIDEWAYS == "none" and w / float(h) > 1.2:   # upright only: must be tall
            continue
        if x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3:
            continue                                   # touching the frame edge
        area = cv2.contourArea(c)
        fill = area / float(w * h)
        if fill < 0.08 or fill > 0.85:
            continue

        # Is the inside of this digit's outline paper? (works on narrow sheets too)
        ink = th[y:y + h, x:x + w] > 0
        bg_mask = ~ink
        if bg_mask.sum() < 60 or ink.sum() < 20:
            continue
        g = gray[y:y + h, x:x + w]
        bg = g[bg_mask].astype(np.float32)
        if float(bg.mean()) < PAPER_MIN:
            continue
        if float(bg.mean()) - float(g[ink].mean()) < MIN_CONTRAST:
            continue
        if float(np.median(sat[y:y + h, x:x + w][bg_mask])) > MAX_SAT:
            continue
        if float(bg.std()) > MAX_BG_STD:
            continue

        # --- stroke thickness: digits are line drawings, hair/faces/shirts are fat blobs ---
        dt = cv2.distanceTransform(np.ascontiguousarray(ink.astype(np.uint8) * 255),
                                   cv2.DIST_L2, 3)
        if 2.0 * float(dt.max()) / long_side > MAX_STROKE:
            continue

        # --- the band of surroundings hugging the digit must be clean paper ---
        pad = max(8, int(0.20 * long_side))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        own = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(own, [c], -1, 255, -1, offset=(-x0, -y0))
        r_in = max(2, int(0.03 * long_side))
        r_out = max(r_in + 4, int(0.12 * long_side))
        near = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1,) * 2))
        far = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1,) * 2))
        ring = (far > 0) & (near == 0)
        if ring.sum() < 80:
            continue
        rg = gray[y0:y1, x0:x1][ring].astype(np.float32)
        rs = sat[y0:y1, x0:x1][ring]
        rh = hsv[y0:y1, x0:x1, 0][ring]
        rv = hsv[y0:y1, x0:x1, 2][ring]
        rt = th[y0:y1, x0:x1][ring]
        if float(np.median(rg)) < PAPER_MIN:
            continue
        if float(np.percentile(rg, 90) - np.percentile(rg, 10)) > RING_SPREAD:
            continue
        if float((rs > MAX_SAT).mean()) > RING_MAX_COLORED:
            continue
        skin = ((rh <= 25) | (rh >= 165)) & (rs > 45) & (rv > 60)
        if float(skin.mean()) > RING_MAX_SKIN:
            continue
        if float((rt > 0).mean()) > RING_MAX_INK:
            continue

        cands.append((area, (x, y, w, h)))

    cands.sort(key=lambda t: -t[0])
    cands = cands[:MAX_DIGITS]
    cands.sort(key=lambda t: t[1][0])                  # left to right
    return [(to_mnist(th, b), b, a) for a, b in cands], th


def allowed_orients():
    if SIDEWAYS == "none":
        return ["upright"]
    if SIDEWAYS == "cw":
        return ["upright", "cw"]
    if SIDEWAYS == "ccw":
        return ["upright", "ccw"]
    return ["upright", "cw", "ccw"]


def read_digit(img28, now):
    """Try the digit upright and sideways. Returns (digit, conf, orientation, upright_img, ambiguous)."""
    global sideways_mem
    names = allowed_orients()
    variants = [np.ascontiguousarray(np.rot90(img28, ORIENT_ROT[n])) for n in names]
    batch = np.stack(variants).astype("float32")[..., None] / 255.0
    probs = model(batch, training=False).numpy()

    res = []
    for n, v, p in zip(names, variants, probs):
        d = int(np.argmax(p))
        res.append((n, d, float(p[d]), v))

    best = max(res, key=lambda r: r[2] + (UPRIGHT_BONUS if r[0] == "upright" else 0.0))
    ambiguous = False

    # 6 and 9 turn into each other when rotated 180 degrees, so a sideways 6 read
    # clockwise and a sideways 9 read counter-clockwise look identical to the model.
    if best[0] != "upright" and best[1] in (6, 9):
        opp = "ccw" if best[0] == "cw" else "cw"
        for r in res:
            if r[0] == opp and r[1] == 15 - best[1] and r[2] >= best[2] - AMBIG_MARGIN:
                if sideways_mem is not None and now - sideways_mem[1] <= MEMORY_SECONDS:
                    best = best if best[0] == sideways_mem[0] else r
                else:
                    ambiguous = True

    n, d, cf, v = best
    if not ambiguous and cf >= MIN_CONF and d != 10 and d not in (6, 9):
        # unambiguous digits teach us which way the cards are turned
        sideways_mem = None if n == "upright" else (n, now)
    return d, cf, n, v, ambiguous


def draw_scanned(progress, confirmed):
    """Window showing which digits 0-9 have been scanned."""
    img = np.full((190, 560, 3), (40, 30, 20), np.uint8)
    cv2.putText(img, "SCANNED NUMBERS", (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2)
    cv2.putText(img, f"{len(confirmed)} / 10", (15, 52), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1)
    for d in range(10):
        x, y = 15 + d * 53, 70
        if d in confirmed:
            cv2.rectangle(img, (x, y), (x + 46, y + 56), (255, 255, 255), -1)
            cv2.putText(img, str(d), (x + 9, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (40, 30, 20), 3)
        else:
            cv2.rectangle(img, (x, y), (x + 46, y + 56), (90, 80, 70), -1)
            cv2.putText(img, str(d), (x + 9, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (140, 130, 120), 2)
            frac = min(1.0, progress.get(d, 0.0))
            if frac > 0:
                cv2.rectangle(img, (x, y + 60), (x + int(46 * frac), y + 66),
                              (0, 200, 255), -1)
    seq = " ".join(str(d) for d in sorted(confirmed))
    cv2.putText(img, "Seen: " + seq, (15, 165), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2)
    return img


def color_view(frame, th, drawn):
    """Detection window in REAL camera colors.
    "full"    = the whole camera image, with ink outlines drawn on top
    "cutouts" = black screen showing the camera image only around detected digits"""
    if DETECTION_VIEW == "cutouts":
        vis = np.zeros_like(frame)
        for (x, y, w, h), _ in drawn:
            p = int(0.15 * max(w, h))
            x0, y0 = max(0, x - p), max(0, y - p)
            x1, y1 = min(frame.shape[1], x + w + p), min(frame.shape[0], y + h + p)
            vis[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    else:
        vis = frame.copy()
    # every ink shape the mask finds: thin blue outline
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (255, 120, 0), 1)
    # detected digits: thick outline in the result color (green = read, orange = unsure)
    for (x, y, w, h), color in drawn:
        sub = th[y:y + h, x:x + w]
        dc, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis[y:y + h, x:x + w], dc, -1, color, 3)
    return vis


def reset_state():
    return {d: None for d in range(10)}, {d: 0.0 for d in range(10)}, set()


seen_since, last_seen, confirmed = reset_state()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.time()

    fh, fw = frame.shape[:2]

    cands, th = preprocess(frame)
    good_digits = set()
    strip_imgs = []
    reading = ""
    drawn = []

    for img28, (x, y, w, h), _ in cands:
        pred, conf, orient, upright_img, ambiguous = read_digit(img28, now)
        turn = "" if orient == "upright" else f" {orient.upper()}"
        if ambiguous:
            label, color = "6 or 9?", (0, 200, 255)
        elif pred <= 9 and conf >= MIN_CONF:
            label, color = f"{pred} ({conf * 100:.0f}%){turn}", (0, 255, 0)
            good_digits.add(pred)
            reading += str(pred)
        else:
            label, color = f"? {pred} ({conf * 100:.0f}%)", (0, 200, 255)
        drawn.append(((x, y, w, h), color))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)
        strip_imgs.append(upright_img)

    if strip_imgs:
        cv2.imshow("Model input (28x28)",
                   np.hstack([cv2.resize(i, (112, 112), interpolation=cv2.INTER_NEAREST)
                              for i in strip_imgs[:8]]))

    # Time-based confirmation (+ grace period for brief dropouts)
    progress = {}
    for d in range(10):
        if d in good_digits:
            if seen_since[d] is None:
                seen_since[d] = now
            last_seen[d] = now
            progress[d] = (now - seen_since[d]) / HOLD_SECONDS
            if progress[d] >= 1.0:
                confirmed.add(d)
        else:
            if seen_since[d] is not None and now - last_seen[d] > GRACE_SECONDS:
                seen_since[d] = None
                progress[d] = 0.0
            elif seen_since[d] is not None:
                progress[d] = (last_seen[d] - seen_since[d]) / HOLD_SECONDS
            else:
                progress[d] = 0.0

    cv2.putText(frame, "Reading: " + (reading or "-"), (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2)
    cv2.putText(frame, "q = quit   r = reset", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    s = DISPLAY_W / float(fw)
    cv2.imshow("Digit reader", cv2.resize(frame, None, fx=s, fy=s))
    cv2.imshow("Detection (color)", cv2.resize(color_view(frame, th, drawn), None, fx=s, fy=s))
    cv2.imshow("Scanned numbers", draw_scanned(progress, confirmed))

    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("r"):
        seen_since, last_seen, confirmed = reset_state()
        sideways_mem = None

cap.release()
cv2.destroyAllWindows()
