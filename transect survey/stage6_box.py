import os
import time

import cv2
import numpy as np
import tensorflow as tf

# ---------------- tuning knobs ----------------
MODEL_FILE = "digit_cnn.keras"   # the original model
MIN_CONF = 0.90        # confidence needed for the box to turn green
HOLD_SECONDS = 1.0     # a digit must stay in the box this long to count as scanned
GRACE_SECONDS = 0.5    # it may vanish this long (blur, glare) without resetting the timer

CAM_W, CAM_H = 1280, 720   # camera resolution (more pixels = digits readable from farther away)
DISPLAY_W = 1000           # width of the "Digit reader" window on your screen
BOX = 440                  # size of the detection square, in camera pixels
MIN_DIGIT = 0.10           # smallest digit height as a share of the box

# The area INSIDE the digit's own outline must look like paper:
PAPER_MIN = 100        # paper brightness (0-255)
MIN_CONTRAST = 50      # paper must be this much brighter than the ink
MAX_SAT = 80           # paper is nearly colorless (raise for tinted/underwater light)
MAX_BG_STD = 28        # paper is uniform (faces, clothes, walls are textured)
# ----------------------------------------------

if not os.path.exists(MODEL_FILE):
    raise SystemExit(f"{MODEL_FILE} not found. Run stage5_train.py first.")
model = tf.keras.models.load_model(MODEL_FILE)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # change 0 to 1 for another camera
if not cap.isOpened():
    raise SystemExit("Could not open camera")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)


def make_mask(gray):
    """Local (adaptive) threshold: ink = white. Not fooled by bright walls or shadows."""
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bs = max(3, int(0.10 * min(H, W)) | 1)          # odd block size
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, bs, 12)
    return cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def to_mnist(th, box):
    x, y, w, h = box
    digit = th[y:y + h, x:x + w]
    k = max(1, int(round(max(w, h) * 0.07)))         # thicken strokes like MNIST
    digit = cv2.dilate(digit, np.ones((k, k), np.uint8))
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


def preprocess(roi):
    """Return (28x28 image or None, threshold mask, digit box or None)."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[..., 1]
    th = make_mask(gray)
    H, W = th.shape

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < MIN_DIGIT * H or h > 0.95 * H:
            continue
        if not (0.10 < w / h < 1.2):
            continue
        if x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3:
            continue                                   # touching the box edge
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

        if area > best_area:
            best, best_area = (x, y, w, h), area

    if best is None:
        return None, th, None
    return to_mnist(th, best), th, best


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


def reset_state():
    return {d: None for d in range(10)}, {d: 0.0 for d in range(10)}, set()


seen_since, last_seen, confirmed = reset_state()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.time()

    fh, fw = frame.shape[:2]
    B = min(BOX, fh - 4, fw - 4)
    x0, y0 = (fw - B) // 2, (fh - B) // 2
    roi = frame[y0:y0 + B, x0:x0 + B]

    img28, th, dbox = preprocess(roi)
    label = "No digit"
    color = (0, 0, 255)
    good_digit = None

    if img28 is not None:
        inp = (img28 / 255.0).astype("float32").reshape(1, 28, 28, 1)
        probs = model(inp, training=False).numpy()[0]
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        if pred <= 9 and conf >= MIN_CONF:
            label = f"Digit: {pred} ({conf * 100:.0f}%)"
            color = (0, 255, 0)
            good_digit = pred
        else:
            label = f"Unsure ({pred}, {conf * 100:.0f}%)"
            color = (0, 200, 255)

        x, y, w, h = dbox
        cv2.rectangle(frame, (x0 + x, y0 + y), (x0 + x + w, y0 + y + h), color, 1)
        cv2.imshow("Model input (28x28)",
                   cv2.resize(img28, (224, 224), interpolation=cv2.INTER_NEAREST))

    # Time-based confirmation (+ grace period for brief dropouts)
    progress = {}
    for d in range(10):
        if d == good_digit:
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

    cv2.rectangle(frame, (x0, y0), (x0 + B, y0 + B), color, 2)
    cv2.putText(frame, label, (x0, max(30, y0 - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, color, 3)
    cv2.putText(frame, "q = quit   r = reset", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    s = DISPLAY_W / float(fw)
    cv2.imshow("Digit reader", cv2.resize(frame, None, fx=s, fy=s))
    cv2.imshow("Threshold", cv2.resize(th, None, fx=s, fy=s))
    cv2.imshow("Scanned numbers", draw_scanned(progress, confirmed))

    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("r"):
        seen_since, last_seen, confirmed = reset_state()

cap.release()
cv2.destroyAllWindows()