"""
Instant Replay Review - seagrass grid comparison (MATE ROV 2027, Explorer)

Counts the green squares in a 10x10 grid photo (prior vs current) and reports
the NET change, which is exactly what the judge wants:
    62 -> 67  => "seagrass recovery in 5 squares"
    58 -> 47  => "11 square seagrass decrease"
    same      => "zero squares have changed"

Pipeline
    1. find the grid quadrilateral (several strategies, best one chosen by a
       grid-periodicity score)  -> manual 4-click fallback
    2. perspective-warp to a flat 600x600 image (60 px per cell)
    3. sample the centre of every cell in CIELAB colour space
    4. 2-means clustering across the 100 cells (self-calibrating, so water
       colour cast / bad lighting does not need a fixed threshold)
    5. multi-frame voting for the live (underwater) image

Usage
    python seagrass_counter.py --snap                     # take PRIOR and CURRENT photos with the camera, then detect
    python seagrass_counter.py --live                     # live camera preview (P / C / R / Q keys)
    python seagrass_counter.py prior.jpg current.jpg
    python seagrass_counter.py prior.jpg --cam 0          # live camera for current
    python seagrass_counter.py prior.jpg current.jpg --manual
    python seagrass_counter.py --selftest                 # synthetic test, no files needed
"""
import argparse
import sys

import cv2
import numpy as np

GRID = 10          # 10 x 10 squares
CELL = 60          # pixels per square after warping
SIDE = GRID * CELL
MIN_GAP = 14.0     # min distance between the 2 colour clusters (Lab a/b units)
ABS_GREEN_A = 116  # OpenCV Lab: a* = 128 is neutral, lower = greener


# ----------------------------------------------------------------------------
# 1. Grid localisation
# ----------------------------------------------------------------------------
def order_corners(pts):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()          # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp(img, quad):
    dst = np.array([[0, 0], [SIDE - 1, 0], [SIDE - 1, SIDE - 1], [0, SIDE - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(order_corners(quad), dst)
    return cv2.warpPerspective(img, M, (SIDE, SIDE), flags=cv2.INTER_AREA)


def grid_score(warped):
    """How well do strong edges line up with the expected cell borders?
    Higher = the quad really is the 10x10 grid (not the sheet + margin)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).sum(axis=0)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).sum(axis=1)
    score = 0.0
    for prof in (gx, gy):
        base = prof.mean() + 1e-6
        peaks = [prof[max(0, k * CELL - 4): min(SIDE, k * CELL + 5)].max()
                 for k in range(1, GRID)]            # inner lines only
        score += np.mean(peaks) / base
    return score / 2.0


def _candidate_quads(img):
    h, w = img.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    L = cv2.GaussianBlur(L, (5, 5), 0)

    maps = []
    edges = cv2.Canny(L, 40, 120)
    maps.append(cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2))
    _, otsu = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maps.append(otsu)
    maps.append(255 - otsu)
    a = cv2.GaussianBlur(lab[:, :, 1], (5, 5), 0)
    _, green = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    maps.append(cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))

    frame_area = small.shape[0] * small.shape[1]
    quads = []
    for m in maps:
        cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            area = cv2.contourArea(c)
            if area < 0.03 * frame_area or area > 0.97 * frame_area:
                continue
            peri = cv2.arcLength(c, True)
            for eps in (0.02, 0.04, 0.06):
                ap = cv2.approxPolyDP(c, eps * peri, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    quads.append((ap.reshape(4, 2).astype(np.float32) / scale))
                    break
            # fallback: min-area rectangle of the blob
            quads.append(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32) / scale)
    return quads


def find_grid(img):
    """Return (quad, score) of the most grid-like candidate, or (None, 0)."""
    best, best_s = None, 0.0
    for q in _candidate_quads(img):
        try:
            s = grid_score(warp(img, q))
        except cv2.error:
            continue
        if s > best_s:
            best, best_s = q, s
    return best, best_s


def pick_corners_manually(img, title="click 4 grid corners, then press any key"):
    pts = []
    disp = img.copy()

    def cb(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            cv2.circle(disp, (x, y), 6, (0, 0, 255), -1)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, cb)
    while len(pts) < 4:
        cv2.imshow(title, disp)
        if cv2.waitKey(30) == 27:
            break
    cv2.waitKey(300)
    cv2.destroyWindow(title)
    return np.array(pts, dtype=np.float32) if len(pts) == 4 else None


# ----------------------------------------------------------------------------
# 2. Cell classification
# ----------------------------------------------------------------------------
def classify_cells(warped):
    """Return (green_mask 10x10 bool, margin 10x10 float 0..1)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB)
    lab = lab.astype(np.float32)
    m = CELL // 4                                       # ignore cell borders
    feats = np.zeros((GRID * GRID, 3), np.float32)
    for r in range(GRID):
        for c in range(GRID):
            p = lab[r * CELL + m:(r + 1) * CELL - m, c * CELL + m:(c + 1) * CELL - m]
            feats[r * GRID + c] = np.median(p.reshape(-1, 3), axis=0)   # L, a, b

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, labels, centers = cv2.kmeans(feats, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    gap = np.linalg.norm(centers[0, 1:] - centers[1, 1:])

    if gap < MIN_GAP:                                   # all cells look the same
        green = np.full(GRID * GRID, feats[:, 1].mean() < ABS_GREEN_A)
        margin = np.full(GRID * GRID, 0.5)
    else:
        green_id = int(np.argmin(centers[:, 1]))        # lower a* = greener
        green = labels == green_id
        d = np.linalg.norm(feats[:, None, :] - centers[None, :, :], axis=2)
        own = d[np.arange(len(d)), labels]
        other = d[np.arange(len(d)), 1 - labels]
        margin = (other - own) / (other + own + 1e-6)
    return green.reshape(GRID, GRID), margin.reshape(GRID, GRID)


def process_image(img, manual=False):
    """Full pipeline for ONE frame. Returns dict or None."""
    quad, score = (None, 0.0)
    if manual:
        quad = pick_corners_manually(img)
        score = 99.0
    else:
        quad, score = find_grid(img)
    if quad is None:
        return None
    warped = warp(img, quad)
    green, margin = classify_cells(warped)
    return dict(count=int(green.sum()), grid=green, margin=margin,
                quad=order_corners(quad), warped=warped, grid_score=float(score))


# ----------------------------------------------------------------------------
# 3. Multi-frame voting (live camera)
# ----------------------------------------------------------------------------
def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def grab_frames(cap, n=40, keep=12):
    """Grab n frames, keep the `keep` sharpest (ripples/motion blur rejected)."""
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frames.append(f)
    frames.sort(key=sharpness, reverse=True)
    return frames[:keep]


def consensus(results, min_frames=1):
    """Median-vote over per-frame results (None entries = grid not found)."""
    valid = [r for r in results if r]
    if len(valid) < min_frames:
        return None
    counts = np.array([r["count"] for r in valid])
    final = int(np.median(counts))
    best = max((r for r in valid if r["count"] == final), key=lambda r: r["margin"].min())
    best = dict(best)
    best["agreement"] = float(np.mean(counts == final))
    best["n_used"] = len(valid)
    best["detect_rate"] = len(valid) / max(1, len(results))
    return best


def count_from_frames(frames, manual=False):
    return consensus([process_image(f, manual) for f in frames])


# ----------------------------------------------------------------------------
# 4. Comparison + reporting
# ----------------------------------------------------------------------------
def message(prior, current):
    d = current - prior
    if d > 0:
        return f"Seagrass RECOVERY in {d} square(s)  ({prior} -> {current})"
    if d < 0:
        return f"{-d} square seagrass DECREASE  ({prior} -> {current})"
    return f"ZERO squares have changed  ({prior} -> {current})"


def changed_cells(prior_grid, cur_grid):
    """Per-cell diff (visual aid only; the score needs just the net count).
    Tries the 4 rotations because the sheet may be seen rotated."""
    best = min(range(4), key=lambda k: np.sum(np.rot90(cur_grid, k) != prior_grid))
    cur = np.rot90(cur_grid, best)
    return cur & ~prior_grid, ~cur & prior_grid, best      # grown, lost, rotation


def annotate(img, res, label):
    out = img.copy()
    cv2.polylines(out, [res["quad"].astype(np.int32)], True, (0, 0, 255), 3)
    cv2.putText(out, f"{label}: {res['count']} green", tuple(res["quad"][0].astype(int) + [0, -10]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return out


def confidence_warnings(res, name):
    w = []
    weak = int((res["margin"] < 0.25).sum())
    if weak:
        w.append(f"{name}: {weak} low-confidence cell(s) - re-shoot or check manually")
    if res["grid_score"] < 1.4:
        w.append(f"{name}: grid alignment looks poor (score {res['grid_score']:.2f}) - try --manual")
    if res.get("agreement", 1.0) < 0.8:
        w.append(f"{name}: only {res['agreement']:.0%} of frames agree - hold the ROV steadier")
    return w


# ----------------------------------------------------------------------------
# 4b. Live camera mode
# ----------------------------------------------------------------------------
class LiveSession:
    """All the live logic, separate from the window so it can be tested headless."""

    def __init__(self, history=15):
        from collections import deque
        self.recent = deque(maxlen=history)
        self.prior = None
        self.current = None
        self.cons = None
        self.status = "Point the camera at the grid. P = save PRIOR, C = save CURRENT"
        self.status_ttl = 10 ** 9

    def say(self, text, frames=90):
        self.status, self.status_ttl = text, frames

    def stable(self):
        c = self.cons
        return bool(c and c["agreement"] >= 0.8 and c["detect_rate"] >= 0.8 and c["n_used"] >= 8)

    def update(self, frame):
        res = process_image(frame)
        self.recent.append(res)
        self.cons = consensus(list(self.recent), min_frames=1)
        self.status_ttl -= 1
        return self.draw(frame, res)

    def press(self, key, frame=None):
        key = key.lower()
        if key in ("p", "c"):
            name = "prior" if key == "p" else "current"
            if not self.stable():
                self.say(f"Not stable yet - hold steady, then press {key.upper()} again")
                return
            setattr(self, name, self.cons)
            if frame is not None:
                cv2.imwrite(f"{name}_live.png", frame)
            self.say(f"Saved {name}: {self.cons['count']} green squares")
            if self.prior and self.current:
                print("\n>>> TELL THE JUDGE:", message(self.prior["count"], self.current["count"]))
        elif key == "r":
            self.prior = self.current = None
            self.say("Reset")

    def result_text(self):
        if self.prior and self.current:
            return message(self.prior["count"], self.current["count"])
        return None

    def draw(self, frame, res):
        out = frame.copy()
        if res is not None:
            cv2.polylines(out, [res["quad"].astype(np.int32)], True, (0, 0, 255), 3)
        c = self.cons
        if c:
            tag = "STABLE" if self.stable() else "unstable"
            col = (0, 200, 0) if self.stable() else (0, 165, 255)
            line = f"LIVE: {c['count']} green  [{tag}, agree {c['agreement']:.0%}]"
        else:
            col, line = (0, 0, 255), "LIVE: grid not found"
        cv2.putText(out, line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        y = 60
        for name, val in (("PRIOR", self.prior), ("CURRENT", self.current)):
            cv2.putText(out, f"{name}: {val['count'] if val else '-'}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y += 28
        rt = self.result_text()
        if rt:
            cv2.putText(out, rt, (10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if self.status_ttl > 0:
            cv2.putText(out, self.status, (10, out.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(out, "P prior | C current | R reset | Q quit", (10, out.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        return out

    def cell_view(self, res):
        return draw_cells(res)


def draw_cells(res):
    """Flattened grid: red dot = counted green, blue dot = white, orange box = unsure."""
    if res is None:
        return np.zeros((500, 500, 3), np.uint8)
    v = res["warped"].copy()
    for r in range(GRID):
        for c in range(GRID):
            cx, cy = c * CELL + CELL // 2, r * CELL + CELL // 2
            cv2.circle(v, (cx, cy), 9, (0, 0, 255) if res["grid"][r, c] else (255, 0, 0), -1)
            if res["margin"][r, c] < 0.25:
                cv2.rectangle(v, (c * CELL + 3, r * CELL + 3),
                              ((c + 1) * CELL - 3, (r + 1) * CELL - 3), (0, 165, 255), 2)
    return cv2.resize(v, (500, 500))


def live(cam_index=0):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_index, backend)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {cam_index} - try --cam 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    sess = LiveSession()
    last = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            view = sess.update(frame)
            last = sess.recent[-1]
            cv2.imshow("seagrass live", view)
            cv2.imshow("grid cells (red = green, blue = white)", sess.cell_view(last))
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                break
            if k != 255:
                sess.press(chr(k), frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
# 4c. Snapshot mode: take PRIOR and CURRENT photos from the camera, then detect
# ----------------------------------------------------------------------------
PHOTO_FILES = {"prior": "prior_photo.png", "current": "current_photo.png"}


def take_photo(cap, n=12, discard=4):
    """Take ONE photo: throw away stale buffered frames, grab n, keep the sharpest."""
    for _ in range(discard):
        cap.read()
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frames.append(f)
    return max(frames, key=sharpness) if frames else None


def analyze_pair(prior_img, cur_img, manual=False, save=True):
    """Run detection on two images. Prints the sentence for the judge.
    Returns (message, prior_res, cur_res, annotated_prior, annotated_current) or None."""
    prior = count_from_frames([prior_img], manual)
    cur = count_from_frames([cur_img], manual)
    if prior is None or cur is None:
        which = "prior" if prior is None else "current"
        print(f"grid not found in the {which} photo - retake it or press M to click the corners")
        return None
    for w in confidence_warnings(prior, "prior") + confidence_warnings(cur, "current"):
        print("WARNING:", w)
    msg = message(prior["count"], cur["count"])
    print("\n>>> TELL THE JUDGE:", msg)
    grown, lost, rot = changed_cells(prior["grid"], cur["grid"])
    print(f"(cell view, rotation {rot * 90} deg) white->green: {int(grown.sum())}, "
          f"green->white: {int(lost.sum())}")
    pa = annotate(prior_img, prior, "prior")
    ca = annotate(cur_img, cur, "current")
    if save:
        cv2.imwrite("prior_annotated.png", pa)
        cv2.imwrite("current_annotated.png", ca)
    return msg, prior, cur, pa, ca


def result_board(msg, prior, cur, pa, ca, h=360):
    """One picture: banner, both annotated photos, both flattened cell views."""
    def fit(im):
        return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))

    def pad_to(im, w):
        extra = w - im.shape[1]
        return np.pad(im, ((0, 0), (extra // 2, extra - extra // 2), (0, 0)))

    top = np.hstack([fit(pa), fit(ca)])
    cells = np.hstack([cv2.resize(draw_cells(prior), (h, h)), cv2.resize(draw_cells(cur), (h, h))])
    width = max(top.shape[1], cells.shape[1], 700)
    banner = np.zeros((56, width, 3), np.uint8)
    cv2.putText(banner, msg, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return np.vstack([banner, pad_to(top, width), pad_to(cells, width)])


class SnapSession:
    """Keeps the two saved photos and analyses them (headless-testable)."""

    def __init__(self):
        self.saved = {}
        self.status = "Aim at the grid. P = take PRIOR photo, C = take CURRENT photo"

    def store(self, name, img):
        cv2.imwrite(PHOTO_FILES[name], img)
        self.saved[name] = PHOTO_FILES[name]
        self.status = f"Saved {PHOTO_FILES[name]}"

    def ready(self):
        return "prior" in self.saved and "current" in self.saved

    def analyze(self, manual=False):
        """Detect on the photos exactly as saved on disk."""
        prior_img = cv2.imread(self.saved["prior"])
        cur_img = cv2.imread(self.saved["current"])
        out = analyze_pair(prior_img, cur_img, manual)
        if out is None:
            self.status = "Grid not found - retake the photo, or press M to click the corners"
            return None
        msg, prior, cur, pa, ca = out
        self.status = msg
        return result_board(msg, prior, cur, pa, ca)

    def reset(self):
        self.saved.clear()
        self.status = "Reset. P = take PRIOR photo, C = take CURRENT photo"


def snap(cam_index=0):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_index, backend)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {cam_index} - try --cam 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    sess = SnapSession()
    quad, tick = None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            tick += 1
            if tick % 4 == 1:                       # cheap aiming aid, not every frame
                q, _ = find_grid(frame)
                quad = q
            view = frame.copy()
            if quad is not None:
                cv2.polylines(view, [order_corners(quad).astype(np.int32)], True, (0, 0, 255), 2)
            for i, name in enumerate(("prior", "current")):
                mark = "taken" if name in sess.saved else "-"
                cv2.putText(view, f"{name.upper()}: {mark}", (10, 30 + 28 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(view, sess.status, (10, view.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(view, "P prior photo | C current photo | M manual corners | R reset | Q quit",
                        (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.imshow("camera", view)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                break
            if k in (ord("p"), ord("P"), ord("c"), ord("C")):
                name = "prior" if chr(k).lower() == "p" else "current"
                img = take_photo(cap)
                if img is None:
                    sess.status = "Camera gave no frame - try again"
                    continue
                sess.store(name, img)
                if sess.ready():
                    board = sess.analyze()
                    if board is not None:
                        cv2.imshow("RESULT", board)
            elif k in (ord("m"), ord("M")) and sess.ready():
                board = sess.analyze(manual=True)
                if board is not None:
                    cv2.imshow("RESULT", board)
            elif k in (ord("r"), ord("R")):
                sess.reset()
                try:
                    cv2.destroyWindow("RESULT")
                except cv2.error:
                    pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
# 5. Self test with synthetic "underwater" images
# ----------------------------------------------------------------------------
def synth(rng, grid_truth=None):
    cell = 40
    n = GRID * cell
    truth = grid_truth if grid_truth is not None else rng.random((GRID, GRID)) < rng.uniform(0.2, 0.8)
    flat = np.full((n + 80, n + 80, 3), 255, np.uint8)             # white sheet + margin
    for r in range(GRID):
        for c in range(GRID):
            if truth[r, c]:
                x, y = 40 + c * cell, 40 + r * cell
                flat[y:y + cell, x:x + cell] = (60, 170, 50)       # BGR green
    for k in range(GRID + 1):                                      # black grid lines
        cv2.line(flat, (40 + k * cell, 40), (40 + k * cell, 40 + n), (0, 0, 0), 2)
        cv2.line(flat, (40, 40 + k * cell), (40 + n, 40 + k * cell), (0, 0, 0), 2)

    W, H = 800, 600
    src = np.float32([[0, 0], [n + 79, 0], [n + 79, n + 79], [0, n + 79]])
    j = lambda: rng.uniform(-45, 45, 2)
    dst = np.float32([[200, 100] + j(), [600, 100] + j(), [600, 500] + j(), [200, 500] + j()])
    M = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((H, W, 3), (90, 60, 30), np.uint8)                # blue-ish pool floor
    img = bg.copy()
    mask = cv2.warpPerspective(np.full(flat.shape[:2], 255, np.uint8), M, (W, H))
    warped = cv2.warpPerspective(flat, M, (W, H))
    img[mask > 0] = warped[mask > 0]

    cast = np.array([1.0, rng.uniform(0.75, 0.95), rng.uniform(0.35, 0.6)])   # water absorbs red
    img = (img.astype(np.float32) * cast).clip(0, 255)
    yy, xx = np.mgrid[0:H, 0:W]
    caustic = 1 + 0.15 * np.sin(xx / 23.0 + rng.uniform(0, 6)) * np.sin(yy / 31.0 + rng.uniform(0, 6))
    img = (img * caustic[..., None] * rng.uniform(0.6, 1.0)).clip(0, 255)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 2.0))
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), int(truth.sum())


def selftest(trials=30):
    rng = np.random.default_rng(7)
    ok = bad = fail = 0
    for _ in range(trials):
        img, truth = synth(rng)
        res = process_image(img)
        if res is None:
            fail += 1
        elif res["count"] == truth:
            ok += 1
        else:
            bad += 1
            print(f"  miss: truth={truth} got={res['count']}")
    print(f"selftest: {ok}/{trials} exact, {bad} wrong, {fail} grid-not-found")
    return ok == trials


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prior", nargs="?")
    ap.add_argument("current", nargs="?")
    ap.add_argument("--cam", type=int, help="camera index for the CURRENT image")
    ap.add_argument("--manual", action="store_true", help="click the 4 corners yourself")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--live", action="store_true", help="live camera preview with P/C/R/Q keys")
    ap.add_argument("--snap", action="store_true",
                    help="take PRIOR and CURRENT photos with the camera, then detect on them")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.snap:
        snap(a.cam if a.cam is not None else 0)
        return
    if a.live:
        live(a.cam if a.cam is not None else 0)
        return
    if not a.prior or not (a.current or a.cam is not None):
        ap.error("need a prior image and either a current image or --cam")

    prior_img = cv2.imread(a.prior)
    if prior_img is None:
        sys.exit(f"cannot read {a.prior}")
    prior = count_from_frames([prior_img], a.manual)

    if a.cam is not None:
        cap = cv2.VideoCapture(a.cam)
        cur = count_from_frames(grab_frames(cap), a.manual)
        cap.release()
        cur_img = None
    else:
        cur_img = cv2.imread(a.current)
        if cur_img is None:
            sys.exit(f"cannot read {a.current}")
        cur = count_from_frames([cur_img], a.manual)

    if prior is None or cur is None:
        sys.exit("grid not found - rerun with --manual")

    for w in confidence_warnings(prior, "prior") + confidence_warnings(cur, "current"):
        print("WARNING:", w)
    print("\n>>> TELL THE JUDGE:", message(prior["count"], cur["count"]))

    grown, lost, rot = changed_cells(prior["grid"], cur["grid"])
    print(f"(cell view, rotation {rot * 90} deg) white->green: {int(grown.sum())}, "
          f"green->white: {int(lost.sum())}")
    cv2.imwrite("prior_annotated.png", annotate(prior_img, prior, "prior"))
    if cur_img is not None:
        cv2.imwrite("current_annotated.png", annotate(cur_img, cur, "current"))


if __name__ == "__main__":
    main()
