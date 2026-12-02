import glob, os, random
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = r"C:\Windows\Fonts"
NAMES = ["arial", "arialbd", "calibri", "calibrib", "verdana", "verdanab", "tahoma",
         "tahomabd", "segoeui", "segoeuib", "times", "timesbd", "cour", "consola",
         "trebuc", "trebucbd", "georgia", "comic", "cambria", "corbel", "candara"]
fonts = [os.path.join(FONT_DIR, n + ".ttf") for n in NAMES]
fonts = [f for f in fonts if os.path.exists(f)]
if not fonts:
    raise SystemExit("No fonts found in " + FONT_DIR)
print("Using", len(fonts), "fonts")


def norm28(a):
    """Same normalization used on the camera side: 20px tall, centered by mass."""
    ys, xs = np.where(a > 30)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    s = 20.0 / max(h, w)
    a = cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    c = np.zeros((28, 28), np.uint8)
    h, w = a.shape
    c[(28 - h) // 2:(28 - h) // 2 + h, (28 - w) // 2:(28 - w) // 2 + w] = a
    m = cv2.moments(c)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        c = cv2.warpAffine(c, np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]]), (28, 28))
    return c


def render(d):
    font = ImageFont.truetype(random.choice(fonts), random.randint(60, 100))
    im = Image.new("L", (160, 160), 0)
    ImageDraw.Draw(im).text((30, 15), str(d), font=font, fill=255)
    a = np.array(im)
    r = random.random()
    if r < 0.35:
        a = cv2.dilate(a, np.ones((3, 3), np.uint8), iterations=random.randint(1, 3))
    elif r < 0.5:
        a = cv2.erode(a, np.ones((3, 3), np.uint8))
    if random.random() < 0.5:
        a = cv2.GaussianBlur(a, (5, 5), 0)
    return norm28(a)


N = 30000
xs, ys = [], []
for i in range(N):
    d = random.randint(0, 9)
    xs.append(render(d))
    ys.append(d)
xs = np.array(xs, dtype="float32")[..., None] / 255.0
ys = np.array(ys)

(x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
x_tr = (x_tr / 255.0).astype("float32")[..., None]
x_te = (x_te / 255.0).astype("float32")[..., None]

X = np.concatenate([x_tr, xs])
Y = np.concatenate([y_tr, ys])
p = np.random.permutation(len(X))
X, Y = X[p], Y[p]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X, Y, epochs=6, batch_size=128, validation_data=(x_te, y_te))
print("Printed-font accuracy:", model.evaluate(xs[:3000], ys[:3000], verbose=0)[1])

model.save("digit_cnn_printed.keras")
print("Saved digit_cnn_printed.keras")