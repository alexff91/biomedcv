"""Time to contact against a rule that looks only at size.

In 2017 the author built IDAS, a program that warned a driver by the size of an object and
by changes in zones in front of the car. This script compares the size rule with the growth
of the object, on synthetic scenes where the true time to contact is known.

    python approaching_car.py
"""
import cv2
import numpy as np

from biomedcv import Watch

FPS, FRAMES, WIDTH, HEIGHT = 30, 15, 640, 360
SOON = 3.0  # seconds: a warning is needed below this


def texture(rng, height, width, scale):
    small = rng.uniform(0, 255, (height // scale + 2, width // scale + 2)).astype(np.float32)
    image = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.clip(0.7 * image + 0.3 * cv2.GaussianBlur(rng.uniform(0, 255, (height, width)).astype(np.float32), (0, 0), 1.5), 0, 255)


def scene(seed, width_now, seconds_to_contact, noise=6):
    """`seconds_to_contact` is measured at the last frame. Negative means the car drives away."""
    rng = np.random.default_rng(seed)
    background, car = texture(rng, HEIGHT + 80, WIDTH + 80, 12), texture(rng, 200, 260, 10)
    drift, side = rng.uniform(-1, 1, 2), rng.uniform(-2, 2)
    frames, areas = [], []
    for k in range(FRAMES):
        left = (FRAMES - 1 - k) / FPS
        size = width_now * seconds_to_contact / (seconds_to_contact + left)
        zoom = size / car.shape[1]
        height = zoom * car.shape[0]
        cx, cy = WIDTH / 2 + side * k, HEIGHT / 2 + 0.3 * k
        view = np.float32([[1, 0, -40 + drift[0] * k], [0, 1, -40 + drift[1] * k]])
        image = cv2.warpAffine(background, view, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        # Pixel centres: the first pixel of the texture covers the left edge of the car.
        put = np.float32([[zoom, 0, cx - size / 2 + zoom / 2 - 0.5], [0, zoom, cy - height / 2 + zoom / 2 - 0.5]])
        sharp = cv2.GaussianBlur(car, (0, 0), max(0.01, 0.4 / zoom)) if zoom < 1 else car
        layer = cv2.warpAffine(sharp, put, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(np.ones_like(car), put, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        image = image * (1 - mask) + layer * mask + rng.normal(0, noise, image.shape)
        frames.append(np.clip(image, 0, 255).astype(np.uint8))
        areas.append((cy - height / 2, cx - size / 2, height, size))
    return frames, areas


def look(frames, area):
    watch, answer = Watch(frames[0], area), None
    for frame in frames[1:]:
        answer = watch.update(frame)
    return answer


def main(scenes=200):
    rng = np.random.default_rng(2)
    rows = []
    for seed in range(scenes):
        size = rng.uniform(60, 280)
        kind = seed % 4
        if kind == 0:
            seconds = rng.uniform(0.8, SOON)      # a warning is needed
        elif kind == 1:
            seconds = rng.uniform(SOON + 1, 10)   # comes closer, but slowly
        elif kind == 2:
            seconds = 1e6                         # keeps the same distance
        else:
            seconds = -rng.uniform(2, 10)         # drives away
        frames, areas = scene(5000 + seed, size, seconds)
        answer = look(frames, areas[0])
        rows.append((kind, size, seconds, None if answer is None else tuple(a / FPS for a in answer)))
    names = ("contact within 3 s", "contact in 4 to 10 s", "same distance", "drives away")
    lines = ["| Scene | Scenes | Size rule warns (200 px) | Size rule warns (100 px) | Time to contact warns |", "|---|---|---|---|---|"]
    for kind, name in enumerate(names):
        chosen = [r for r in rows if r[0] == kind]
        part = lambda test: f"{np.mean([test(r) for r in chosen]):.0%}"
        lines.append(f"| {name} | {len(chosen)} | {part(lambda r: r[1] >= 200)} | {part(lambda r: r[1] >= 100)} | "
                     f"{part(lambda r: r[3] is not None and r[3][1] < SOON)} |")
    near = [r for r in rows if r[0] == 0 and r[3]]
    coming = [r for r in rows if r[0] < 2 and r[3]]
    error = np.median([abs(r[3][1] - r[2]) / r[2] for r in near])
    inside = np.mean([r[3][0] <= r[2] <= r[3][2] for r in coming])
    lines += ["", f"Median error of the time to contact, when contact is within 3 s: {error:.0%}.",
              f"The true time was between the earliest and the latest value in {inside:.0%} of {len(coming)} answers."]
    return "\n".join(lines)


if __name__ == "__main__":
    print(main())
