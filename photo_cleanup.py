"""Clean up a photo of a handwritten digit before Set 2's preprocessing.

Set 2's preprocess_user_image() works well on clean images such as the drawing
canvas: a white background with thick dark strokes. Phone photos are different:
uneven lighting and shadows, ruled lines, specks, and thin pen strokes. This step
turns a photo into a clean black-on-white image so preprocess_user_image() can
treat it like a drawing.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

WORK_SIZE = 400          # longest side, in pixels, the photo is resized to for cleaning
MIN_INK = 0.20           # a photo with nothing darker than this (0 = paper, 1 = black) has no digit
STRONG = 0.70            # strong ink: at least 70% as dark as the darkest ink
WEAK = 0.45              # weak ink: at least 45% as dark, and touching strong ink
STROKE_RATIO = 0.10      # MNIST strokes are about 10% of the digit's height


def clean_photo(image):
    """Return a clean black-on-white PIL image of the digit, or the original if no digit is found."""
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    gray = Image.alpha_composite(white, rgba).convert("L")
    scale = WORK_SIZE / max(gray.size)
    gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))), Image.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32) / 255.0

    # Light digit on a near-black background (e.g. an MNIST image): flip it to dark on light.
    # The cut-off is low because photos of paper in poor light can be quite grey.
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) < 0.3:
        pixels = 1.0 - pixels

    # 1. Even out the lighting. A wide "closing" removes the thin pen strokes and keeps
    #    the slowly changing paper brightness, shadows included; dividing by it flattens them.
    size = max(15, WORK_SIZE // 6)
    paper = ndimage.grey_closing(pixels, size=(size, size))
    paper = ndimage.uniform_filter(paper, size=size)
    ink = np.clip(1.0 - pixels / np.maximum(paper, 1e-3), 0.0, 1.0)

    # 2. Separate ink from paper with two cut-offs, set relative to the darkest ink in the photo.
    #    Strong ink starts the digit; weaker ink counts only where it touches strong ink.
    #    Ruled lines and paper creases are fainter than pen ink, so they are left out.
    darkest = float(np.percentile(ink, 99.8))
    if darkest < MIN_INK:
        return image                                        # nothing that looks like ink
    strong = ink > STRONG * darkest
    weak = ink > WEAK * darkest
    labels, count = ndimage.label(weak, structure=np.ones((3, 3)))
    seeded = np.unique(labels[strong])
    labels = np.where(np.isin(labels, seeded[seeded > 0]), labels, 0)

    # 3. Keep the digit: drop long thin lines (ruled lines, paper edges), small specks,
    #    and marks far away from the main stroke.
    pieces = [i for i in np.unique(labels) if i > 0]
    if not pieces:
        return image
    height, width = labels.shape
    info = {}
    for index in pieces:
        rows, cols = np.where(labels == index)
        box_h, box_w = np.ptp(rows) + 1, np.ptp(cols) + 1
        is_line = (box_w > 0.6 * width and box_h < 0.08 * height) or (box_h > 0.6 * height and box_w < 0.08 * width)
        if not is_line:
            info[index] = (rows.size, rows.min(), rows.max(), cols.min(), cols.max())
    if not info:
        return image
    main = max(info, key=lambda i: info[i][0])
    area, top, bottom, left, right = info[main]
    reach = 0.3 * max(bottom - top, right - left)
    mask = labels == main
    for index, (other_area, o_top, o_bottom, o_left, o_right) in info.items():
        near = (o_bottom > top - reach and o_top < bottom + reach
                and o_right > left - reach and o_left < right + reach)
        if index != main and near and other_area >= 0.05 * area:
            mask |= labels == index
    mask = ndimage.binary_closing(mask, iterations=2)       # join scribbled pen lines into one stroke

    # 4. Thicken thin pen strokes to MNIST-like thickness.
    rows, cols = np.where(mask)
    digit_height = max(rows.max() - rows.min(), cols.max() - cols.min()) + 1
    edge = mask & ~ndimage.binary_erosion(mask)
    stroke = 2.0 * mask.sum() / max(edge.sum(), 1)            # rough average stroke width
    grow = int(round((STROKE_RATIO * digit_height - stroke) / 2))
    if grow > 0:
        mask = ndimage.binary_dilation(mask, iterations=grow)

    return Image.fromarray(np.where(mask, 0, 255).astype(np.uint8), mode="L")
