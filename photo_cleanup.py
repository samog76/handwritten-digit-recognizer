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
STRONG = 0.60            # strong ink: at least 60% as dark as the darkest ink
WEAK = 0.35              # weak ink: at least 35% as dark, and touching strong ink
EDGE_PIECE = 0.35         # a piece touching the photo's edge must be this big (vs the digit) to stay
STROKE_RATIO = 0.10      # MNIST strokes are about 10% of the digit's height
MAX_COVERAGE = 0.43      # ink fills at most 43% of an MNIST digit's box (75th percentile)


def _coverage(mask):
    """Share of the digit's bounding box that is ink."""
    rows, cols = np.where(mask)
    return float(mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1].mean())


def clean_photo(image):
    """Return a clean black-on-white PIL image of the digit, or the original if no digit is found."""
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white, rgba).convert("RGB")
    scale = WORK_SIZE / max(rgb.size)
    rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.BILINEAR)
    # Brightness = the brightest colour channel. Coloured ruled lines (blue, purple, red) are
    # bright in at least one channel, so they nearly vanish; grey or black ink stays dark.
    pixels = np.asarray(rgb, dtype=np.float32).max(axis=2) / 255.0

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
        # A small mark entering from the edge of the photo is usually part of a neighbouring digit.
        at_edge = o_top == 0 or o_left == 0 or o_bottom == height - 1 or o_right == width - 1
        big_enough = other_area >= (EDGE_PIECE if at_edge else 0.05) * area
        if index != main and near and big_enough:
            mask |= labels == index
    mask = ndimage.binary_closing(mask, iterations=2)       # join scribbled pen lines into one stroke

    # 4. Thicken thin pen strokes to MNIST-like thickness, but stop before loops fill in
    #    (a 6 or a 5 written tall and narrow would otherwise become a solid blob).
    rows, cols = np.where(mask)
    digit_height = max(rows.max() - rows.min(), cols.max() - cols.min()) + 1
    edge = mask & ~ndimage.binary_erosion(mask)
    stroke = 2.0 * mask.sum() / max(edge.sum(), 1)            # rough average stroke width
    grow = int(round((STROKE_RATIO * digit_height - stroke) / 2))
    if grow > 0:
        distance = ndimage.distance_transform_edt(~mask)      # how far each paper pixel is from ink
        open_shape = _coverage(mask) < MAX_COVERAGE           # e.g. a plain "1" is already solid
        while grow > 0:
            thick = distance <= grow
            if not open_shape or _coverage(thick) <= MAX_COVERAGE:
                mask = thick
                break
            grow -= 1

    return Image.fromarray(np.where(mask, 0, 255).astype(np.uint8), mode="L")
