from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def preprocess_user_image(image, canvas_size=28, digit_size=20):
    """Convert a photo, image file, or drawing into CNN input.

    Returns float32 pixels in [0, 1] with shape (1, 28, 28, 1).
    The output convention is a light digit on a dark background.
    """
    if isinstance(image, (str, Path)):
        pil_image = Image.open(image)
    elif isinstance(image, Image.Image):
        pil_image = image.copy()
    else:
        array = np.asarray(image)
        if array.ndim not in (2, 3) or (
            array.ndim == 3 and array.shape[2] not in (3, 4)
        ):
            raise ValueError("Expected a grayscale, RGB, or RGBA image.")
        pil_image = Image.fromarray(array.astype("uint8"))

    rgba = pil_image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    gray = Image.alpha_composite(white, rgba).convert("L")
    gray = ImageOps.autocontrast(gray)
    pixels = np.asarray(gray, dtype=np.float32)

    # Invert paper images so the digit is light on the model's dark background.
    height, width = pixels.shape
    border = np.concatenate(
        (pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1])
    )
    if float(np.median(border)) > 127:
        pixels = 255.0 - pixels

    # Otsu threshold estimates the boundary between background and digit ink.
    histogram = np.histogram(
        pixels.astype(np.uint8), bins=256, range=(0, 256)
    )[0]
    total_pixels = pixels.size
    total_intensity = np.dot(np.arange(256), histogram)
    background_weight = 0
    background_sum = 0.0
    best_variance = -1.0
    threshold = 32

    for level, count in enumerate(histogram):
        background_weight += int(count)
        if background_weight == 0:
            continue
        foreground_weight = total_pixels - background_weight
        if foreground_weight == 0:
            break
        background_sum += level * int(count)
        background_mean = background_sum / background_weight
        foreground_mean = (total_intensity - background_sum) / foreground_weight
        variance = (
            background_weight
            * foreground_weight
            * (background_mean - foreground_mean) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            threshold = level

    mask = pixels > max(8, threshold)
    if not mask.any():
        raise ValueError("No digit detected. Try a clearer image with one digit.")

    rows, columns = np.where(mask)
    top, bottom = rows.min(), rows.max() + 1
    left, right = columns.min(), columns.max() + 1
    crop = np.where(mask[top:bottom, left:right], pixels[top:bottom, left:right], 0)
    digit = Image.fromarray(crop.astype(np.uint8), mode="L")

    # Fit the digit inside a 20x20 area and preserve its proportions.
    scale = digit_size / max(digit.size)
    new_size = (
        max(1, round(digit.width * scale)),
        max(1, round(digit.height * scale)),
    )
    digit = digit.resize(new_size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    offset = ((canvas_size - digit.width) // 2, (canvas_size - digit.height) // 2)
    canvas.paste(digit, offset)

    # Center the ink by its intensity centroid, as in MNIST-style inputs.
    canvas_array = np.asarray(canvas, dtype=np.float32)
    ink_mass = canvas_array.sum()
    if ink_mass > 0:
        y_coords, x_coords = np.indices(canvas_array.shape)
        center_x = (x_coords * canvas_array).sum() / ink_mass
        center_y = (y_coords * canvas_array).sum() / ink_mass
        shift_x = round((canvas_size - 1) / 2 - center_x)
        shift_y = round((canvas_size - 1) / 2 - center_y)
        centered = Image.new("L", (canvas_size, canvas_size), 0)
        centered.paste(canvas, (shift_x, shift_y))
        canvas_array = np.asarray(centered, dtype=np.float32)

    return (canvas_array / 255.0).astype("float32")[None, :, :, None]
