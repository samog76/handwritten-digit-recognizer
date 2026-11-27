"""Handwritten Digit Recognizer - Section 6: Application (Streamlit).

Run locally:   streamlit run app.py
The user can draw a digit or upload a picture of one; the app prepares the
image with Set 2's preprocess_user_image() and asks the chosen model
(Set 3's ANN or Set 4's CNN) which digit it is. Uploaded photos are first
cleaned up by photo_cleanup.clean_photo() (lighting, ruled lines, thin pen).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from streamlit_drawable_canvas import st_canvas

from image_preprocessing import preprocess_user_image
from photo_cleanup import clean_photo

# ---------------------------------------------------------------- settings
MODEL_DIR = Path(__file__).parent / "model"
# The two trained models the user can switch between. Accuracies are on the 8,400 validation images.
MODELS = {
    "ANN": {
        "name": "Artificial Neural Network (ANN)",
        "file": "ann_mnist_model.keras",
        "accuracy": "97.80%",
        "about": "3 dense layers (512, 256, 128) with dropout 0.3 · 567,434 parameters · Set 3",
    },
    "CNN": {
        "name": "Convolutional Neural Network (CNN)",
        "file": "cnn_mnist_model.keras",
        "accuracy": "99.52%",
        "about": "Deeper CNN trained with data augmentation · 871,978 parameters · Set 4",
    },
}
DEFAULT_MODEL = "ANN"

CANVAS_SIZE = 280                  # drawing area in pixels (10 x the 28 x 28 model input)
LOW_CONFIDENCE = 0.60              # below this, warn that the model is unsure


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading the model...")
def load_model(path):
    """Load a model once and keep it in memory between interactions."""
    from tensorflow import keras
    return keras.models.load_model(path)


def predict(model, image_28):
    """Return the 10 digit probabilities for one preprocessed image of shape (1, 28, 28, 1)."""
    input_rank = len(model.input_shape)
    x = image_28.reshape(1, -1) if input_rank == 2 else image_28   # ANN: (1, 784); CNN: (1, 28, 28, 1)
    return model.predict(x, verbose=0)[0]


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="✏️", layout="wide")

st.title("✏️ Handwritten Digit Recognizer")
st.caption("Group project · Section 6: Application")

choice = st.segmented_control(
    "Model",
    options=list(MODELS),
    format_func=lambda key: MODELS[key]["name"],
    default=DEFAULT_MODEL,
    required=True,                 # one model is always selected
    key="model_choice",
)
info = MODELS[choice]

with st.sidebar:
    st.header("About")
    st.write(
        "This app recognises a single handwritten digit (0–9). "
        "Draw one on the canvas or upload a picture of one, and the model will predict which digit it is."
    )
    st.markdown(
        f"**Model:** {info['name']}  \n"
        f"**Validation accuracy:** {info['accuracy']}  \n"
        f"**Trained on:** MNIST (Kaggle)"
    )
    st.caption(info["about"])
    st.subheader("Tips")
    st.markdown(
        "- Switch between the ANN and the CNN above the tabs to compare them\n"
        "- Draw **one** digit, large and centred\n"
        "- Use **Undo last stroke** or **Clear canvas** under the canvas to fix or redraw\n"
        "- For photos: one digit in dark ink; lined paper and shadows are fine"
    )

model_path = MODEL_DIR / info["file"]
if not model_path.exists():
    st.error(f"Model file not found: `{info['file']}`. Put the trained model in the `model/` folder.")
    st.stop()
model = load_model(str(model_path))


def show_prediction(image, hint):
    """Preprocess an image, run the model and show the result (or a hint if there is no image yet)."""
    st.subheader("Prediction")
    if image is None:
        st.info(hint)
        return
    try:
        x = preprocess_user_image(image)
    except ValueError as err:                           # e.g. a blank image
        st.warning(str(err))
        return
    probs = predict(model, x)
    digit, confidence = int(np.argmax(probs)), float(np.max(probs))

    st.markdown(f"### This digit is **{digit}**")
    st.markdown(f"Confidence: **{confidence:.1%}**")
    st.progress(confidence)
    st.caption(f"Predicted by the {choice}")
    if confidence < LOW_CONFIDENCE:
        st.warning("The model is not sure about this one. Try a larger, clearer digit.")

    st.markdown("**How sure the model is about each digit**")
    chart = pd.DataFrame({"Probability (%)": np.asarray(probs) * 100}, index=[str(d) for d in range(10)])
    chart.index.name = "Digit"
    st.bar_chart(chart, height=220)

    with st.expander("What the model sees (28 × 28 after preprocessing)"):
        seen = Image.fromarray((x[0, :, :, 0] * 255).astype("uint8")).resize((140, 140), Image.NEAREST)
        st.image(seen)


# The canvas is redrawn from scratch (new key) to clear it or to undo the last stroke.
# Large buttons under the canvas do this, because the canvas's own toolbar icons are
# small and hard to tap on a phone.
st.session_state.setdefault("canvas_version", 0)     # changes whenever the canvas is redrawn
st.session_state.setdefault("canvas_start", None)    # strokes to start the redrawn canvas with
st.session_state.setdefault("canvas_strokes", None)  # the drawing as it was on the last run


def clear_canvas():
    st.session_state.canvas_start = None
    st.session_state.canvas_version += 1


def undo_stroke():
    drawing = st.session_state.canvas_strokes or {}
    strokes = drawing.get("objects", [])
    if strokes:
        st.session_state.canvas_start = {**drawing, "objects": strokes[:-1]}
        st.session_state.canvas_version += 1


def strokes_to_image(drawing):
    """Draw the canvas's freehand strokes onto a white image (black ink), like the canvas itself.

    Used right after Undo: the redrawn canvas shows the remaining strokes but only sends
    its picture back after the next stroke, so the app draws them itself meanwhile.
    """
    image = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (255, 255, 255, 255))
    pen = ImageDraw.Draw(image)
    for stroke in (drawing or {}).get("objects", []):
        points = []
        for command in stroke.get("path", []):
            if command[0] == "Q" and points:              # quadratic curve: sample along it
                (x0, y0), (cx, cy, x1, y1) = points[-1], command[1:5]
                points += [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1,
                            (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1) for t in np.linspace(0.1, 1, 10)]
            elif command[0] in ("M", "L"):
                points.append(tuple(command[1:3]))
        if not points:
            continue
        # Strokes are stored around their own centre; apply any move or resize made in edit mode.
        xs, ys = [x for x, _ in points], [y for _, y in points]
        centre_x, centre_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        sx, sy = stroke.get("scaleX", 1), stroke.get("scaleY", 1)
        points = [(stroke.get("left", centre_x) + (x - centre_x) * sx,
                   stroke.get("top", centre_y) + (y - centre_y) * sy) for x, y in points]
        width = stroke.get("strokeWidth", 20)
        pen.line(points, fill=(0, 0, 0, 255), width=width, joint="curve")
        for x, y in (points[0], points[-1]):                 # round ends, as on the canvas
            pen.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=(0, 0, 0, 255))
    return image


draw_tab, upload_tab = st.tabs(["✏️ Draw a digit", "📁 Upload an image"])

with draw_tab:
    left, right = st.columns(2, gap="large")
    with left:
        stroke = st.slider("Pen thickness", 10, 35, 20)
        canvas = st_canvas(
            stroke_width=stroke,
            stroke_color="#000000",          # black ink on white paper; the preprocessing inverts it
            background_color="#FFFFFF",
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            drawing_mode="freedraw",
            initial_drawing=st.session_state.canvas_start,
            return_image_data=True,      # send the drawing back as an RGBA image
            key=f"canvas_{st.session_state.canvas_version}",
        )
        st.session_state.canvas_strokes = canvas.json_data
        has_strokes = bool((canvas.json_data or {}).get("objects"))
        undo_col, clear_col = st.columns(2)
        undo_col.button("↩️ Undo last stroke", on_click=undo_stroke, disabled=not has_strokes, width="stretch")
        clear_col.button("🗑️ Clear canvas", on_click=clear_canvas, disabled=not has_strokes,
                         type="primary", width="stretch")
    data = canvas.image_data
    # Something counts as drawn when the canvas has dark pixels on it
    drawn = data is not None and (data[:, :, 3] > 0).any() and (data[:, :, :3] < 200).any()
    if drawn:
        drawing = Image.fromarray(data.astype("uint8"), "RGBA")
    elif has_strokes:                                  # just after Undo: draw the remaining strokes
        drawing = strokes_to_image(canvas.json_data)
    else:
        drawing = None
    with right:
        show_prediction(drawing, "Draw a digit on the canvas to see the prediction.")

with upload_tab:
    left, right = st.columns(2, gap="large")
    image = None
    with left:
        uploaded = st.file_uploader("Choose a picture of one digit", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if uploaded is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(uploaded))   # fix phone-photo rotation
                st.image(image, caption="Your image", width=CANVAS_SIZE)
            except Exception:
                st.error("That file could not be opened as an image.")
    with right:
        if image is not None:
            image = clean_photo(image)          # even out lighting, drop ruled lines, thicken thin pen
        show_prediction(image, "Upload a picture of a digit to see the prediction.")
