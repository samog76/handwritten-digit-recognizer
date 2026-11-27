"""Handwritten Digit Recognizer - Section 6: Application (Streamlit).

Run locally:   streamlit run app.py
The user can draw a digit or upload a picture of one; the app prepares the
image with Set 2's preprocess_user_image() and asks the trained model
which digit it is.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

from image_preprocessing import preprocess_user_image

# ---------------------------------------------------------------- settings
APP_DIR = Path(__file__).parent
# The trained model from Section 3. Put the file in the model/ folder and set its name here.
MODEL_PATH = Path(os.environ.get("DIGIT_MODEL_PATH", APP_DIR / "model" / "ann_mnist_model.keras"))
MODEL_NAME = "Artificial Neural Network (ANN)"
MODEL_ACCURACY = "97.80%"          # validation accuracy from Section 3's classification report

CANVAS_SIZE = 280                  # drawing area in pixels (10 x the 28 x 28 model input)
LOW_CONFIDENCE = 0.60              # below this, warn that the model is unsure


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading the model...")
def load_model(path):
    """Load the model once and keep it in memory between interactions."""
    path = Path(path)
    if path.suffix in (".pkl", ".joblib"):            # scikit-learn model
        import joblib
        return joblib.load(path)
    from tensorflow import keras                       # Keras model (.keras or .h5)
    return keras.models.load_model(path)


def predict(model, image_28):
    """Return the 10 digit probabilities for one preprocessed image of shape (1, 28, 28, 1)."""
    if hasattr(model, "predict_proba"):               # scikit-learn: flat 784 values
        return model.predict_proba(image_28.reshape(1, -1))[0]
    input_rank = len(model.input_shape)
    x = image_28.reshape(1, -1) if input_rank == 2 else image_28   # ANN: (1, 784); CNN: (1, 28, 28, 1)
    return model.predict(x, verbose=0)[0]


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="✏️", layout="wide")

with st.sidebar:
    st.header("About")
    st.write(
        "This app recognises a single handwritten digit (0–9). "
        "Draw one on the canvas or upload a picture of one, and the model will predict which digit it is."
    )
    st.markdown(f"**Model:** {MODEL_NAME}  \n**Validation accuracy:** {MODEL_ACCURACY}  \n**Trained on:** MNIST (Kaggle)")
    st.subheader("Tips")
    st.markdown(
        "- Draw **one** digit, large and centred\n"
        "- Use the bin icon above the canvas to clear it\n"
        "- For photos: dark ink on light paper, cropped close to the digit"
    )

st.title("✏️ Handwritten Digit Recognizer")
st.caption("Group project · Section 6: Application")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH.name}`. Put the trained model in the `model/` folder.")
    st.stop()
model = load_model(str(MODEL_PATH))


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
    if confidence < LOW_CONFIDENCE:
        st.warning("The model is not sure about this one. Try a larger, clearer digit.")

    st.markdown("**How sure the model is about each digit**")
    chart = pd.DataFrame({"Probability (%)": np.asarray(probs) * 100}, index=[str(d) for d in range(10)])
    chart.index.name = "Digit"
    st.bar_chart(chart, height=220)

    with st.expander("What the model sees (28 × 28 after preprocessing)"):
        seen = Image.fromarray((x[0, :, :, 0] * 255).astype("uint8")).resize((140, 140), Image.NEAREST)
        st.image(seen)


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
            return_image_data=True,      # send the drawing back as an RGBA image
            key="canvas",
        )
    data = canvas.image_data
    # Something counts as drawn when the canvas has dark pixels on it
    drawn = data is not None and (data[:, :, 3] > 0).any() and (data[:, :, :3] < 200).any()
    with right:
        show_prediction(Image.fromarray(data.astype("uint8"), "RGBA") if drawn else None,
                        "Draw a digit on the canvas to see the prediction.")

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
        show_prediction(image, "Upload a picture of a digit to see the prediction.")
