# Handwritten Digit Recognizer: Streamlit app (Section 6)

Draw a digit or upload a picture of one, and the trained model says which digit it is, with a confidence score.

A switch at the top of the page chooses which model makes the prediction: the ANN (default) or the CNN.

## Files
| File | What it is |
|---|---|
| `app.py` | The Streamlit app (user interface + prediction) |
| `image_preprocessing.py` | Set 2's `preprocess_user_image()`: turns any image into the 28 × 28 MNIST format |
| `photo_cleanup.py` | Cleans up uploaded photos first: evens out lighting and shadows, removes ruled lines and specks, thickens thin pen strokes |
| `model/ann_mnist_model.keras` | Set 3's trained ANN (97.80% validation accuracy) |
| `model/cnn_mnist_model.keras` | Set 4's trained CNN (99.52% validation accuracy) |
| `requirements.txt` | Python packages Streamlit Cloud installs |

## Run on your own computer
Needs Python 3.10–3.13 (TensorFlow does not support newer versions yet).
```
pip install -r requirements.txt
streamlit run app.py
```

## Put it on Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. Go to share.streamlit.io, sign in with GitHub and click **Create app**.
3. Pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose Python **3.12**, then **Deploy**.

The first start takes a few minutes while TensorFlow installs.
