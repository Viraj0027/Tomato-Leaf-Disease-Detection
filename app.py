"""Small web demo: upload a leaf photo and see the prediction. Run: python app.py"""
import sys
from pathlib import Path

import gradio as gr
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import predict  # noqa: E402

model = tf.keras.models.load_model(ROOT / "models" / "final_model.keras")


def classify(image):
    if image is None:
        return "Please upload a photo.", None
    return predict(model, image)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="numpy", label="Tomato leaf photo", height=380),
    outputs=[gr.Textbox(label="Answer"), gr.Label(label="Model scores", show_heading=False)],
    title="Tomato leaf disease demo",
    description=(
        "Knows only Early Blight, Late Blight and Septoria Leaf Spot. It cannot recognise a "
        "healthy leaf or any other disease. It answers \"Not sure\" when its top score is below "
        "70%. In our field test this caught 70 of 112 wrong answers but also hid 86 of 246 "
        "correct ones, so an answer can still be wrong. Not for real farm decisions."
    ),
    # File names give the dataset's label, so the audience can compare it with the answer.
    examples=[[str(p)] for p in sorted((ROOT / "examples").glob("*.jpg"))],
    example_labels=[p.stem[2:].replace("_", " ").title() for p in sorted((ROOT / "examples").glob("*.jpg"))],
    cache_examples=False,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
