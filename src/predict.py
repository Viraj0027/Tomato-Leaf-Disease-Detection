"""Predict the disease in one or more photos.

Example: python src/predict.py leaf1.jpg leaf2.jpg
"""
import argparse

import tensorflow as tf

from preprocess import CLASS_NAMES, IMG_SIZE, load_image

# Below this score we answer "Not sure". 0.70 is a hand-picked value, not a tuned one,
# and the model can still be wrong with a higher score.
MIN_CONFIDENCE = 0.70


def predict(model, image):
    """Return (answer, {disease: score}) for one RGB photo with pixel values 0-255."""
    image = tf.image.resize(image, IMG_SIZE)
    scores = model.predict(image[None], verbose=0)[0]
    best = int(scores.argmax())
    answer = CLASS_NAMES[best] if scores[best] >= MIN_CONFIDENCE else "Not sure"
    return answer, {name: float(s) for name, s in zip(CLASS_NAMES, scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default="models/final_model.keras")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    for path in args.images:
        answer, scores = predict(model, load_image(path))
        details = ", ".join(f"{name} {score:.1%}" for name, score in scores.items())
        print(f"{path}: {answer} ({details})")


if __name__ == "__main__":
    main()
