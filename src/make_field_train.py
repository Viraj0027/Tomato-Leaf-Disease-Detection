"""Pick PlantDoc photos that are safe to train on, and write them to a CSV.

Many PlantDoc photos are also inside the field TEST dataset. Training on those would make
the test score look better than it is, so every PlantDoc photo that resembles any test
photo (also when flipped or rotated) is left out.

Example: python src/make_field_train.py --plantdoc Dataset/PlantDoc --field-dir Dataset/Field_Raw
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

from preprocess import CLASS_NAMES, CONFLICTING_NAMES, field_images

# Checked by eye: pairs at 0.92 and above were the same photo, pairs at 0.84 and below were not.
MAX_SIMILARITY = 0.80
MAX_HASH_MATCH = 75  # out of 256 differing bits; unrelated photos differ by about 90 or more
FOLDS = 3


def read(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(image.resize((224, 224)), dtype="float32")


def views(image):
    return [np.rot90(v, k) for v in (image, image[:, ::-1]) for k in range(4)]


def difference_hash(image):
    grey = Image.fromarray(image.astype("uint8")).convert("L").resize((17, 16))
    grey = np.asarray(grey, dtype="int16")
    return (grey[:, 1:] > grey[:, :-1]).ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantdoc", default="Dataset/PlantDoc")
    parser.add_argument("--field-dir", default="Dataset/Field_Raw")
    parser.add_argument("--out", default="Dataset/field_train.csv")
    args = parser.parse_args()

    # PlantDoc comes as train/ and test/ folders; we use both, because we test on other data.
    parts = [Path(args.plantdoc) / name for name in ("train", "test")]
    parts = [p for p in parts if p.is_dir()] or [Path(args.plantdoc)]
    df = pd.concat([field_images(p) for p in parts], ignore_index=True)
    test = field_images(args.field_dir)
    network = tf.keras.applications.MobileNetV2(
        include_top=False, pooling="avg", input_shape=(224, 224, 3)
    )

    def features(images):
        f = network.predict(np.stack(images) / 127.5 - 1, batch_size=64, verbose=0)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    photos = [read(p) for p in df["image"]]
    test_photos = [read(p) for p in test["image"]]
    test_features = features(test_photos)
    test_hashes = np.stack([difference_hash(t) for t in test_photos])

    similarity = np.zeros(len(df))
    hash_distance = np.full(len(df), 256)
    for k in range(8):
        turned = [views(p)[k] for p in photos]
        similarity = np.maximum(similarity, (features(turned) @ test_features.T).max(axis=1))
        nearest = [(test_hashes != difference_hash(t)).sum(axis=1).min() for t in turned]
        hash_distance = np.minimum(hash_distance, nearest)
    overlap = (similarity >= MAX_SIMILARITY) | (hash_distance <= MAX_HASH_MATCH)
    conflict = np.array(
        [bool(re.search(CONFLICTING_NAMES[y], Path(p).name.split("__")[-1], re.IGNORECASE))
         for p, y in zip(df["image"], df["label"])]
    )
    print(f"PlantDoc: {len(df)} photos, {overlap.sum()} also in the test data, "
          f"{(conflict & ~overlap).sum()} more with a contradictory file name")

    keep = ~(overlap | conflict)
    kept = df[keep].reset_index(drop=True)
    own = features([p for p, k in zip(photos, keep) if k])

    # Put look-alike photos in the same fold, so a fold never checks a copy of a training photo.
    group = np.arange(len(kept))
    for i, j in zip(*np.where(np.triu(own @ own.T, 1) > 0.85)):
        group[group == group[j]] = group[i]
    kept["fold"] = 0
    rng = np.random.default_rng(42)
    for label in range(len(CLASS_NAMES)):
        rows = np.where(kept["label"] == label)[0]
        sizes = np.zeros(FOLDS, int)
        for g in rng.permutation(np.unique(group[rows])):
            members = rows[group[rows] == g]
            fold = sizes.argmin()
            kept.loc[members, "fold"] = fold
            sizes[fold] += len(members)
    kept.to_csv(args.out, index=False)
    print(kept.groupby(["label", "fold"]).size().unstack())
    print(f"Saved {len(kept)} training photos to {args.out}")


if __name__ == "__main__":
    main()
