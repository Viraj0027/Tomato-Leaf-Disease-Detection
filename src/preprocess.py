"""Shared data code: class names, image loading, and the train/field image lists."""
import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd
import tensorflow as tf

CLASS_NAMES = ["Early Blight", "Late Blight", "Septoria Leaf Spot"]
PLANTVILLAGE_FOLDERS = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
]
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
IMAGE_TYPES = (".jpg", ".jpeg", ".png")
SPLIT_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/"

# Words in a file name that contradict the folder label. Used only by clean_field_images().
# These rules were fixed from file names alone, without looking at model predictions.
CONFLICTING_NAMES = [
    r"septoria|late.?blight|mold|gray.?leaf|canker|bacterial|potato|bean",
    r"early.?blight|septoria|mold|canker|bacterial|potato|bean",
    r"blight|^EB_|mold|canker|bacterial|potato|bean",
]


def load_image(path, label=None):
    """Read one image and resize it. Pixels stay 0-255; the model rescales them itself."""
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return image if label is None else (image, label)


def create_dataset(df, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (df["image"].to_numpy(dtype=str), df["label"].to_numpy(dtype="int32"))
    )
    if training:
        ds = ds.shuffle(len(df), seed=SEED)
    return (
        ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )


def plantvillage_split(train_dir, split):
    """List PlantVillage images in the published 'train' or 'test' split.

    We use the published 'test' split as our validation set.
    """
    train_dir = Path(train_dir)
    split_file = train_dir.parent / f"color_{split}.txt"
    if not split_file.exists():
        urllib.request.urlretrieve(SPLIT_URL + split_file.name, split_file)

    rows = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        folder, name = Path(line.strip()).parts[-2:] if line.strip() else ("", "")
        if folder in PLANTVILLAGE_FOLDERS and (train_dir / folder / name).is_file():
            rows.append((str(train_dir / folder / name), PLANTVILLAGE_FOLDERS.index(folder)))
    if not rows:
        raise SystemExit(f"No PlantVillage images found in {train_dir}. See README, step 2.")
    return pd.DataFrame(rows, columns=["image", "label"])


def field_images(field_dir):
    """List field images. Folders are matched by disease name; other classes are skipped."""
    rows = []
    for folder in sorted(p for p in Path(field_dir).iterdir() if p.is_dir()):
        name = folder.name.lower().replace(" ", "_")
        label = next(
            (i for i, key in enumerate(["early", "late_blight", "sept"]) if key in name), None
        )
        if label is None:
            continue
        for file in sorted(folder.iterdir()):
            if file.suffix.lower() in IMAGE_TYPES:
                rows.append((str(file), label))
    if not rows:
        raise SystemExit(f"No field images found in {field_dir}. See README, step 2.")
    return pd.DataFrame(rows, columns=["image", "label"]).sort_values(["label", "image"], ignore_index=True)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_field_images(df):
    """Keep one copy of each file and drop files with contradictory labels.

    A group of identical files is dropped if it appears under two diseases, or if any
    of its file names mentions a different disease or crop.
    """
    df = df.assign(hash=df["image"].map(file_hash))
    keep = []
    for _, group in df.groupby("hash"):
        label = group["label"].iloc[0]
        conflict = any(
            re.search(CONFLICTING_NAMES[label], Path(p).name, re.IGNORECASE)
            for p in group["image"]
        )
        if group["label"].nunique() == 1 and not conflict:
            keep.append(group.index[0])
    return df.loc[sorted(keep)].drop(columns="hash").reset_index(drop=True)
