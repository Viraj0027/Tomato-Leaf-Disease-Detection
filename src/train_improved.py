"""Train the improved model on PlantVillage plus PlantDoc field photos.

Compare settings on held-out PlantDoc photos:  python src/train_improved.py --fold 0
Train the final model on all training photos:  python src/train_improved.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import recall_score
from tensorflow.keras import layers

from preprocess import CLASS_NAMES, IMG_SIZE, SEED, create_dataset, plantvillage_split

HALF_BATCH = 16
STEPS = 40  # batches per epoch


def read_large(path, label):
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return tf.cast(tf.image.resize(image, (288, 288)), tf.uint8), label


def augment(image, label):
    """Strong changes in zoom, light and colour, to imitate phone photos taken in a field."""
    size = tf.random.uniform([], 130, 289, tf.int32)
    image = tf.image.random_crop(image, (size, size, 3))
    image = tf.image.resize(tf.cast(image, tf.float32) / 255.0, IMG_SIZE)
    image = tf.image.random_flip_up_down(tf.image.random_flip_left_right(image))
    image = tf.image.rot90(image, tf.random.uniform([], 0, 4, tf.int32))
    image = tf.image.random_brightness(image, 0.25)
    image = tf.image.random_contrast(image, 0.6, 1.4)
    image = tf.image.random_saturation(tf.clip_by_value(image, 0, 1), 0.6, 1.5)
    image = tf.image.random_hue(image, 0.04)
    if tf.random.uniform([]) < 0.3:  # blur, like a low-quality or out-of-focus photo
        small = tf.image.resize(image, (80, 80), method="area")
        image = tf.image.resize(small, IMG_SIZE)
    return tf.clip_by_value(image, 0, 1) * 255.0, label


def balanced(df):
    """Endless stream with equal numbers of each disease."""
    parts = []
    for label in range(len(CLASS_NAMES)):
        rows = df[df["label"] == label]
        ds = tf.data.Dataset.from_tensor_slices(
            (rows["image"].to_numpy(dtype=str), rows["label"].to_numpy(dtype="int32"))
        ).shuffle(len(rows), seed=SEED).repeat()
        parts.append(ds)
    return tf.data.Dataset.sample_from_datasets(parts, [1 / 3] * 3, seed=SEED)


def training_stream(pv, field):
    """Half of every batch is PlantVillage and half is field photos (if there are any)."""
    if field is None:
        ds = balanced(pv)
    else:
        ds = tf.data.Dataset.sample_from_datasets([balanced(pv), balanced(field)], [0.5, 0.5], seed=SEED)
    ds = ds.map(read_large, num_parallel_calls=6).map(augment, num_parallel_calls=6)
    ds = ds.batch(HALF_BATCH * 2)
    return ds.map(lambda x, y: (x, tf.one_hot(y, len(CLASS_NAMES)))).prefetch(2)


def build(backbone, weights):
    shape = IMG_SIZE + (3,)
    inputs = tf.keras.Input(shape)
    if backbone == "efficientnet":
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights, input_shape=shape)
        x = inputs  # EfficientNet rescales 0-255 pixels itself
    else:
        base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=shape)
        x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def fit(model, rate, epochs, stream):
    schedule = tf.keras.optimizers.schedules.CosineDecay(rate, epochs * STEPS)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(schedule, weight_decay=1e-4),
        # Label smoothing discourages 100% scores on wrong answers.
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    model.fit(stream, epochs=epochs, steps_per_epoch=STEPS, verbose=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default="Dataset/PlantVillage")
    parser.add_argument("--field-csv", default="Dataset/field_train.csv")
    parser.add_argument("--backbone", choices=["efficientnet", "mobilenet"], default="efficientnet")
    parser.add_argument("--weights", default="imagenet", help="'imagenet' or a weights file")
    parser.add_argument("--no-field", action="store_true", help="train on PlantVillage only")
    parser.add_argument("--fold", type=int, help="hold out this PlantDoc fold and score it")
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--out", default="outputs/improved_model.keras")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    pv = plantvillage_split(args.train_dir, "train")
    field = pd.read_csv(args.field_csv)
    train_field = field if args.fold is None else field[field["fold"] != args.fold]
    stream = training_stream(pv, None if args.no_field else train_field)

    model, base = build(args.backbone, args.weights)
    base.trainable = False
    fit(model, 1e-3, args.head_epochs, stream)
    # Fine-tune the later half of the network; BatchNorm layers stay frozen.
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= len(base.layers) // 2 and not isinstance(layer, layers.BatchNormalization)
    fit(model, 1e-4, args.fine_tune_epochs, stream)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.fold is not None:
        held = field if args.no_field else field[field["fold"] == args.fold]
        scores = model.predict(create_dataset(held), verbose=0)
        held = held.assign(predicted=scores.argmax(1), confidence=scores.max(1))
        held.to_csv(out.with_suffix(".csv"), index=False)
        print("HELD-OUT accuracy", (held["predicted"] == held["label"]).mean(),
              "mean recall", recall_score(held["label"], held["predicted"], average="macro"))
        return
    val = plantvillage_split(args.train_dir, "test")
    val_scores = model.predict(create_dataset(val), verbose=0)
    accuracy = float((val_scores.argmax(1) == val["label"]).mean())
    tf.keras.Model(model.inputs, model.outputs).save(out)  # without training state: smaller file
    out.with_suffix(".json").write_text(json.dumps({
        "backbone": args.backbone, "plantvillage_training_images": len(pv),
        "plantdoc_training_images": 0 if args.no_field else len(field),
        "plantvillage_validation_accuracy": accuracy}, indent=2))
    print("PlantVillage validation accuracy", accuracy, "- saved", out)


if __name__ == "__main__":
    main()
