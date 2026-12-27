"""Train the baseline (first version) classifier: first the new head, then fine-tune the last MobileNetV2 layers.

Example: python src/train.py --train-dir Dataset/PlantVillage
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

from preprocess import CLASS_NAMES, IMG_SIZE, SEED, create_dataset, plantvillage_split


def build_model():
    """Our own small classifier on top of an ImageNet-pretrained MobileNetV2."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def fit(model, learning_rate, epochs, train_ds, val_ds, class_weight):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=[stop],
    )
    return model.evaluate(val_ds, verbose=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default="Dataset/PlantVillage")
    parser.add_argument("--out", default="outputs/baseline_model.keras")
    parser.add_argument("--epochs", type=int, default=10, help="epochs for the new head")
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    train_df = plantvillage_split(args.train_dir, "train")
    val_df = plantvillage_split(args.train_dir, "test")
    assert not set(train_df["image"]) & set(val_df["image"]), "train/validation overlap"
    print(f"Training images: {len(train_df)}, validation images: {len(val_df)}")

    train_ds = create_dataset(train_df, training=True)
    val_ds = create_dataset(val_df)
    labels = np.arange(len(CLASS_NAMES))
    weights = compute_class_weight("balanced", classes=labels, y=train_df["label"])
    class_weight = {int(i): float(w) for i, w in zip(labels, weights)}

    model, base = build_model()
    head_loss, head_acc = fit(model, 1e-3, args.epochs, train_ds, val_ds, class_weight)
    head_weights = model.get_weights()
    print(f"Head only:  validation accuracy {head_acc:.4f}, loss {head_loss:.4f}")

    # Unfreeze the last 30 layers, but keep BatchNorm frozen so its statistics stay stable.
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)
    tuned_loss, tuned_acc = fit(
        model, 1e-5, args.fine_tune_epochs, train_ds, val_ds, class_weight
    )
    print(f"Fine-tuned: validation accuracy {tuned_acc:.4f}, loss {tuned_loss:.4f}")

    if head_loss <= tuned_loss:
        model.set_weights(head_weights)
        print("Fine-tuning did not help; keeping the head-only model.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
