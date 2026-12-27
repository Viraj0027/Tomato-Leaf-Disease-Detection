"""Test the model on field photos and save the scores, confusion matrix and mistakes.

Example: python src/evaluate.py --field-dir Dataset/Field_Test --out outputs/field_test
Add --clean to remove duplicate files and files with contradictory labels first.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from preprocess import CLASS_NAMES, clean_field_images, create_dataset, field_images, load_image


def save_mistakes(wrong, path):
    """Show up to two mistakes per disease (random, but the same every run)."""
    if wrong.empty:
        return
    samples = wrong.groupby("actual", group_keys=False).sample(frac=1, random_state=42)
    samples = samples.groupby("actual").head(2)
    fig, axes = plt.subplots(3, 2, figsize=(9, 13))
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, samples.itertuples()):
        ax.imshow(load_image(row.image).numpy().astype("uint8"))
        ax.set_title(
            f"Actual: {row.actual}\nPredicted: {row.predicted} ({row.confidence:.0%})", color="red"
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/final_model.keras")
    parser.add_argument("--field-dir", default="Dataset/Field_Test")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--out", default="outputs/field_test")
    args = parser.parse_args()

    df = field_images(args.field_dir)
    found = len(df)
    if args.clean:
        df = clean_field_images(df)
    print(f"Testing on {len(df)} of {found} field images")

    model = tf.keras.models.load_model(args.model)
    probabilities = model.predict(create_dataset(df), verbose=0)
    predicted = probabilities.argmax(axis=1)

    labels = list(range(len(CLASS_NAMES)))
    options = dict(labels=labels, target_names=CLASS_NAMES, zero_division=0)
    print(classification_report(df["label"], predicted, digits=4, **options))
    report = classification_report(df["label"], predicted, output_dict=True, **options)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = df.assign(
        actual=[CLASS_NAMES[i] for i in df["label"]],
        predicted=[CLASS_NAMES[i] for i in predicted],
        confidence=probabilities.max(axis=1),
        correct=df["label"].to_numpy() == predicted,
    ).drop(columns="label")
    # Save paths relative to the field folder so the CSV has no personal folder names.
    relative = results["image"].map(lambda p: Path(p).relative_to(args.field_dir).as_posix())
    results.assign(image=relative).to_csv(out / "predictions.csv", index=False)

    summary = {
        "images_found": found,
        "images_tested": len(df),
        "cleaned": args.clean,
        "correct": int(results["correct"].sum()),
        "accuracy": float(results["correct"].mean()),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in CLASS_NAMES},
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ConfusionMatrixDisplay.from_predictions(
        df["label"], predicted, labels=labels, display_labels=CLASS_NAMES,
        cmap="Blues", xticks_rotation=20,
    )
    plt.title("Field test confusion matrix")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close()
    save_mistakes(results[~results["correct"]], out / "mistakes.png")
    print(f"Accuracy {summary['accuracy']:.2%}. Files saved in {out}")


if __name__ == "__main__":
    main()
