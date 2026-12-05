"""Train a frozen VGG16 baseline and evaluate every held-out image."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

CLASSES = ("crack", "dent")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".tif", ".tiff"}


def inventory(data):
    """Record inputs and reject exact duplicates across splits before training."""
    rows, seen = [], {}
    for split in ("train", "valid", "test"):
        folder = Path(data) / split
        if not folder.is_dir():
            raise ValueError(f"Missing split: {folder}")
        if {p.name for p in folder.iterdir() if p.is_dir()} != set(CLASSES):
            raise ValueError(f"{folder} must contain exactly crack/ and dent/ directories")
        for label in CLASSES:
            images = sorted(p for p in (folder / label).rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
            if not images:
                raise ValueError(f"No images in {folder / label}")
            for path in images:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen and seen[digest] != split:
                    raise ValueError(f"Exact duplicate across {seen[digest]} and {split}: {path}")
                seen[digest] = split
                rows.append({"path": path.relative_to(data).as_posix(), "split": split,
                             "label": label, "sha256": digest})
    return rows


def run(data, output, epochs=5, batch_size=32, seed=42):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    data, output = Path(data), Path(output)
    manifest = inventory(data)
    # One directory per run protects previous artifacts.
    output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import tensorflow as tf
    import matplotlib.pyplot as plt
    from tensorflow import keras
    from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    generators = {}
    for split in ("train", "valid", "test"):
        generators[split] = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
            data / split, classes=list(CLASSES), target_size=(224, 224),
            batch_size=batch_size, class_mode="binary", shuffle=(split == "train"), seed=seed)
    base = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    # Retain the course classifier head to isolate the preprocessing/evaluation fixes.
    classifier = keras.Sequential([
        base, keras.layers.Flatten(), keras.layers.Dense(512, activation="relu"),
        keras.layers.Dropout(0.3), keras.layers.Dense(512, activation="relu"),
        keras.layers.Dropout(0.3), keras.layers.Dense(1, activation="sigmoid")])
    classifier.compile(optimizer=keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    checkpoint = output / "classifier.keras"
    history = classifier.fit(generators["train"], validation_data=generators["valid"], epochs=epochs,
        callbacks=[keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True)])
    classifier = keras.models.load_model(checkpoint)
    test = generators["test"]
    test.reset()
    metrics = classifier.evaluate(test, return_dict=True)  # No floor-divided steps.
    test.reset()
    probabilities = classifier.predict(test).reshape(-1)
    truth = test.classes
    if len(probabilities) != test.samples:
        raise RuntimeError("Prediction count differs from test image count")
    predicted = (probabilities >= 0.5).astype(int)
    confusion = np.zeros((2, 2), dtype=int)
    np.add.at(confusion, (truth, predicted), 1)
    per_class = {}
    for i, label in enumerate(CLASSES):
        tp = int(confusion[i, i]); support = int(confusion[i].sum())
        precision = tp / int(confusion[:, i].sum()) if confusion[:, i].sum() else 0.0
        recall = tp / support if support else 0.0
        per_class[label] = {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": support}
    report = {"status": "fresh_run", "test_count": test.samples,
        "metrics": {k: float(v) for k, v in metrics.items()},
        "confusion_matrix": confusion.tolist(), "matrix_order": list(CLASSES),
        "matrix_axes": "rows=true, columns=predicted", "per_class": per_class,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / 2,
        "class_indices": test.class_indices, "threshold": 0.5,
        "checkpoint_selection": "minimum validation loss", "seed": seed,
        "epochs": epochs, "batch_size": batch_size, "preprocessing": "vgg16.preprocess_input",
        "python": platform.python_version(),
        "versions": {p: importlib.metadata.version(p) for p in ("tensorflow", "keras", "numpy", "pillow")}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "history.json").write_text(json.dumps({k: [float(v) for v in values] for k, values in history.history.items()}, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "true_label", "predicted_label", "p_dent"])
        for path, actual, pred, prob in zip(test.filenames, truth, predicted, probabilities):
            writer.writerow([path, CLASSES[int(actual)], CLASSES[int(pred)], float(prob)])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        for prefix, label in (("", "Training"), ("val_", "Validation")):
            ax.plot(range(1, len(history.history[metric])+1), history.history[prefix+metric], label=label)
        ax.set(xlabel="Epoch", ylabel=metric.title()); ax.legend()
    fig.tight_layout(); fig.savefig(output / "learning_curves.png", dpi=150); plt.close(fig)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(args.data, args.output, args.epochs, args.batch_size)
