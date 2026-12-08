from pathlib import Path
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results"
OUTPUT.mkdir(exist_ok=True)

model = YOLO(str(ROOT / "model" / "asha.pt"))
checkpoint = model.ckpt

history = checkpoint.get("train_results")

if not history:
    raise ValueError("Training history unavailable")

df = pd.DataFrame(history)
df.columns = df.columns.str.strip()
df.to_csv(OUTPUT / "training_results.csv", index=False)

metadata = {
    "model": "YOLO11n",
    "task": model.task,
    "classes": model.names,
    "training_arguments": checkpoint.get("train_args"),
    "validation_metrics": checkpoint.get("train_metrics"),
    "dataset_status": "Original dataset unavailable",
    "evaluation_status": "Historical validation metrics only"
}

with open(OUTPUT / "model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4, default=str)

epochs = df["epoch"] if "epoch" in df.columns else range(1, len(df) + 1)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = [
    ("metrics/precision(B)", "Precision", "#2563eb"),
    ("metrics/recall(B)", "Recall", "#16a34a"),
    ("metrics/mAP50(B)", "mAP@50", "#9333ea"),
    ("metrics/mAP50-95(B)", "mAP@50-95", "#ea580c")
]

for ax, (column, title, color) in zip(axes.flat, metrics):
    ax.plot(epochs, df[column], color=color, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)

fig.suptitle("CottonVision AI - Training Performance")
plt.tight_layout()
plt.savefig(OUTPUT / "training_metrics.png", dpi=200)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, loss in zip(axes, ["box_loss", "cls_loss", "dfl_loss"]):
    ax.plot(epochs, df[f"train/{loss}"], label="Training")
    ax.plot(epochs, df[f"val/{loss}"], label="Validation")
    ax.set_title(loss.replace("_", " ").title())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.25)

fig.suptitle("CottonVision AI - Loss Analysis")
plt.tight_layout()
plt.savefig(OUTPUT / "training_losses.png", dpi=200)
plt.close()

print("=" * 60)
print("TRAINING ANALYSIS COMPLETED")
print("=" * 60)
print("Recorded epochs:", len(df))
print("Model classes:", model.names)

for key, value in checkpoint.get("train_metrics", {}).items():
    print(f"{key}: {value}")

print("\nGenerated files:")

for file in OUTPUT.iterdir():
    print(file.name)

print("=" * 60)
