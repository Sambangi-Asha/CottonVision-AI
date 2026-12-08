from pathlib import Path
from functools import lru_cache
from collections import Counter
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "asha.pt"

SPECIES = {
    0: "Gossypium arboreum",
    1: "Gossypium barbadense",
    2: "Gossypium herbaceum",
    3: "Gossypium hirsutum"
}

COLORS = {
    0: "#22C55E",
    1: "#3B82F6",
    2: "#F59E0B",
    3: "#A855F7"
}


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    return YOLO(str(MODEL_PATH))


def predict_image(image, confidence=0.25):

    if not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence threshold")

    model = load_model()
    image = image.convert("RGB")

    result = model.predict(
        source=image,
        conf=confidence,
        imgsz=640,
        iou=0.45,
        agnostic_nms=True,
        verbose=False
    )[0]
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    font_size = max(14, int(image.width * 0.025))

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    detections = []
    counts = Counter()

    for box in result.boxes:

        class_id = int(box.cls.item())
        score = float(box.conf.item())

        x1, y1, x2, y2 = [
            int(v) for v in box.xyxy[0].tolist()
        ]

        species = SPECIES.get(class_id, "Unknown")
        color = COLORS.get(class_id, "#FFFFFF")

        counts[species] += 1

        label = f"{species} {score:.1%}"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=max(2, image.width // 200)
        )

        bbox = draw.textbbox((0, 0), label, font=font)

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        label_y = max(0, y1 - text_height - 10)
        label_x = max(0, min(x1, image.width - text_width - 10))

        draw.rectangle(
            (
                label_x,
                label_y,
                label_x + text_width + 10,
                label_y + text_height + 10
            ),
            fill=color
        )

        draw.text(
            (label_x + 5, label_y + 5 - bbox[1]),
            label,
            fill="black",
            font=font
        )

        detections.append({
            "species": species,
            "confidence": round(score * 100, 2),
            "bounding_box": [x1, y1, x2, y2]
        })

    return {
        "annotated_image": annotated,
        "detections": detections,
        "species_counts": dict(counts),
        "total_objects": len(detections)
    }


if __name__ == "__main__":

    model = load_model()

    print("=" * 60)
    print("COTTONVISION AI - MODEL READY")
    print("=" * 60)
    print("Model:", MODEL_PATH.name)
    print("Task:", model.task)

    print("\nSupported species:")

    for class_id, species in SPECIES.items():
        print(f"{class_id}: {species}")

    print("\nPrediction module loaded successfully.")
    print("=" * 60)