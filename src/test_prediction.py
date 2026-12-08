from pathlib import Path
from PIL import Image
from predict import predict_image

ROOT = Path(__file__).resolve().parent.parent

image_path = ROOT / "images" / "test_cotton.jpg"
output_path = ROOT / "results" / "test_prediction.jpg"

image = Image.open(image_path)

result = predict_image(image, confidence=0.25)

result["annotated_image"].save(output_path)

print("=" * 60)
print("COTTONVISION AI - PREDICTION TEST")
print("=" * 60)

print("Total detected objects:", result["total_objects"])

print("\nIndividual detections:")

for i, detection in enumerate(result["detections"], 1):
    print(f"Object {i}:")
    print("  Species:", detection["species"])
    print("  Confidence:", detection["confidence"], "%")
    print("  Bounding box:", detection["bounding_box"])

print("\nSpecies-wise counts:")

for species, count in result["species_counts"].items():
    print(f"{species}: {count}")

print("\nSaved output:", output_path)
print("=" * 60)
