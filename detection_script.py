import os
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw

def load_and_preprocess(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert("RGB").resize(target_size)
    img_array = np.array(img)
    return img, img_array

def main(args):
    # Load model
    model = load_model(args.model)
    class_names = args.classes.split(",")

    # Ensure output and logs directories exist
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.logs, exist_ok=True)

    # Collect images
    image_paths = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(".jpg")]

    # Preprocess all images into a batch
    imgs, arrays = [], []
    for path in image_paths:
        img, arr = load_and_preprocess(path)
        imgs.append((path, img))
        arrays.append(arr)

    arrays = np.stack(arrays)  # shape: (N, 224, 224, 3)

    # Run inference in one batch
    preds = model.predict(arrays, verbose=1)

    results = []
    for (path, img), pred in zip(imgs, preds):
        pred_idx = np.argmax(pred)
        label = class_names[pred_idx]
        confidence = float(np.max(pred))

        detection = {
            "file": os.path.basename(path),
            "label": label,
            "confidence": confidence
        }

        # Annotate and save image if above threshold
        if confidence >= args.confidence:
            draw = ImageDraw.Draw(img)
            text = f"{label} ({confidence:.2f})"
            draw.text((10, 10), text, fill="red")
            img.save(os.path.join(args.output, os.path.basename(path)))

        results.append(detection)

    # Save detections to JSON inside logs folder
    log_path = os.path.join(args.logs, "detections.json")
    with open(log_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Processed {len(results)} images.")
    print(f"Annotated images saved to: {args.output}/")
    print(f"Detections log saved to: {log_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hand Detection Script")
    parser.add_argument("--input", default="./test_images", help="Input folder with .jpg images")
    parser.add_argument("--output", default="./output", help="Output folder for annotated images")
    parser.add_argument("--logs", default="./logs", help="Logs folder for JSON detections")
    parser.add_argument("--model", default="./hand_classifier.keras", help="Path to trained Keras model (.h5 or SavedModel or .keras)")
    parser.add_argument("--classes", default="bare_hand, gloved_hand", help="Comma-separated class names")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()
    main(args)