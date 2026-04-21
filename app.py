import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import uuid

app = Flask(__name__)
CORS(app)  # ✅ Enable CORS for client-server communication

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ Robust path fix
model_path = os.path.join(os.path.dirname(__file__), "models", "best.pt")
print("📦 Loading model from:", model_path)

model = YOLO(model_path)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # ✅ Generate unique filename keeping original extension
    extension = os.path.splitext(file.filename)[1]
    filename = f"{uuid.uuid4()}{extension}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    file.save(filepath)
    print("📂 Saved file for multi-scan:", filepath)

    # LOWER CONFIDENCE THRESHOLD (0.25) to catch multiple objects
    results = model(filepath, conf=0.25, iou=0.45)

    detections = []
    
    # Get original image dimensions for UI scaling
    img_h, img_w = results[0].orig_shape
    print(f"📊 Image Shape: {img_w}x{img_h} | Model results count: {len(results[0].boxes)}")

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            # [x1, y1, x2, y2] in pixels
            bbox = box.xyxy[0].tolist()

            detections.append({
                "class": model.names[cls],
                "confidence": round(conf, 2),
                "box": [round(x, 1) for x in bbox]
            })

    print(f"✅ Extracted {len(detections)} detection objects.")
    
    os.remove(filepath)

    return jsonify({
        "total_objects": len(detections),
        "detections": detections,
        "image_size": {"width": img_w, "height": img_h}
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)