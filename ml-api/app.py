import io
import math
import pickle
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


ROOT_DIR = Path(__file__).resolve().parents[1]
LEGACY_PROJECT_DIR = ROOT_DIR / "precision-agriculture-using-machine-learning"
sys.path.insert(0, str(LEGACY_PROJECT_DIR))

from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
from utils.model import ResNet9


DISEASE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


class PlainTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        text = data.strip()
        if text:
            self.parts.append(text)


def plain_text(markup):
    parser = PlainTextParser()
    parser.feed(markup)
    return "\n".join(parser.parts)


def load_models():
    crop_model_path = LEGACY_PROJECT_DIR / "models" / "RandomForest.pkl"
    disease_model_path = LEGACY_PROJECT_DIR / "models" / "plant_disease_model.pth"

    with crop_model_path.open("rb") as model_file:
        crop_model = pickle.load(model_file)

    disease_model = ResNet9(3, len(DISEASE_CLASSES))
    disease_model.load_state_dict(
        torch.load(disease_model_path, map_location=torch.device("cpu"))
    )
    disease_model.eval()
    return crop_model, disease_model


crop_model, disease_model = load_models()
fertilizer_data = pd.read_csv(LEGACY_PROJECT_DIR / "Data" / "fertilizer.csv")
image_transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
CORS(app, resources={r"/api/*": {"origins": "*"}})


def numeric_values(payload, field_names):
    values = {}
    for field in field_names:
        value = payload.get(field)
        if value is None or value == "":
            raise ValueError(f"'{field}' is required.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"'{field}' must be a number.")
        if not math.isfinite(number):
            raise ValueError(f"'{field}' must be a finite number.")
        values[field] = number
    return values


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/crop/recommend")
def recommend_crop():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    fields = [
        "nitrogen",
        "phosphorous",
        "potassium",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    ]
    try:
        values = numeric_values(payload, fields)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    model_input = np.array([[values[field] for field in fields]])
    prediction = str(crop_model.predict(model_input)[0])
    return jsonify({"crop": prediction})


@app.post("/api/fertilizer/recommend")
def recommend_fertilizer():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    crop_name = str(payload.get("crop", "")).strip()
    if not crop_name:
        return jsonify({"error": "'crop' is required."}), 400

    try:
        values = numeric_values(payload, ["nitrogen", "phosphorous", "potassium"])
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    crop_rows = fertilizer_data[
        fertilizer_data["Crop"].str.casefold() == crop_name.casefold()
    ]
    if crop_rows.empty:
        available_crops = sorted(fertilizer_data["Crop"].dropna().unique().tolist())
        return jsonify(
            {
                "error": "Unknown crop.",
                "available_crops": available_crops,
            }
        ), 400

    recommended = crop_rows.iloc[0]
    differences = {
        "nitrogen": float(recommended["N"]) - values["nitrogen"],
        "phosphorous": float(recommended["P"]) - values["phosphorous"],
        "potassium": float(recommended["K"]) - values["potassium"],
    }
    nutrient = max(differences, key=lambda key: abs(differences[key]))
    code = {
        ("nitrogen", True): "NHigh",
        ("nitrogen", False): "Nlow",
        ("phosphorous", True): "PHigh",
        ("phosphorous", False): "Plow",
        ("potassium", True): "KHigh",
        ("potassium", False): "Klow",
    }[(nutrient, differences[nutrient] < 0)]

    return jsonify(
        {
            "crop": str(recommended["Crop"]),
            "nutrient": nutrient,
            "level": "high" if differences[nutrient] < 0 else "low",
            "recommendation": plain_text(fertilizer_dic[code]),
        }
    )


@app.post("/api/disease/predict")
def predict_disease():
    image_file = request.files.get("image")
    if image_file is None:
        return jsonify({"error": "Upload a leaf photo using the 'image' field."}), 400

    try:
        image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    image_tensor = image_transform(image).unsqueeze(0)
    with torch.inference_mode():
        prediction_index = int(torch.argmax(disease_model(image_tensor), dim=1).item())

    label = DISEASE_CLASSES[prediction_index]
    crop_name, disease_name = label.split("___", 1)
    return jsonify(
        {
            "label": label,
            "crop": crop_name.replace("_", " "),
            "disease": disease_name.replace("_", " "),
            "healthy": disease_name.casefold() == "healthy",
            "details": plain_text(disease_dic[label]),
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Image size must be 8 MB or smaller."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
