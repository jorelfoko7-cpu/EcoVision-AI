import os
import json
import base64

import cv2
import numpy as np
import tensorflow as tf

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

#FLASK CONFIGURATION

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

MODEL_PATH = "models/waste_model.keras"

CLASS_PATH = "models/class_names.json"

IMAGE_SIZE = (224, 224)

#WASTE DISPOSAL INSTRUCTIONS

DISPOSAL_INSTRUCTIONS = {

    "Plastic": {
        "instruction": "Recycle: Plastic Bin",
        "bin": "Recycling Bin",
        "color": "#168bff"
    },

    "Metal": {
        "instruction": "Recycle: Metal Bin",
        "bin": "Recycling Bin",
        "color": "#168bff"
    },

    "Paper": {
        "instruction": "Recycle: Paper Bin",
        "bin": "Recycling Bin",
        "color": "#168bff"
    },

    "Organic": {
        "instruction": "Compost: Organic Bin",
        "bin": "Composting Bin",
        "color": "#35d96b"
    },

    "Other": {
        "instruction": "Dispose: General Waste Bin",
        "bin": "General Waste Bin",
        "color": "#89929d"
    }

}

# LOAD MODEL

model = None

class_names = []


def load_waste_model():

    global model, class_names

    if not os.path.exists(MODEL_PATH):

        print("WARNING: Trained model not found.")

        print("Run: python train_model.py")

        return

    if not os.path.exists(CLASS_PATH):

        print("WARNING: Class names file not found.")

        return

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    with open(
        CLASS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        class_names = json.load(file)

    print("Waste classification model loaded.")

    print("Available classes:", class_names)


load_waste_model()

#IMAGE PREPROCESSING

def preprocess_image(image):

    if image is None:
        raise ValueError("Invalid image.")

    resized = cv2.resize(
        image,
        IMAGE_SIZE
    )

    rgb_image = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    normalized = tf.keras.applications.mobilenet_v2.preprocess_input(
        rgb_image.astype(np.float32)
    )

    prepared = np.expand_dims(
        normalized,
        axis=0
    )

    return prepared

# WASTE CLASSIFICATION

def detect_and_classify(image):

    if model is None:

        raise RuntimeError(
            "Model is not trained. Run python train_model.py first."
        )

    processed_image = preprocess_image(
        image
    )

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    category = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index]
    )

    all_predictions = []

    for index, score in enumerate(predictions):

        all_predictions.append({

            "category": class_names[index],

            "confidence": round(
                float(score) * 100,
                2
            )

        })

    all_predictions.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return category, confidence, all_predictions

# DRAW RESULT ON IMAGE

def annotate_image(image, category, confidence):

    output = image.copy()

    height, width = output.shape[:2]

    color = (40, 230, 70)

    label = (
        f"{category} "
        f"({confidence * 100:.1f}%)"
    )

    cv2.rectangle(
        output,
        (10, 10),
        (width - 10, height - 10),
        color,
        3
    )

    cv2.rectangle(
        output,
        (10, 10),
        (min(width - 10, 360), 55),
        color,
        -1
    )

    cv2.putText(
        output,
        label,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    success, encoded_image = cv2.imencode(
        ".jpg",
        output
    )

    if not success:

        raise ValueError(
            "Could not encode processed image."
        )

    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return image_base64

# HOME PAGE

@app.route("/")
def home():

    return render_template("index.html")

# CLASSIFICATION API

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    if model is None:

        return jsonify({

            "error": (
                "The AI model has not been trained yet. "
                "Run python train_model.py first."
            )

        }), 503

    uploaded_file = request.files.get(
        "waste_image"
    )

    if uploaded_file is None:

        return jsonify({

            "error": "Please provide an image."

        }), 400

    image_bytes = uploaded_file.read()

    if not image_bytes:

        return jsonify({

            "error": "The uploaded image is empty."

        }), 400

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        return jsonify({

            "error": "The uploaded file is not a valid image."

        }), 400

    try:

        category, confidence, predictions = detect_and_classify(
            image
        )

        if category not in DISPOSAL_INSTRUCTIONS:

            category = "Other"

        instructions = DISPOSAL_INSTRUCTIONS[
            category
        ]

        annotated_image = annotate_image(
            image,
            category,
            confidence
        )

        return jsonify({

            "success": True,

            "category": category,

            "confidence": round(
                confidence * 100,
                2
            ),

            "instruction": instructions["instruction"],

            "bin": instructions["bin"],

            "color": instructions["color"],

            "predictions": predictions,

            "annotated_image": (
                "data:image/jpeg;base64,"
                + annotated_image
            )

        })

    except Exception as error:

        app.logger.exception(
            "Waste classification failed."
        )

        return jsonify({

            "error": str(error)

        }), 500

    # ERROR HANDLING

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "error": "Image size must not exceed 8 MB."

    }), 413

# START APPLICATION

if __name__ == "_main_":
    print("starting Flask server...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )

    print("TEST : LE FICHIER ARRIVE À LA FIN")

if __name__ == "__main__":
    print("TEST : FLASK VA DEMARRER")
    app.run(host="127.0.0.1", port=5000, debug=True)