from flask import Flask, request, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load the trained model
# model = tf.keras.models.load_model("cnn_model_1.h5")
model = tf.keras.models.load_model("multibranch_model_1.h5")

# Updated class labels for Diabetic Retinopathy (DR)
class_labels = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

# Create upload folder if it doesn’t exist
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    all_confidences = None
    image_url = None
    file_name = None

    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", error="No file uploaded.")

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", error="Empty file name.")

        try:
            # Save the uploaded file
            file_name = file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file_name)
            file.save(filepath)
            image_url = filepath

            # Preprocess the image
            img = Image.open(filepath).convert("RGB")
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict using the model
            preds = model.predict(img_array)[0]

            # Convert confidences to readable format
            all_confidences = {
                class_labels[i]: float(preds[i]) for i in range(len(class_labels))
            }

            pred_class = np.argmax(preds)
            prediction = class_labels[pred_class]
            confidence = float(preds[pred_class])

        except Exception as e:
            return render_template("index.html", error=f"Error: {str(e)}")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        all_confidences=all_confidences,
        image_url=image_url,
        file_name=file_name,
    )


if __name__ == "__main__":
    app.run(debug=True)
