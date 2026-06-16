# ============================================
# PLANT DISEASE DETECTOR — Flask Backend
# Transfer Learning (MobileNetV2) version
# ============================================

import os
import json
import numpy as np

from flask import Flask, render_template, request
from PIL import Image
import tensorflow as tf

# ============================================
# FLASK APP
# ============================================

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ============================================
# LOAD MODEL + CLASS NAMES
# ============================================

model = tf.keras.models.load_model("model_cnn.h5")

with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

IMG_SIZE = 224      # Must match MobileNetV2 training size

# ============================================
# CONFIDENCE THRESHOLD
# If top prediction is below this, show
# "uncertain" warning to the user
# ============================================

CONFIDENCE_THRESHOLD = 40.0   # percent

# ============================================
# TREATMENTS MAP
# ============================================

TREATMENTS = {

    # ====================
    # POTATO
    # ====================

    "Potato___Early_blight": {
        "icon": "🥔", "plant": "Potato", "disease": "Early Blight",
        "severity": "Moderate",
        "treatment": "Apply copper-based fungicide every 7–10 days. Remove and destroy infected lower leaves. Avoid overhead irrigation and ensure good airflow around plants.",
        "prevention": "Rotate crops yearly. Use certified disease-free seed potatoes. Mulch around plants to prevent soil splash onto leaves.",
    },
    "Potato___Late_blight": {
        "icon": "🥔", "plant": "Potato", "disease": "Late Blight",
        "severity": "Severe",
        "treatment": "Apply systemic fungicide (Mancozeb or Ridomil) immediately. Remove all infected plant material and bag it. Avoid wetting foliage when watering.",
        "prevention": "Plant resistant varieties. Monitor humidity levels closely. Destroy infected crop debris to prevent spread to neighboring plants.",
    },
    "Potato___healthy": {
        "icon": "🥔", "plant": "Potato", "disease": "Healthy",
        "severity": "None",
        "treatment": "No treatment needed. Plant looks great!",
        "prevention": "Maintain regular watering and balanced fertilization. Inspect weekly for early signs of blight.",
    },

    # ====================
    # TOMATO
    # ====================

    "Tomato___Early_blight": {
        "icon": "🍅", "plant": "Tomato", "disease": "Early Blight",
        "severity": "Moderate",
        "treatment": "Use chlorothalonil or copper fungicide every 7 days. Prune lower infected leaves and improve air circulation between plants.",
        "prevention": "Mulch soil around plants. Stake or cage plants for airflow. Water at the base only, never overhead.",
    },
    "Tomato___Late_blight": {
        "icon": "🍅", "plant": "Tomato", "disease": "Late Blight",
        "severity": "Severe",
        "treatment": "Apply fungicide immediately (Mancozeb or Ridomil Gold). Remove and destroy heavily affected plants to stop rapid spread.",
        "prevention": "Plant resistant varieties. Avoid dense planting. Inspect plants every 2–3 days during humid or rainy weather.",
    },
    "Tomato___Bacterial_spot": {
        "icon": "🍅", "plant": "Tomato", "disease": "Bacterial Spot",
        "severity": "Moderate",
        "treatment": "Apply copper-based bactericide weekly. Remove heavily spotted leaves. Avoid overhead watering and working with wet plants.",
        "prevention": "Use certified disease-free seeds and transplants. Rotate crops. Disinfect all tools with 10% bleach solution.",
    },
    "Tomato___Leaf_Mold": {
        "icon": "🍅", "plant": "Tomato", "disease": "Leaf Mold",
        "severity": "Moderate",
        "treatment": "Improve greenhouse ventilation immediately. Apply fungicide (chlorothalonil or mancozeb). Remove and destroy all infected leaves.",
        "prevention": "Keep humidity below 85%. Space plants adequately. Avoid wetting foliage. Use resistant varieties where available.",
    },
    "Tomato___Septoria_leaf_spot": {
        "icon": "🍅", "plant": "Tomato", "disease": "Septoria Leaf Spot",
        "severity": "Moderate",
        "treatment": "Apply fungicide (chlorothalonil, copper, or mancozeb) at first sign. Remove and destroy infected leaves immediately. Avoid wetting foliage.",
        "prevention": "Rotate crops every 2–3 years. Mulch around base of plants. Remove plant debris after harvest.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "icon": "🍅", "plant": "Tomato", "disease": "Yellow Leaf Curl Virus",
        "severity": "Severe",
        "treatment": "No cure exists. Remove and destroy infected plants immediately to prevent spread. Control whitefly populations with insecticide or yellow sticky traps.",
        "prevention": "Use virus-resistant tomato varieties. Install insect-proof netting. Control whiteflies which spread the virus. Inspect transplants carefully.",
    },
    "Tomato___healthy": {
        "icon": "🍅", "plant": "Tomato", "disease": "Healthy",
        "severity": "None",
        "treatment": "No treatment needed. Plant is in great condition.",
        "prevention": "Continue regular feeding and watering. Inspect weekly for early signs of disease or pest activity.",
    },

    # ====================
    # PEPPER
    # ====================

    "Pepper__bell___Bacterial_spot": {
        "icon": "🫑", "plant": "Pepper", "disease": "Bacterial Spot",
        "severity": "Moderate",
        "treatment": "Apply copper-based bactericide every 7–10 days. Remove and bag infected leaves. Avoid working with plants when foliage is wet.",
        "prevention": "Use disease-free transplants. Avoid overhead watering. Disinfect all tools between plants. Rotate crops annually.",
    },
    "Pepper__bell___healthy": {
        "icon": "🫑", "plant": "Pepper", "disease": "Healthy",
        "severity": "None",
        "treatment": "No treatment needed. Plant is healthy and thriving.",
        "prevention": "Maintain proper plant spacing for airflow. Keep up balanced fertilization and consistent watering.",
    },

    # ====================
    # CORN
    # ====================

    "Corn_(maize)___Common_rust_": {
        "icon": "🌽", "plant": "Corn", "disease": "Common Rust",
        "severity": "Moderate",
        "treatment": "Apply fungicide (propiconazole or azoxystrobin) at first sign of pustules. Earlier treatment gives better results. Severe infections may require multiple applications.",
        "prevention": "Plant rust-resistant corn hybrids. Monitor fields regularly during warm humid weather. Avoid planting in areas with poor air circulation.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "icon": "🌽", "plant": "Corn", "disease": "Northern Leaf Blight",
        "severity": "Moderate",
        "treatment": "Apply foliar fungicide (azoxystrobin or propiconazole) when lesions first appear. Focus on protecting the ear leaf and above for best yield protection.",
        "prevention": "Plant resistant hybrids. Rotate with non-host crops like soybean. Till crop residue after harvest to reduce spore survival.",
    },
    "Corn_(maize)___healthy": {
        "icon": "🌽", "plant": "Corn", "disease": "Healthy",
        "severity": "None",
        "treatment": "No treatment needed. Corn looks healthy.",
        "prevention": "Maintain balanced nitrogen fertilization. Scout fields every 7–10 days. Use certified disease-free seed.",
    },

    # ====================
    # APPLE
    # ====================

    "Apple___Apple_scab": {
        "icon": "🍎", "plant": "Apple", "disease": "Apple Scab",
        "severity": "Moderate",
        "treatment": "Apply fungicide (myclobutanil, captan, or mancozeb) starting at bud break. Repeat every 7–14 days during wet spring weather. Remove and destroy fallen infected leaves.",
        "prevention": "Plant scab-resistant apple varieties. Rake and destroy fallen leaves in autumn. Prune for good air circulation. Avoid overhead irrigation.",
    },
    "Apple___Black_rot": {
        "icon": "🍎", "plant": "Apple", "disease": "Black Rot",
        "severity": "Moderate",
        "treatment": "Apply captan or myclobutanil fungicide. Prune out all dead or cankered wood at least 15cm below visible infection. Remove mummified fruits immediately.",
        "prevention": "Remove all mummified fruit and dead wood from the tree and ground. Maintain good tree vigor with proper fertilization. Prune for open canopy structure.",
    },
    "Apple___Cedar_apple_rust": {
        "icon": "🍎", "plant": "Apple", "disease": "Cedar Apple Rust",
        "severity": "Moderate",
        "treatment": "Apply fungicide (myclobutanil or triadimefon) from pink bud stage through 3 weeks after petal fall. This timing is critical — treatment after infection is less effective.",
        "prevention": "Remove nearby juniper or cedar trees if possible as they are the alternate host. Plant rust-resistant apple varieties. Apply protective fungicide before infection periods.",
    },
    "Apple___healthy": {
        "icon": "🍎", "plant": "Apple", "disease": "Healthy",
        "severity": "None",
        "treatment": "No treatment needed. Apple tree looks healthy.",
        "prevention": "Maintain annual pruning for open canopy. Apply dormant oil spray in late winter. Monitor for pests and diseases regularly throughout the season.",
    },
}

SEVERITY_COLORS = {
    "None": "healthy", "Moderate": "warning", "Severe": "danger"
}

# ============================================
# IMAGE PREPARATION
# ============================================

def prepare_image(image_path):
    """
    Load image with PIL, resize to 224x224,
    normalize to [0,1], return batch tensor.
    Using PIL instead of OpenCV avoids BGR/RGB
    confusion which is a common cause of bad
    predictions.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)       # shape: (1, 224, 224, 3)
    return arr

# ============================================
# HOME PAGE
# ============================================

@app.route('/')
def home():
    return render_template("index.html")

# ============================================
# PREDICTION ROUTE
# ============================================

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return render_template("index.html", error="No image uploaded.")

    file = request.files['image']
    if file.filename == '':
        return render_template("index.html", error="No file selected.")

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Prepare image
    processed = prepare_image(filepath)

    # CNN prediction
    predictions = model.predict(processed)[0]

    # Top 3 results
    top_indices = np.argsort(predictions)[::-1][:3]

    results  = []
    low_conf = False

    for i in top_indices:
        class_key  = CLASS_NAMES[i]
        confidence = round(float(predictions[i]) * 100, 2)

        if i == top_indices[0] and confidence < CONFIDENCE_THRESHOLD:
            low_conf = True

        info = TREATMENTS.get(class_key, {
            "icon": "🌿",
            "plant": class_key.split("___")[0],
            "disease": class_key.split("___")[-1].replace("_", " "),
            "severity": "Unknown",
            "treatment": "Consult an agricultural expert.",
            "prevention": "Monitor plant regularly.",
        })

        results.append({
            "class_key": class_key,
            "confidence": confidence,
            "severity_class": SEVERITY_COLORS.get(info.get("severity", "Unknown"), "warning"),
            **info,
        })

    return render_template(
        "result.html",
        results=results,
        filename=file.filename,
        low_conf=low_conf
    )

# ============================================
# RUN
# ============================================

if __name__ == "__main__":
    app.run(debug=True)
