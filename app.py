"""
Flask Backend for AI Patient Symptom Checker
Loads trained ML model and provides chat endpoint for symptom analysis
"""

import os
import re
import joblib
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Global variables for model artifacts (loaded at startup)
model = None
vectorizer = None
disease_metadata = None


def load_model_artifacts():
    """Load trained model, vectorizer, and disease metadata at startup."""
    global model, vectorizer, disease_metadata
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    
    model_path = os.path.join(models_dir, 'disease_model.pkl')
    vectorizer_path = os.path.join(models_dir, 'vectorizer.pkl')
    metadata_path = os.path.join(models_dir, 'disease_metadata.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            "Model files not found. Please run 'python train_model.py' first "
            "to train the model before starting the server."
        )
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    disease_metadata = joblib.load(metadata_path) if os.path.exists(metadata_path) else {}
    
    print("Model artifacts loaded successfully.")


def extract_symptoms_from_text(text: str) -> str:
    """
    Extract and normalize symptom keywords from user message.
    The ML model is trained on symptom strings, so we use the raw text
    and let TF-IDF handle the feature extraction.
    """
    # Clean and normalize the input
    text = text.strip().lower()
    # Remove common filler phrases but keep symptom-related words
    fillers = [
        r"\bi\s+have\b", r"\bi\s+am\s+experiencing\b", r"\bi\s+feel\b",
        r"\bi\s+got\b", r"\bmy\b", r"\bme\b", r"\bthe\b", r"\ba\b", r"\ban\b",
        r"\bplease\b", r"\bhelp\b", r"\bthanks\b", r"\bthank\s+you\b",
        r"\band\b", r"\bwith\b", r"\blike\b"
    ]
    for pattern in fillers:
        text = re.sub(pattern, ' ', text, flags=re.IGNORECASE)
    
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text if text else "general discomfort"


def predict_disease(symptoms_text: str) -> dict:
    """Predict disease and return full response with metadata."""
    if not symptoms_text or not symptoms_text.strip():
        return {
            "condition": "Unknown",
            "description": "Please describe your symptoms in more detail (e.g., 'I have fever and headache').",
            "precautions": ["Provide more symptom details", "Consult a healthcare professional for accurate diagnosis"],
            "doctor": "General Physician"
        }
    
    # Vectorize input
    X = vectorizer.transform([symptoms_text])
    
    # Predict
    predicted_disease = model.predict(X)[0]
    
    # Get metadata
    metadata = disease_metadata.get(
        predicted_disease,
        disease_metadata.get(
            predicted_disease.title(),
            {}
        )
    )
    
    # Handle different metadata structures
    if isinstance(metadata, dict):
        description = metadata.get('description', 'No description available.')
        precautions_raw = metadata.get('precautions', 'Consult a doctor')
        doctor = metadata.get('doctor', 'General Physician')
    else:
        description = 'No description available.'
        precautions_raw = 'Consult a doctor'
        doctor = 'General Physician'
    
    # Parse precautions (can be semicolon-separated string)
    if isinstance(precautions_raw, str):
        precautions = [p.strip() for p in precautions_raw.split(';') if p.strip()]
    elif isinstance(precautions_raw, list):
        precautions = precautions_raw
    else:
        precautions = ["Consult a healthcare professional"]
    
    if not precautions:
        precautions = ["Consult a healthcare professional"]
    
    # Format condition name (title case)
    condition = predicted_disease.title() if isinstance(predicted_disease, str) else str(predicted_disease)
    
    return {
        "condition": condition,
        "description": description,
        "precautions": precautions,
        "doctor": doctor
    }


@app.route('/')
def index():
    """Serve the main chat interface."""
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    """
    Chat endpoint - accepts user message with symptoms and returns
    AI-generated health guidance based on ML prediction.
    """
    data = request.get_json()
    
    if not data:
        return jsonify({
            "error": "Invalid request",
            "condition": "Unknown",
            "description": "Please send a valid JSON request with a 'message' field.",
            "precautions": ["Provide symptom description"],
            "doctor": "General Physician"
        }), 400
    
    message = data.get('message', '').strip()
    
    if not message:
        return jsonify({
            "condition": "Unknown",
            "description": "Please describe your symptoms (e.g., 'I have fever and headache').",
            "precautions": ["Provide more details", "Consult a doctor"],
            "doctor": "General Physician"
        })
    
    # Extract symptoms and predict
    symptoms_text = extract_symptoms_from_text(message)
    result = predict_disease(symptoms_text)
    
    return jsonify(result)


if __name__ == '__main__':
    print("Loading AI model...")
    load_model_artifacts()
    print("Starting Flask server...")
    app.run(debug=True, port=5000)
