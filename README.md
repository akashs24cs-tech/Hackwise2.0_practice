# AI Patient Symptom Checker

A modern AI-powered healthcare chatbot that allows users to describe symptoms and receive ML-based health guidance using trained medical datasets.

## Tech Stack

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Python (Flask)
- **Machine Learning:** scikit-learn, pandas, numpy

## Project Structure

```
healthbot/
├── app.py                 # Flask backend with /chat endpoint
├── train_model.py         # ML training pipeline
├── requirements.txt
├── dataset/
│   └── disease_dataset.csv
├── models/                # Created after training
│   ├── disease_model.pkl
│   ├── vectorizer.pkl
│   └── disease_metadata.pkl
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## Setup & Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

Before starting the server, train the ML model on the disease dataset:

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Train a Logistic Regression model with TF-IDF vectorization
- Save `disease_model.pkl`, `vectorizer.pkl`, and `disease_metadata.pkl` to the `models/` folder

### 3. Start the Application

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Features

- **Chat History Sidebar:** New chat, list of conversations, delete on hover
- **Main Chat:** User messages on right, bot on left, typing indicator
- **localStorage:** Up to 50 chats stored in browser
- **ML Prediction:** TF-IDF + Logistic Regression for symptom→disease mapping
- **Medical Disclaimer:** Displayed at bottom of interface

## API

**POST `/chat`**

```json
Request:  { "message": "I have fever and headache" }
Response: {
  "condition": "Viral Infection",
  "description": "...",
  "precautions": ["Drink fluids", "Rest well"],
  "doctor": "General Physician"
}
```

## Expanding the Dataset

Add more rows to `dataset/disease_dataset.csv` in this format:

```csv
symptoms,disease,description,precautions,doctor
fever;cough;fatigue,condition name,"Description text.","Precaution1;Precaution2",Doctor Type
```

Then re-run `python train_model.py` to retrain the model.
