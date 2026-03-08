"""
Machine Learning Training Pipeline for Patient Symptom Checker
Trains a model to predict diseases from patient-described symptoms
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib


def load_and_preprocess_data(dataset_path: str) -> pd.DataFrame:
    """Load dataset and preprocess symptoms."""
    df = pd.read_csv(dataset_path, encoding='utf-8')
    
    # Clean column names
    df.columns = df.columns.str.strip().str.lower()
    
    # Handle missing values
    df = df.dropna(subset=['symptoms', 'disease'])
    
    return df


def expand_symptom_variations(symptoms_str: str) -> list:
    """
    Create multiple text variations from symptom string for data augmentation.
    Helps model recognize different ways users might describe symptoms.
    """
    symptoms = [s.strip().lower() for s in symptoms_str.split(';') if s.strip()]
    variations = []
    
    # Original format: "symptom1 symptom2 symptom3"
    variations.append(' '.join(symptoms))
    
    # "I have symptom1 and symptom2" format
    if len(symptoms) >= 1:
        variations.append(' '.join(symptoms))
    
    # "symptom1, symptom2, symptom3" format
    variations.append(', '.join(symptoms))
    
    # "I am experiencing symptom1 symptom2" format
    variations.append('experiencing ' + ' '.join(symptoms))
    
    # "symptom1 and symptom2" format (pairs)
    for i in range(len(symptoms)):
        variations.append(symptoms[i])
    
    return list(set(variations))


def prepare_training_data(df: pd.DataFrame) -> tuple:
    """Prepare X (symptoms text) and y (disease) for training."""
    X_texts = []
    y_labels = []
    
    for _, row in df.iterrows():
        symptoms = str(row['symptoms']).strip()
        disease = str(row['disease']).strip()
        
        # Create variations for better generalization
        variations = expand_symptom_variations(symptoms)
        
        for var in variations:
            if var and disease:
                X_texts.append(var)
                y_labels.append(disease)
    
    return X_texts, y_labels


def train_model(X_train: list, y_train: list, vectorizer_params: dict = None) -> tuple:
    """Train Logistic Regression model with TF-IDF vectorization."""
    default_vectorizer_params = {
        'max_features': 5000,
        'ngram_range': (1, 2),
        'min_df': 1,
        'max_df': 0.95,
        'sublinear_tf': True,
        'strip_accents': 'unicode',
        'lowercase': True,
        'analyzer': 'word',
        'token_pattern': r'\b\w+\b',
    }
    
    if vectorizer_params:
        default_vectorizer_params.update(vectorizer_params)
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(**default_vectorizer_params)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    
    # Train Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        random_state=42
    )
    model.fit(X_train_tfidf, y_train)

    return model, vectorizer


def save_artifacts(model, vectorizer, df: pd.DataFrame, models_dir: str = 'models'):
    """Save trained model, vectorizer, and disease metadata."""
    
    os.makedirs(models_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(models_dir, 'disease_model.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

    # Save vectorizer
    vectorizer_path = os.path.join(models_dir, 'vectorizer.pkl')
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Vectorizer saved to {vectorizer_path}")

    # Fix duplicate diseases
    metadata = df.drop_duplicates(subset='disease').set_index('disease').to_dict('index')

    metadata_path = os.path.join(models_dir, 'disease_metadata.pkl')
    joblib.dump(metadata, metadata_path)
    print(f"Disease metadata saved to {metadata_path}")


def main():
    """Main training pipeline."""
    print("=" * 50)
    print("Patient Symptom Checker - Model Training")
    print("=" * 50)
    
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, 'dataset', 'disease_dataset.csv')
    models_dir = os.path.join(script_dir, 'models')
    
    # Load data
    print("\n1. Loading dataset...")
    df = load_and_preprocess_data(dataset_path)
    print(f"   Loaded {len(df)} disease-symptom entries")
    
    # Prepare training data
    print("\n2. Preparing training data...")
    X_texts, y_labels = prepare_training_data(df)
    print(f"   Created {len(X_texts)} training samples")
    
    # Split data (stratify may fail with rare classes, use try/except)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_texts, y_labels, test_size=0.2, random_state=42, stratify=y_labels
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_texts, y_labels, test_size=0.2, random_state=42
        )
    
    # Train model
    print("\n3. Training model (TF-IDF + Logistic Regression)...")
    model, vectorizer = train_model(X_train, y_train)
    
    # Evaluate
    print("\n4. Evaluating model...")
    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Test Accuracy: {accuracy:.2%}")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Save artifacts
    print("\n5. Saving model artifacts...")
    save_artifacts(model, vectorizer, df, models_dir)
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("=" * 50)


if __name__ == '__main__':
    main()
