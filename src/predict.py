"""
Inference and Prediction Engine
AI-Powered Customer Feedback Analyzer

Provides unified inference across all three prediction tasks:
1. Sentiment Analysis (Positive, Neutral, Negative)
2. Complaint Type Classification (8 categories)
3. Priority Prediction (Low, Medium, High) via Traditional ML or Keras ANN

Ensures consistent preprocessing, robust input validation, and detailed confidence scores.
"""

import os
import sys
import json
import time
from typing import Dict, Any, Union, List

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import numpy as np

# Suppress TF logs during inference
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow import keras

from src.preprocessing import clean_text

MODELS_DIR = os.path.join(BASE_DIR, "models")


class CustomerFeedbackPredictor:
    """
    Unified multi-task inference engine for customer feedback records.
    Loads pre-trained pipelines for sentiment, complaint type, and priority.
    """

    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.sentiment_model = None
        self.complaint_model = None
        self.priority_traditional_model = None
        self.priority_ann_model = None
        self.ann_vectorizer = None
        self.ann_label_encoder = None
        self.metadata = None
        self.load_models()

    def load_models(self):
        """Loads serialized models, vectorizers, and metadata."""
        sentiment_path = os.path.join(self.models_dir, "sentiment_pipeline.pkl")
        complaint_path = os.path.join(self.models_dir, "complaint_model.pkl")
        priority_path = os.path.join(self.models_dir, "priority_pipeline.pkl")
        ann_path = os.path.join(self.models_dir, "priority_ann.keras")
        ann_vec_path = os.path.join(self.models_dir, "ann_vectorizer.pkl")
        ann_le_path = os.path.join(self.models_dir, "ann_label_encoder.pkl")
        metadata_path = os.path.join(self.models_dir, "model_metadata.json")

        if not os.path.exists(sentiment_path):
            raise FileNotFoundError(f"Model file not found: {sentiment_path}. Please run train_models.py first.")

        self.sentiment_model = joblib.load(sentiment_path)
        self.complaint_model = joblib.load(complaint_path)
        self.priority_traditional_model = joblib.load(priority_path)

        if os.path.exists(ann_path):
            self.priority_ann_model = keras.models.load_model(ann_path)
            self.ann_vectorizer = joblib.load(ann_vec_path)
            self.ann_label_encoder = joblib.load(ann_le_path)

        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)

    def _get_probabilities(self, model, cleaned_text: str):
        """Extracts probabilities and top predicted class for a scikit-learn pipeline."""
        classes = model.classes_
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([cleaned_text])[0]
        elif hasattr(model.named_steps.get('clf', None), "decision_function"):
            df_vals = model.decision_function([cleaned_text])[0]
            # Convert decision values to approximate probabilities using softmax
            exp_vals = np.exp(df_vals - np.max(df_vals))
            probs = exp_vals / exp_vals.sum()
        else:
            pred = model.predict([cleaned_text])[0]
            probs = np.array([1.0 if c == pred else 0.0 for c in classes])

        top_idx = int(np.argmax(probs))
        top_class = str(classes[top_idx])
        confidence = float(probs[top_idx])
        prob_dict = {str(c): float(round(p, 4)) for c, p in zip(classes, probs)}
        return top_class, confidence, prob_dict

    def predict(self, raw_text: str, priority_engine: str = "ann") -> Dict[str, Any]:
        """
        Analyzes a single customer feedback text and outputs all three predictions.

        Parameters:
        ----------
        raw_text : str
            The customer feedback or complaint text entered by user.
        priority_engine : str, default='ann'
            Engine for priority prediction ('ann' or 'traditional').

        Returns:
        -------
        dict containing:
            - input_text: raw text
            - cleaned_text: preprocessed text
            - sentiment: {label, confidence, probabilities}
            - complaint_type: {label, confidence, probabilities}
            - priority: {label, confidence, probabilities, engine_used}
            - priority_comparison: {traditional, ann}
        """
        if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Input customer feedback cannot be empty or whitespace only.")

        t0 = time.time()
        cleaned = clean_text(raw_text, lemmatize=True)
        if not cleaned:
            cleaned = raw_text.strip().lower()

        # 1. Sentiment Prediction
        sent_class, sent_conf, sent_probs = self._get_probabilities(self.sentiment_model, cleaned)

        # 2. Complaint Type Prediction
        comp_class, comp_conf, comp_probs = self._get_probabilities(self.complaint_model, cleaned)

        # 3. Priority Prediction (Traditional ML)
        trad_prio_class, trad_prio_conf, trad_prio_probs = self._get_probabilities(
            self.priority_traditional_model, cleaned
        )

        # 4. Priority Prediction (ANN)
        ann_prio_class = None
        ann_prio_conf = None
        ann_prio_probs = {}
        if self.priority_ann_model is not None:
            vec = self.ann_vectorizer.transform([cleaned]).toarray()
            raw_ann_probs = self.priority_ann_model.predict(vec, verbose=0)[0]
            top_ann_idx = int(np.argmax(raw_ann_probs))
            ann_prio_class = str(self.ann_label_encoder.classes_[top_ann_idx])
            ann_prio_conf = float(raw_ann_probs[top_ann_idx])
            ann_prio_probs = {
                str(c): float(round(p, 4))
                for c, p in zip(self.ann_label_encoder.classes_, raw_ann_probs)
            }

        # Select priority based on priority_engine argument
        if priority_engine.lower() == "ann" and ann_prio_class is not None:
            selected_priority = ann_prio_class
            selected_conf = ann_prio_conf
            selected_probs = ann_prio_probs
            active_engine = "Keras Artificial Neural Network (ANN)"
        else:
            selected_priority = trad_prio_class
            selected_conf = trad_prio_conf
            selected_probs = trad_prio_probs
            active_engine = "Traditional Scikit-Learn Pipeline"

        latency_ms = round((time.time() - t0) * 1000, 2)

        return {
            'input_text': raw_text,
            'cleaned_text': cleaned,
            'latency_ms': latency_ms,
            'sentiment': {
                'label': sent_class,
                'confidence': round(sent_conf, 4),
                'confidence_pct': f"{sent_conf * 100:.1f}%",
                'probabilities': sent_probs
            },
            'complaint_type': {
                'label': comp_class,
                'confidence': round(comp_conf, 4),
                'confidence_pct': f"{comp_conf * 100:.1f}%",
                'probabilities': comp_probs
            },
            'priority': {
                'label': selected_priority,
                'confidence': round(selected_conf, 4),
                'confidence_pct': f"{selected_conf * 100:.1f}%",
                'engine': active_engine,
                'probabilities': selected_probs
            },
            'priority_comparison': {
                'traditional_ml': {
                    'label': trad_prio_class,
                    'confidence_pct': f"{trad_prio_conf * 100:.1f}%",
                    'probabilities': trad_prio_probs
                },
                'neural_network_ann': {
                    'label': ann_prio_class if ann_prio_class else "N/A",
                    'confidence_pct': f"{ann_prio_conf * 100:.1f}%" if ann_prio_conf else "N/A",
                    'probabilities': ann_prio_probs
                }
            }
        }


# Quick test when executed as script
if __name__ == "__main__":
    predictor = CustomerFeedbackPredictor()
    test_samples = [
        "The product arrived two days late and the package was badly damaged. I also had difficulty getting support to respond.",
        "Everything worked out well in the end. The billing team resolved the charge issue without any trouble.",
        "The application keeps crashing every time I try to complete my checkout.",
        "The price of the subscription is too high compared to the features offered."
    ]

    print("\n--- Testing Single-Input Unified Predictor ---\n")
    for text in test_samples:
        result = predictor.predict(text, priority_engine="ann")
        print(f"Feedback: \"{text}\"")
        print(f"  -> Sentiment:      {result['sentiment']['label']} ({result['sentiment']['confidence_pct']})")
        print(f"  -> Complaint Type: {result['complaint_type']['label']} ({result['complaint_type']['confidence_pct']})")
        print(f"  -> Priority (ANN): {result['priority']['label']} ({result['priority']['confidence_pct']})")
        print(f"  -> Latency:        {result['latency_ms']} ms")
        print("-" * 60)
