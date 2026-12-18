"""
End-to-End Model Training Pipeline
AI-Powered Customer Feedback Analyzer

This script:
1. Loads the 30,000-record customer feedback dataset.
2. Cleans text using the domain-specific preprocessor.
3. Performs stratified train-test splits for 3 separate supervised learning tasks:
   - Task A: Sentiment Analysis (Positive, Neutral, Negative)
   - Task B: Complaint Type Classification (8 categories)
   - Task C: Priority Prediction (Low, Medium, High)
4. Trains and evaluates multiple Scikit-learn classification models:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear Support Vector Classifier (LinearSVC)
5. Performs 5-fold cross-validation and hyperparameter tuning with GridSearchCV.
6. Builds, compiles, trains, and evaluates a Keras feed-forward Artificial Neural Network (ANN)
   for Priority Prediction, comparing it to the traditional ML baseline.
7. Saves all trained models, vectorizers, metadata, and evaluation figures.
"""

import os
import sys
import json
import time

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)

# TensorFlow / Keras
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
tf.random.set_seed(SEED)

# Import custom text cleaner
from src.preprocessing import clean_text_series

# Project Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Dataset path resolution
DATA_PATH = os.path.join(DATA_DIR, "overall_capstone_customer_feedback_dataset_30000.csv")
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(BASE_DIR, "overall_capstone_customer_feedback_dataset_30000.csv")


def plot_and_save_confusion_matrix(cm, classes, title, filename):
    """Generates and saves a styled confusion matrix heatmap."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(title, fontsize=14, fontweight='bold', pad=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=300)
    plt.close()


def generate_eda_figures(df):
    """Generates and saves comprehensive EDA figures."""
    print("\n--- Generating and Saving EDA Visualizations ---")
    sns.set_theme(style="whitegrid")
    
    # 1. Sentiment Distribution
    plt.figure(figsize=(7, 5))
    palette = {'Negative': '#e74c3c', 'Neutral': '#f39c12', 'Positive': '#2ecc71'}
    ax = sns.countplot(data=df, x='sentiment', order=['Positive', 'Neutral', 'Negative'], hue='sentiment', palette=palette, legend=False)
    plt.title('Customer Sentiment Distribution (N=30,000)', fontsize=14, fontweight='bold')
    plt.xlabel('Sentiment Class', fontsize=12)
    plt.ylabel('Frequency Count', fontsize=12)
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height()):,}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'sentiment_distribution.png'), dpi=300)
    plt.close()

    # 2. Complaint Type Distribution
    plt.figure(figsize=(10, 5))
    order = df['complaint_type'].value_counts().index
    ax = sns.countplot(data=df, y='complaint_type', order=order, hue='complaint_type', palette='crest', legend=False)
    plt.title('Complaint Type Category Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Count', fontsize=12)
    plt.ylabel('Complaint Category', fontsize=12)
    for p in ax.patches:
        ax.annotate(f'{int(p.get_width()):,}', (p.get_width(), p.get_y() + p.get_height() / 2.),
                    ha='left', va='center', fontsize=10, xytext=(5, 0), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'complaint_type_distribution.png'), dpi=300)
    plt.close()

    # 3. Priority Distribution
    plt.figure(figsize=(7, 5))
    priority_palette = {'Low': '#27ae60', 'Medium': '#e67e22', 'High': '#c0392b'}
    ax = sns.countplot(data=df, x='priority', order=['Low', 'Medium', 'High'], hue='priority', palette=priority_palette, legend=False)
    plt.title('Ticket Priority Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Priority Level', fontsize=12)
    plt.ylabel('Frequency Count', fontsize=12)
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height()):,}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'priority_distribution.png'), dpi=300)
    plt.close()

    # 4. Customer Type Distribution
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x='customer_type', hue='customer_type', palette='viridis', legend=False)
    plt.title('Customer Segment Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Customer Tier', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'customer_type_distribution.png'), dpi=300)
    plt.close()

    # 5. Channel Distribution
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x='channel', hue='channel', palette='magma', legend=False)
    plt.title('Feedback Submission Channel Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Communication Channel', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'channel_distribution.png'), dpi=300)
    plt.close()

    # 6. Numerical Feature Distributions (Order Value & Days as Customer)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df['order_value'], kde=True, ax=axes[0], color='#2980b9', bins=30)
    axes[0].set_title('Order Value Distribution ($)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Order Value ($)')
    sns.histplot(df['days_as_customer'], kde=True, ax=axes[1], color='#8e44ad', bins=30)
    axes[1].set_title('Days as Customer Distribution', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Days')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'numerical_distributions.png'), dpi=300)
    plt.close()

    # 7. Sentiment vs Priority Relationship (Heatmap)
    crosstab_sp = pd.crosstab(df['sentiment'], df['priority'], normalize='index') * 100
    plt.figure(figsize=(8, 5))
    sns.heatmap(crosstab_sp, annot=True, fmt='.1f', cmap='YlOrRd', cbar_kws={'label': 'Percentage within Sentiment (%)'})
    plt.title('Relationship: Sentiment vs Ticket Priority (%)', fontsize=13, fontweight='bold')
    plt.xlabel('Ticket Priority')
    plt.ylabel('Sentiment')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'sentiment_priority_crosstab.png'), dpi=300)
    plt.close()

    # 8. Numerical Feature Correlation Heatmap
    df_num = df[['order_value', 'days_as_customer']].copy()
    df_num['feedback_char_len'] = df['feedback_text'].str.len()
    df_num['feedback_word_count'] = df['feedback_text'].str.split().str.len()
    plt.figure(figsize=(7, 5))
    sns.heatmap(df_num.corr(), annot=True, fmt='.3f', cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Numerical Feature Correlation Heatmap', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'correlation_heatmap.png'), dpi=300)
    plt.close()

    # 9. Text Length Distribution by Sentiment
    plt.figure(figsize=(9, 5))
    df_plot = df.copy()
    df_plot['char_len'] = df_plot['feedback_text'].str.len()
    sns.boxplot(data=df_plot, x='sentiment', y='char_len', order=['Positive', 'Neutral', 'Negative'], hue='sentiment', palette=palette, legend=False)
    plt.title('Customer Feedback Character Length by Sentiment', fontsize=13, fontweight='bold')
    plt.xlabel('Sentiment')
    plt.ylabel('Character Length')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'text_length_distribution.png'), dpi=300)
    plt.close()

    print("All EDA visualizations successfully saved in results/figures/.")


def train_and_compare_traditional_models(X_train, y_train, X_test, y_test, task_name, figure_filename):
    """
    Compares LogisticRegression, MultinomialNB, and LinearSVC using 5-fold CV and Test Set.
    Returns: best_pipeline, results_dict, best_name
    """
    print(f"\n========================================================")
    print(f"   Evaluating Traditional ML Models for: {task_name}")
    print(f"========================================================")

    models = {
        'MultinomialNB': MultinomialNB(),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=SEED),
        'LinearSVC': LinearSVC(random_state=SEED, dual=True, max_iter=2000)
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    best_score = -1.0
    best_model_name = None
    best_pipeline = None

    for name, clf in models.items():
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
            ('clf', clf)
        ])
        
        # 5-fold cross validation on training set
        t0 = time.time()
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        mean_cv = cv_scores.mean()
        std_cv = cv_scores.std()

        # Fit on full training set
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - t0

        # Predict on test set
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
        _, _, f1_weighted, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)

        results[name] = {
            'cv_mean_accuracy': float(mean_cv),
            'cv_std_accuracy': float(std_cv),
            'test_accuracy': float(acc),
            'test_precision_macro': float(prec_macro),
            'test_recall_macro': float(rec_macro),
            'test_f1_macro': float(f1_macro),
            'test_f1_weighted': float(f1_weighted),
            'fit_time_seconds': round(fit_time, 2),
            'classification_report': classification_report(y_test, y_pred, digits=4, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classes': pipeline.classes_.tolist()
        }

        print(f"[{name}] 5-Fold CV Acc: {mean_cv:.4f} (+/- {std_cv:.4f}) | Test Acc: {acc:.4f} | Macro F1: {f1_macro:.4f} | Time: {fit_time:.1f}s")

        if acc > best_score:
            best_score = acc
            best_model_name = name
            best_pipeline = pipeline

    # Plot comparison bar chart
    names = list(results.keys())
    accs = [results[n]['test_accuracy'] for n in names]
    f1s = [results[n]['test_f1_macro'] for n in names]

    x = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width/2, accs, width, label='Test Accuracy', color='#3498db')
    plt.bar(x + width/2, f1s, width, label='Macro F1-Score', color='#2ecc71')
    plt.xticks(x, names, fontsize=11)
    plt.ylabel('Score (0.0 - 1.0)', fontsize=11)
    plt.title(f'Traditional ML Model Comparison - {task_name}', fontsize=13, fontweight='bold')
    plt.ylim(0, 1.05)
    plt.legend()
    for i in range(len(names)):
        plt.text(x[i] - width/2, accs[i] + 0.02, f"{accs[i]:.3f}", ha='center', fontsize=9)
        plt.text(x[i] + width/2, f1s[i] + 0.02, f"{f1s[i]:.3f}", ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, figure_filename), dpi=300)
    plt.close()

    print(f"--> Best Model for {task_name}: {best_model_name} (Test Acc: {best_score:.4f})")
    return best_pipeline, results, best_model_name


def tune_best_model(X_train, y_train, X_test, y_test, task_name="Sentiment Analysis"):
    """
    Performs GridSearchCV hyperparameter tuning on Logistic Regression for Sentiment Analysis.
    Tunes TF-IDF ngram range, max features, and regularization C.
    """
    print(f"\n--- Hyperparameter Tuning (GridSearchCV) for {task_name} ---")
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(sublinear_tf=True)),
        ('clf', LogisticRegression(max_iter=1000, random_state=SEED))
    ])

    param_grid = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'tfidf__max_features': [3000, 5000],
        'clf__C': [0.5, 1.0, 2.0]
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    _, _, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)

    print(f"Best Parameters: {grid.best_params_}")
    print(f"Best CV Score: {grid.best_score_:.4f}")
    print(f"Tuned Test Accuracy: {acc:.4f} | Tuned Macro F1: {f1_macro:.4f}")

    tuning_summary = {
        'best_params': {k: str(v) for k, v in grid.best_params_.items()},
        'best_cv_score': float(grid.best_score_),
        'tuned_test_accuracy': float(acc),
        'tuned_test_f1_macro': float(f1_macro)
    }
    return best_model, tuning_summary


def build_and_train_priority_ann(X_train_text, y_train_labels, X_test_text, y_test_labels):
    """
    Builds, compiles, trains, and evaluates a feed-forward Artificial Neural Network
    using TensorFlow/Keras for Priority Prediction.
    """
    print(f"\n========================================================")
    print(f"   Building & Training Artificial Neural Network (ANN)   ")
    print(f"   Target: Priority Prediction (Low / Medium / High)     ")
    print(f"========================================================")

    # Encode target labels
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train_labels)
    y_test_enc = label_encoder.transform(y_test_labels)
    classes = label_encoder.classes_.tolist()

    # TF-IDF Feature Representation for ANN input
    max_features = 5000
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train_text).toarray()
    X_test_vec = vectorizer.transform(X_test_text).toarray()
    num_features = X_train_vec.shape[1]

    # Construct Feed-Forward Artificial Neural Network Architecture
    # Input Layer (num_features) -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(64, ReLU) -> Dropout(0.2) -> Dense(3, Softmax)
    model = keras.Sequential([
        layers.Input(shape=(num_features,), name='text_tfidf_input'),
        layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4), name='dense_hidden_1'),
        layers.BatchNormalization(name='batch_norm_1'),
        layers.Dropout(0.3, name='dropout_1'),
        layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4), name='dense_hidden_2'),
        layers.BatchNormalization(name='batch_norm_2'),
        layers.Dropout(0.2, name='dropout_2'),
        layers.Dense(len(classes), activation='softmax', name='priority_output')
    ], name='CustomerFeedbackPriorityANN')

    # Compile the model
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # Callbacks: Early Stopping
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    # Train the ANN
    t0 = time.time()
    history = model.fit(
        X_train_vec, y_train_enc,
        epochs=12,
        batch_size=64,
        validation_split=0.15,
        callbacks=[early_stopping],
        verbose=1
    )
    train_duration = time.time() - t0
    print(f"ANN training completed in {train_duration:.1f}s")

    # Plot Training & Validation History Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    axes[0].plot(history.history['loss'], label='Training Loss', color='#e74c3c', lw=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', color='#e67e22', lw=2, linestyle='--')
    axes[0].set_title('ANN Loss Progression (Cross-Entropy)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', color='#2ecc71', lw=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', color='#27ae60', lw=2, linestyle='--')
    axes[1].set_title('ANN Accuracy Progression', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'ann_training_history.png'), dpi=300)
    plt.close()

    # Evaluate on held-out test data
    test_loss, test_acc = model.evaluate(X_test_vec, y_test_enc, verbose=0)
    y_pred_probs = model.predict(X_test_vec, verbose=0)
    y_pred_enc = np.argmax(y_pred_probs, axis=1)
    y_pred_labels = label_encoder.inverse_transform(y_pred_enc)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_test_enc, y_pred_enc, average='macro', zero_division=0)
    _, _, f1_weighted, _ = precision_recall_fscore_support(y_test_enc, y_pred_enc, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test_labels, y_pred_labels, labels=classes)

    print(f"\n[ANN Priority Model Test Evaluation]")
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f} | Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f}")
    print("\nClassification Report:\n", classification_report(y_test_labels, y_pred_labels, target_names=classes, digits=4, zero_division=0))

    # Save ANN Confusion Matrix
    plot_and_save_confusion_matrix(cm, classes, 'ANN Priority Prediction - Confusion Matrix', 'ann_confusion_matrix.png')

    # Save ANN Model and Vectorizer
    model_path = os.path.join(MODELS_DIR, "priority_ann.keras")
    model.save(model_path)
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "ann_vectorizer.pkl"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "ann_label_encoder.pkl"))
    print(f"Saved ANN model to {model_path}")

    ann_results = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_acc),
        'test_precision_macro': float(prec_macro),
        'test_recall_macro': float(rec_macro),
        'test_f1_macro': float(f1_macro),
        'test_f1_weighted': float(f1_weighted),
        'classes': classes,
        'training_time_seconds': round(train_duration, 2),
        'epochs_trained': len(history.history['loss']),
        'classification_report': classification_report(y_test_labels, y_pred_labels, target_names=classes, digits=4, zero_division=0),
        'confusion_matrix': cm.tolist()
    }
    return model, ann_results


def compare_ann_vs_baseline(ann_results, trad_priority_results, best_trad_name):
    """Generates comparison bar chart and table between ANN and best traditional ML priority model."""
    trad_stats = trad_priority_results[best_trad_name]
    
    metrics = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1']
    ann_scores = [
        ann_results['test_accuracy'],
        ann_results['test_precision_macro'],
        ann_results['test_recall_macro'],
        ann_results['test_f1_macro']
    ]
    trad_scores = [
        trad_stats['test_accuracy'],
        trad_stats['test_precision_macro'],
        trad_stats['test_recall_macro'],
        trad_stats['test_f1_macro']
    ]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width/2, trad_scores, width, label=f'Traditional ML ({best_trad_name})', color='#3498db')
    plt.bar(x + width/2, ann_scores, width, label='Artificial Neural Network (Keras)', color='#9b59b6')
    plt.xticks(x, metrics, fontsize=11)
    plt.ylabel('Score (0.0 - 1.0)', fontsize=11)
    plt.title('Priority Prediction: Traditional ML Baseline vs Keras ANN', fontsize=13, fontweight='bold')
    plt.ylim(0, 1.05)
    plt.legend()
    for i in range(len(metrics)):
        plt.text(x[i] - width/2, trad_scores[i] + 0.02, f"{trad_scores[i]:.3f}", ha='center', fontsize=9)
        plt.text(x[i] + width/2, ann_scores[i] + 0.02, f"{ann_scores[i]:.3f}", ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'ann_vs_baseline_comparison.png'), dpi=300)
    plt.close()


def main():
    start_total_time = time.time()
    print("=" * 70)
    print("   AI-POWERED CUSTOMER FEEDBACK ANALYZER: TRAINING PIPELINE   ")
    print("=" * 70)

    # 1. Load Dataset
    print(f"Loading dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} records across {df.shape[1]} columns.")
    print("Columns:", df.columns.tolist())

    # 2. Generate EDA Visualizations
    generate_eda_figures(df)

    # 3. Clean Text using domain preprocessing
    print("\n--- Cleaning Feedback Text ---")
    t0 = time.time()
    df['cleaned_text'] = clean_text_series(df['feedback_text'], lemmatize=True)
    print(f"Text cleaning completed in {time.time() - t0:.1f}s.")

    # 4. Train-Test Split (80/20 Stratified)
    X = df['cleaned_text']
    y_sentiment = df['sentiment']
    y_complaint = df['complaint_type']
    y_priority = df['priority']

    # Stratified split based on sentiment (primary split anchor)
    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        random_state=SEED,
        stratify=df['sentiment']
    )

    X_train = X.iloc[idx_train]
    X_test = X.iloc[idx_test]

    # Task A: Sentiment Analysis
    y_sent_train = y_sentiment.iloc[idx_train]
    y_sent_test = y_sentiment.iloc[idx_test]
    best_sent_pipe, sent_results, best_sent_name = train_and_compare_traditional_models(
        X_train, y_sent_train, X_test, y_sent_test,
        "Sentiment Analysis", "model_comparison_sentiment.png"
    )
    tuned_sent_pipe, sent_tuning_summary = tune_best_model(
        X_train, y_sent_train, X_test, y_sent_test, "Sentiment Analysis"
    )
    # Save best/tuned sentiment pipeline
    joblib.dump(tuned_sent_pipe, os.path.join(MODELS_DIR, "sentiment_pipeline.pkl"))
    # Save sentiment confusion matrix
    cm_sent = confusion_matrix(y_sent_test, tuned_sent_pipe.predict(X_test), labels=tuned_sent_pipe.classes_)
    plot_and_save_confusion_matrix(cm_sent, tuned_sent_pipe.classes_, "Sentiment Analysis - Confusion Matrix", "sentiment_confusion_matrix.png")

    # Task B: Complaint Type Classification
    y_comp_train = y_complaint.iloc[idx_train]
    y_comp_test = y_complaint.iloc[idx_test]
    best_comp_pipe, comp_results, best_comp_name = train_and_compare_traditional_models(
        X_train, y_comp_train, X_test, y_comp_test,
        "Complaint Type Classification", "model_comparison_complaint.png"
    )
    # Save best complaint model
    joblib.dump(best_comp_pipe, os.path.join(MODELS_DIR, "complaint_model.pkl"))
    cm_comp = confusion_matrix(y_comp_test, best_comp_pipe.predict(X_test), labels=best_comp_pipe.classes_)
    plot_and_save_confusion_matrix(cm_comp, best_comp_pipe.classes_, "Complaint Type - Confusion Matrix", "complaint_confusion_matrix.png")

    # Task C: Priority Prediction (Traditional ML Baseline)
    y_prio_train = y_priority.iloc[idx_train]
    y_prio_test = y_priority.iloc[idx_test]
    best_prio_pipe, prio_results, best_prio_name = train_and_compare_traditional_models(
        X_train, y_prio_train, X_test, y_prio_test,
        "Priority Prediction", "model_comparison_priority.png"
    )
    joblib.dump(best_prio_pipe, os.path.join(MODELS_DIR, "priority_pipeline.pkl"))
    cm_prio = confusion_matrix(y_prio_test, best_prio_pipe.predict(X_test), labels=best_prio_pipe.classes_)
    plot_and_save_confusion_matrix(cm_prio, best_prio_pipe.classes_, "Priority Prediction (Traditional ML) - Confusion Matrix", "priority_confusion_matrix.png")

    # Task C (continued): Priority Prediction via Keras Artificial Neural Network (ANN)
    ann_model, ann_results = build_and_train_priority_ann(
        X_train, y_prio_train, X_test, y_prio_test
    )

    # Compare ANN vs Baseline
    compare_ann_vs_baseline(ann_results, prio_results, best_prio_name)

    # 5. Save Comprehensive Metadata
    metadata = {
        'training_timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'dataset_records': len(df),
        'train_records': len(X_train),
        'test_records': len(X_test),
        'tasks': {
            'sentiment': {
                'best_algorithm': best_sent_name,
                'classes': tuned_sent_pipe.classes_.tolist(),
                'test_accuracy': float(accuracy_score(y_sent_test, tuned_sent_pipe.predict(X_test))),
                'all_models': sent_results,
                'hyperparameter_tuning': sent_tuning_summary
            },
            'complaint_type': {
                'best_algorithm': best_comp_name,
                'classes': best_comp_pipe.classes_.tolist(),
                'test_accuracy': float(accuracy_score(y_comp_test, best_comp_pipe.predict(X_test))),
                'all_models': comp_results
            },
            'priority_traditional': {
                'best_algorithm': best_prio_name,
                'classes': best_prio_pipe.classes_.tolist(),
                'test_accuracy': float(accuracy_score(y_prio_test, best_prio_pipe.predict(X_test))),
                'all_models': prio_results
            },
            'priority_ann': {
                'architecture': 'Feed-Forward ANN (Dense 128 -> BatchNorm -> Dropout 0.3 -> Dense 64 -> BatchNorm -> Dropout 0.2 -> Dense 3 Softmax)',
                'test_accuracy': ann_results['test_accuracy'],
                'test_f1_macro': ann_results['test_f1_macro'],
                'test_loss': ann_results['test_loss'],
                'classes': ann_results['classes']
            }
        }
    }

    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"\nModel metadata successfully serialized to: {metadata_path}")

    total_time = time.time() - start_total_time
    print(f"\n==================================================================")
    print(f" ALL TASKS COMPLETED SUCCESSFULLY IN {total_time:.1f}s ({total_time/60:.2f} mins)")
    print(f" Models saved in: {MODELS_DIR}")
    print(f" Figures saved in: {FIGURES_DIR}")
    print(f"==================================================================")


if __name__ == "__main__":
    main()
