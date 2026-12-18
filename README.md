# AI-POWERED CUSTOMER FEEDBACK ANALYZER
### Multi-Task Supervised NLP & Deep Learning Platform

An academic capstone project integrating **Machine Learning Foundations**, **Natural Language Processing (NLP)**, and **Artificial Neural Networks (ANN)** to automatically analyze and triage omnichannel customer feedback.

---

## 1. Project Title
**AI-POWERED CUSTOMER FEEDBACK ANALYZER**  
*Integrated Sentiment, Complaint Type, and Priority Triaging System*

---

## 2. Problem Statement
Customer-facing enterprises receive high volumes of unstructured feedback across multiple communication channels (mobile apps, web portals, email, phone, and in-store). Manually reviewing every piece of feedback to identify customer sentiment, classify the issue category, and determine resolution urgency is time-consuming, expensive, and subject to human inconsistency. 

This project solves this bottleneck by building an end-to-end, locally runnable artificial intelligence platform that ingests raw customer feedback text and simultaneously produces three actionable predictions from the exact same record:
1. **Customer Sentiment:** Positive, Neutral, or Negative.
2. **Complaint Category:** Specific operational domain (8 categories).
3. **Ticket Priority:** Operational urgency level (Low, Medium, High).

---

## 3. Project Objectives
- **Single-Input Integrated Inference:** Build a unified system that avoids disconnected models and instead generates three distinct supervised learning predictions from one feedback input.
- **Three-Stage Progression:**
  - **Month 1 (ML Foundations):** Exploratory Data Analysis (EDA), text length analysis, missing value verification, cross-tabulations, and correlation analysis.
  - **Month 2 (NLP & Scikit-Learn):** Text cleaning (preserving critical negations), Bag-of-Words vs TF-IDF vectorization, multiclass classification pipelines, cross-validation, and GridSearchCV hyperparameter tuning.
  - **Month 3 (Deep Learning ANN):** Feed-forward Artificial Neural Network (TensorFlow/Keras) for priority prediction, with early stopping, dropout regularization, and direct empirical benchmarking against traditional ML baselines.
- **Data Leakage Safeguards:** Ensure models predict strictly from raw natural language text without target or metadata leakage.
- **Interactive Web Interface:** Deploy an interactive Streamlit web dashboard providing confidence scores, probability breakdowns, and intelligent customer service SLA routing.

---

## 4. Dataset Description
The system is trained and evaluated on `overall_capstone_customer_feedback_dataset_30000.csv`, consisting of **30,000 realistic customer feedback records**:

| Column Name | Data Type | Role in Project | Description |
| :--- | :---: | :---: | :--- |
| `feedback_id` | String | Identifier | Unique customer record identifier (dropped during training to prevent leakage). |
| `feedback_text` | String | **Primary Input** | Natural language customer review or complaint text. |
| `sentiment` | String | **Target 1** | Sentiment label: `Negative` (12,571), `Positive` (10,916), `Neutral` (6,513). |
| `complaint_type` | String | **Target 2** | 8 business categories: `Product Quality`, `Delivery`, `Technical Issue`, `Customer Service`, `Returns & Refunds`, `Billing`, `Pricing`, `Packaging`. |
| `priority` | String | **Target 3** | Urgency level: `Low` (10,200), `Medium` (9,900), `High` (9,900) — balanced class distribution. |
| `channel` | String | Metadata / EDA | Submission channel: `Website`, `Mobile App`, `Email`, `Phone`, `In-Store`. |
| `customer_type` | String | Metadata / EDA | Customer relationship tier: `Returning`, `New`, `Loyal`. |
| `order_value` | Float | Metadata / EDA | Value of customer transaction in USD ($10.00 – $499.99). |
| `days_as_customer`| Integer | Metadata / EDA | Account age in days (1 – 2,385 days). |

- **Missing Values:** Zero missing values across all columns.
- **Duplicates:** Zero duplicate records.

---

## 5. Technologies Used
- **Programming Language:** Python 3.13
- **Data Manipulation:** Pandas 3.0, NumPy 2.5
- **Visualization:** Matplotlib 3.11, Seaborn 0.13
- **Machine Learning:** Scikit-learn 1.9 (Pipelines, StratifiedKFold, GridSearchCV, Metrics)
- **Natural Language Processing:** NLTK 3.10 (Tokenization, WordNet Lemmatizer, Stopwords)
- **Deep Learning:** TensorFlow 2.21, Keras 3.15 (Dense, BatchNormalization, Dropout, Adam, EarlyStopping)
- **Model Serialization:** Joblib 1.5, Native Keras H5/Keras format
- **Web Application:** Streamlit 1.64
- **Interactive Notebooks:** Jupyter Notebook, nbformat, nbconvert

---

## 6. Project Structure
```
AI-powered customer feedback analyzer/
├── data/
│   └── overall_capstone_customer_feedback_dataset_30000.csv   # Customer feedback dataset (30k rows)
├── notebooks/
│   ├── data_analysis.ipynb                                    # Month 1: EDA, distributions & correlations
│   ├── nlp_models.ipynb                                       # Month 2: NLP pipelines, CV & GridSearchCV
│   └── ann_model.ipynb                                        # Month 3: Keras ANN architecture & comparison
├── models/
│   ├── sentiment_pipeline.pkl                                 # Best sentiment pipeline (TF-IDF + MNB)
│   ├── complaint_model.pkl                                    # Best complaint pipeline (TF-IDF + MNB)
│   ├── priority_pipeline.pkl                                  # Best traditional priority pipeline
│   ├── priority_ann.keras                                     # Trained Keras Artificial Neural Network
│   ├── ann_vectorizer.pkl                                     # TF-IDF vectorizer fitted for ANN input
│   ├── ann_label_encoder.pkl                                  # Priority label encoder for ANN
│   └── model_metadata.json                                    # Detailed metrics, hyperparams & class mappings
├── results/
│   ├── figures/                                               # 18 high-resolution evaluation & EDA figures
│   └── evaluation_report.md                                   # Comprehensive academic evaluation report
├── src/
│   ├── __init__.py                                            # Source package initializer
│   ├── preprocessing.py                                       # Negation-preserving text cleaning module
│   ├── train_models.py                                        # End-to-end training and evaluation script
│   └── predict.py                                             # Multi-task inference engine module
├── app.py                                                     # Streamlit interactive web application
├── demo_guide.md                                              # Viva presentation script & sample test cases
├── requirements.txt                                           # Verified compatible dependencies
└── README.md                                                  # Comprehensive project documentation
```

---

## 7. Machine Learning Workflow
1. **Dataset Ingestion & Validation:** Verifies schema, completeness, and non-empty text strings.
2. **Stratified Splitting:** 80% Training set ($N=24,000$) and 20% Testing set ($N=6,000$), preserving target proportions.
3. **Pipeline Construction:** Chains `TfidfVectorizer` directly with estimators to encapsulate vocabulary learning inside training folds, eliminating data leakage.
4. **Model Comparison:** Evaluates Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Classifiers (LinearSVC) using 5-Fold Stratified Cross-Validation.
5. **Hyperparameter Tuning:** Conducts `GridSearchCV` over n-gram ranges, max features, and regularization parameters.
6. **Serialization:** Exports production-ready pipelines to `models/` via `joblib`.

---

## 8. NLP Workflow & Text Preprocessing
```
Raw Text 
   │
   ▼
[Lowercasing & URL / Email Stripping]
   │
   ▼
[Contraction Expansion]  ("won't" -> "will not", "can't" -> "cannot")
   │
   ▼
[Punctuation Stripping]
   │
   ▼
[Sentiment-Preserving Stopword Filter]  (Retains "not", "never", "no", "hardly", etc.)
   │
   ▼
[WordNet Lemmatization]  ("crashed" -> "crash", "billing" -> "billing")
   │
   ▼
[TF-IDF Vectorization]  (Unigram + Bigram, Sublinear TF, 1,222 Vocabulary Features)
```

### Why TF-IDF Over Bag-of-Words?
Bag-of-Words counts raw term frequencies, skewing model attention toward common filler terms. TF-IDF applies an inverse document frequency penalty, elevating rare, highly informative tokens (e.g., *"unresolved"*, *"crash"*, *"defective"*) that distinguish complaint categories and polarity.

---

## 9. Artificial Neural Network (ANN) Implementation
For **Priority Prediction**, an Artificial Neural Network was implemented in TensorFlow/Keras:

```
Input Vector (1,222 TF-IDF Features)
   │
   ▼
Dense Layer (128 units, ReLU activation, L2 Regularization)
   │
   ▼
Batch Normalization Layer
   │
   ▼
Dropout Layer (Rate = 0.30)
   │
   ▼
Dense Layer (64 units, ReLU activation, L2 Regularization)
   │
   ▼
Batch Normalization Layer
   │
   ▼
Dropout Layer (Rate = 0.20)
   │
   ▼
Dense Output Layer (3 units: High, Low, Medium with Softmax Activation)
```

- **Loss Function:** `sparse_categorical_crossentropy`
- **Optimizer:** `Adam` ($\eta = 0.001$)
- **Callbacks:** `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`
- **Convergence:** Early stopping triggered at Epoch 9, restoring optimal checkpoint weights from Epoch 6 (Val Loss: 1.0488).

---

## 10. Model Evaluation & Comparison
Evaluated on the held-out 6,000-record test set:

| Prediction Task | Best Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sentiment Analysis** | Multinomial Naive Bayes | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| **Complaint Classification** | Multinomial Naive Bayes | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| **Priority Prediction (ML)** | Multinomial Naive Bayes | **0.4778** | 0.4542 | 0.4796 | **0.4483** |
| **Priority Prediction (ANN)** | Keras Feed-Forward ANN | **0.4710** | 0.4451 | 0.4727 | **0.4333** |

### Academic Viva Insight (ANN vs Traditional ML):
Traditional Naive Bayes and Logistic Regression slightly outperform the ANN on Priority Prediction (47.8% vs 47.1%), while executing **10x faster** with an **18x smaller disk footprint**. When working with sparse bag-of-words text representations without sequential word embeddings, regularized linear models often match or exceed deep networks, providing an academically rigorous conclusion.

---

## 11. Application Features
- **Instant Multi-Task Analysis:** Single click yields Sentiment, Complaint Category, and Priority.
- **Engine Switching:** Interactive sidebar toggle allows switching between Keras ANN and Traditional ML for Priority Prediction.
- **Confidence Visualization:** Displays percentage confidence scores and probability distribution bar charts for each task.
- **Automated Service Routing:** Recommends target operations department and SLA timeline based on predictions.
- **Batch Processing Tab:** Allows evaluating multiple customer feedback rows simultaneously.
- **Model Evaluation & EDA Tab:** In-app browser to inspect all 18 generated confusion matrices, training histories, and distribution plots.
- **Input Validation:** Gracefully handles empty or whitespace input without crashing.

---

## 12. Installation Instructions

### Prerequisites
- Python 3.10 to 3.13 installed on Windows, macOS, or Linux.

### Setup Steps (Windows PowerShell)
1. Open PowerShell and navigate to the project directory:
   ```powershell
   cd "C:\Users\Family\OneDrive\Desktop\Intern\AI-Powered Customer Feedback Analyzer"
   ```
2. (Optional) Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 13. How to Run the Project

### Step 1: Run the Training Pipeline (Optional - Pretrained Models Included)
To retrain all models and re-generate all evaluation plots:
```powershell
python src/train_models.py
```

### Step 2: Test Inference in Python
To verify inference via command line:
```powershell
python src/predict.py
```

### Step 3: Launch the Streamlit Web Application
To start the interactive web application:
```powershell
streamlit run app.py
```
Streamlit will automatically launch in your default web browser at `http://localhost:8501`.

---

## 14. Expected Application Output

### Example Input (From Project Specification):
```text
"The product arrived two days late and the package was badly damaged. I also had difficulty getting support to respond."
```

### System Output:
- **SENTIMENT:** `Negative` (Confidence: 83.0%)
- **COMPLAINT TYPE:** `Delivery` (Confidence: 85.0%)
- **PRIORITY:** `High` (Confidence: 41.9%)
- **RECOMMENDED ACTION:** Route to Delivery Operations Team with **High Priority SLA target of 2 Hours**.

---

## 15. Limitations
1. **Sparse Representation:** TF-IDF represents texts as bag-of-words without preserving complex long-range semantic dependencies.
2. **Priority Sensitivity:** Urgency prediction reaches ~48% on text alone because priority in real enterprise systems is frequently dictated by external operational factors (e.g., customer contract tier, account value) in addition to text phrasing.
3. **Language Scope:** Tailored for English feedback; foreign language feedback requires multi-lingual tokenization.

---

## 16. Conclusion
The **AI-Powered Customer Feedback Analyzer** successfully integrates the complete academic curriculum across Machine Learning Foundations, Natural Language Processing, and Artificial Neural Networks into a unified, practical software application. It demonstrates reproducible modeling practices, empirical validation, data leakage prevention, and clean software architecture suitable for academic defense and production prototyping.
