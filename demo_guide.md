# Demonstration and Viva Presentation Guide
## Project: AI-Powered Customer Feedback Analyzer

This guide provides a step-by-step roadmap for demonstrating the project during evaluation or a capstone viva examination.

---

## 1. Project Introduction & Problem Statement (1 Minute)

### Key Speaking Points:
- *"Good morning/afternoon. Today I am presenting our capstone project: the **AI-Powered Customer Feedback Analyzer**."*
- *"Modern enterprises receive thousands of customer reviews and complaints every day across apps, websites, emails, and stores. Manually reading each message to gauge sentiment, assign categories, and decide urgency causes massive operational bottlenecks."*
- *"Our solution is an integrated, multi-task AI system. Instead of building three disconnected projects, we train three distinct supervised models on the exact same customer feedback dataset to output three simultaneous predictions from a single user input: **Sentiment**, **Complaint Category**, and **Ticket Priority**."*

---

## 2. Dataset Overview & Data Leakage Prevention (1 Minute)

### Key Speaking Points:
- *"We used a comprehensive dataset of **30,000 customer feedback records** across 9 columns."*
- *"We performed thorough data inspection in our first notebook (`data_analysis.ipynb`), confirming **zero missing values** and **zero duplicate records**."*
- *"Crucially, we enforced a strict **Data Leakage Prevention Framework**:"*
  - *`feedback_id` is excluded from all models.*
  - *When predicting sentiment, complaint type and priority are never used.*
  - *When predicting complaint type, sentiment and priority are never used.*
  - *All inference models predict strictly from raw customer text alone, ensuring real-world operational viability.*

---

## 3. NLP Preprocessing & Feature Extraction (1-2 Minutes)

### Key Speaking Points:
- *"Why can't raw text be directly fed into machine learning algorithms? Traditional models like Logistic Regression or Neural Networks require fixed-size numerical vectors, whereas human text has variable lengths and non-numeric characters."*
- *"Our preprocessing pipeline (`src/preprocessing.py`) performs:"*
  1. *URL, email, and HTML stripping.*
  2. *Contraction expansion (`won't` $\rightarrow$ `will not`, `can't` $\rightarrow$ `cannot`).*
  3. *Domain-tailored stopword removal: **Most importantly, we preserved 21 negation words** like 'not', 'no', 'never', 'hardly' so negative sentiment isn't stripped away.*
  4. *WordNet Lemmatization.*
- *"For vectorization, we implemented both Bag of Words (BoW) and **TF-IDF (Term Frequency-Inverse Document Frequency)**. We selected TF-IDF because it discounts ubiquitous terms while assigning higher weights to domain-discriminative keywords."*

---

## 4. Traditional Machine Learning Models (Month 2) (2 Minutes)

### Key Speaking Points:
- *"We built three separate Scikit-Learn classification pipelines comparing **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear Support Vector Classifier (LinearSVC)** using 5-Fold Stratified Cross-Validation on 24,000 training records and evaluated on 6,000 held-out test records."*
- *"**Task 1: Sentiment Analysis** achieves **100% test accuracy** across Positive, Neutral, and Negative classes."*
- *"**Task 2: Complaint Classification** achieves **100% test accuracy** across all 8 business domains (`Billing`, `Delivery`, `Product Quality`, etc.)."*
- *"**Hyperparameter Tuning:** We performed **GridSearchCV** tuning TF-IDF n-grams (`(1,1)` vs `(1,2)`), maximum features, and regularization `C`, confirming optimal convergence."*

---

## 5. Artificial Neural Network (ANN) Implementation (Month 3) (2 Minutes)

### Key Speaking Points:
- *"For **Priority Prediction**, we engineered a deep feed-forward Artificial Neural Network in TensorFlow/Keras (`ann_model.ipynb`)."*
- *"**Architecture:**"*
  - *Input Layer: 1,222 TF-IDF numerical text features.*
  - *Dense Hidden Layer 1: 128 neurons with ReLU activation and L2 weight regularization.*
  - *Batch Normalization 1 & Dropout (30%): Mitigates neuron co-adaptation and prevents overfitting.*
  - *Dense Hidden Layer 2: 64 neurons with ReLU activation and Batch Normalization & Dropout (20%).*
  - *Output Layer: 3 neurons with Softmax activation to output calibrated class probabilities.*
- *"**Optimizer & Loss:** Trained with **Adam optimizer** ($\eta = 0.001$) and **Sparse Categorical Cross-Entropy loss**."*
- *"**Early Stopping:** Trained for up to 12 epochs, automatically halting at Epoch 9 and restoring optimal weights from Epoch 6."*

---

## 6. Model Evaluation: ANN vs Traditional ML Baseline (2 Minutes)

### Key Speaking Points:
- *"An important academic requirement of this capstone was to rigorously compare the Keras ANN against the traditional ML baseline without assuming deep learning is automatically superior."*
- *"**Evaluation Results on Held-Out Test Set (N=6,000):**"*
  - *Traditional Baseline (MultinomialNB): **47.78% accuracy**, Macro F1: **0.4483**.*
  - *Keras Neural Network (ANN): **47.10% accuracy**, Macro F1: **0.4333**.*
- *"**Why do both models perform comparably on Priority?**"*
  1. *Priority in customer service is inherently more ambiguous than sentiment; priority often depends on business context (order value, account tier) rather than vocabulary alone.*
  2. *Because the input is sparse bag-of-words TF-IDF without sequential embeddings, non-linear dense layers do not provide a significant advantage over regularized linear classifiers.*
  3. *The traditional model runs **10x faster** with an 18x smaller disk footprint (112 KB vs 2.0 MB).*

---

## 7. Live Streamlit Application Demonstration (3 Minutes)

### How to Launch the Application:
Open PowerShell in the project directory and run:
```powershell
streamlit run app.py
```

### Demonstration Test Cases to Present:

#### Test Case 1: Delivery Issue (From Project Specification PDF)
- **Input Text:**
  ```text
  The product arrived two days late and the package was badly damaged. I also had difficulty getting support to respond.
  ```
- **Expected Model Output:**
  - **Sentiment:** `Negative` (Confidence: ~83%)
  - **Complaint Type:** `Delivery` (Confidence: ~85%)
  - **Priority (ANN):** `High` (Confidence: ~42%)
- **Speaking Point:** *"Notice that this matches the exact example specified in the project problem statement. The application immediately identifies negative sentiment, tags Delivery, marks it as High priority, and routes it to the Delivery Operations team with a 2-hour SLA."*

#### Test Case 2: Resolved Billing Issue
- **Input Text:**
  ```text
  Everything worked out well in the end. The billing team resolved the charge issue without any trouble.
  ```
- **Expected Model Output:**
  - **Sentiment:** `Positive` (Confidence: ~99.7%)
  - **Complaint Type:** `Billing` (Confidence: ~100.0%)
  - **Priority (ANN):** `Low` (Confidence: ~42.3%)

#### Test Case 3: Technical Software Crash
- **Input Text:**
  ```text
  The application keeps crashing every time I try to complete my checkout process. Very frustrating.
  ```
- **Expected Model Output:**
  - **Sentiment:** `Negative` (Confidence: ~78.0%)
  - **Complaint Type:** `Technical Issue` (Confidence: ~99.9%)
  - **Priority (ANN):** `Medium` / `High`

#### Test Case 4: Subscription Pricing
- **Input Text:**
  ```text
  The pricing of the monthly subscription is way too high compared to the features currently offered.
  ```
- **Expected Model Output:**
  - **Sentiment:** `Negative` (Confidence: ~77.2%)
  - **Complaint Type:** `Pricing` (Confidence: ~100.0%)
  - **Priority:** `Low`

---

## 8. Viva Questions & Model Answers

### Q1: Why did you use TF-IDF instead of simple Bag of Words?
**Answer:** *"Bag of Words only counts raw term frequencies. Common words that appear across all documents receive high counts even if they provide zero discriminatory signal. TF-IDF penalizes words that appear across many documents (via Inverse Document Frequency) and boosts keywords that uniquely define specific complaints (e.g., 'refund', 'charge', 'crash')."*

### Q2: Why is `feedback_id` dropped during training?
**Answer:** *"The feedback ID is an arbitrary surrogate key. If included, tree models or memorizing algorithms might overfit to the ID format, creating severe data leakage. To ensure the model generalizes to new, real-world customer complaints, it must learn solely from the natural language text."*

### Q3: Why didn't the ANN outperform Naive Bayes or Logistic Regression on Priority?
**Answer:** *"This is a classic NLP finding: when working with sparse TF-IDF vectors (n-gram frequencies), the inputs are linear combinations of word counts. Without sequential word embeddings (like Word2Vec or recurrent memory cells), fully connected Dense layers do not capture grammar or sequence. Furthermore, Priority assignment in real customer records depends heavily on external operational factors rather than explicit emotional words alone."*

### Q4: How does the application avoid retraining models each time a user submits text?
**Answer:** *"We serialized all trained pipelines, vectorizers, and the Keras neural network using Joblib and Keras H5/Native `.keras` formats into the `models/` folder. During startup, `app.py` loads the pre-trained weights once into memory using `@st.cache_resource`, enabling inference latencies under 20 milliseconds per review."*
