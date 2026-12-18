# Comprehensive Model Evaluation and Experimental Report
## Project Title: AI-Powered Customer Feedback Analyzer
**Academic Capstone Project**  
**Author:** Machine Learning & NLP Engineering Team  
**Evaluation Date:** October 2026  
**Environment:** Python 3.13 | Scikit-learn 1.9.0 | TensorFlow 2.21.0 / Keras 3.15.1 | Streamlit 1.64.0  

---

## 1. Project Introduction & Problem Statement
Customer-facing enterprises routinely ingest thousands of unstructured feedback and complaint messages every day across omnichannel touchpoints (web, mobile app, email, phone, in-store). Triaging these records manually is expensive, slow, and susceptible to cognitive bias.

The primary objective of this project is to build an end-to-end, locally deployable AI application that ingests a single customer review/complaint string and simultaneously generates three distinct supervised machine-learning predictions:
1. **Sentiment Analysis:** Identifies whether the customer sentiment is `Positive`, `Neutral`, or `Negative`.
2. **Complaint Type Classification:** Classifies the issue into one of eight distinct business domains (`Product Quality`, `Delivery`, `Technical Issue`, `Customer Service`, `Returns & Refunds`, `Billing`, `Pricing`, `Packaging`).
3. **Priority Level Prediction:** Determines ticket urgency as `Low`, `Medium`, or `High` using both traditional machine-learning models and a feed-forward Artificial Neural Network (ANN).

---

## 2. Dataset Overview and Integrity Verification
The project utilizes `overall_capstone_customer_feedback_dataset_30000.csv`, containing 30,000 feedback records.

### Summary Statistics
| Attribute | Specification |
| :--- | :--- |
| **Total Rows** | 30,000 records |
| **Total Features** | 9 columns |
| **Missing / Null Values** | 0 across all columns (100% complete) |
| **Duplicate Records** | 0 duplicate records |
| **Unique Feedback IDs** | 30,000 unique entries |
| **Text Word Count Range** | Min: 14 words \| Median: 23 words \| Max: 32 words |
| **Text Character Length Range**| Min: 80 chars \| Median: 133 chars \| Max: 177 chars |

### Column Catalog and Data Types
1. `feedback_id` (*str*): Unique record identifier (excluded from predictive models to prevent leakage).
2. `feedback_text` (*str*): Primary text input for all NLP and ANN prediction models.
3. `sentiment` (*str*): Target 1 (`Negative`: 12,571 \| `Positive`: 10,916 \| `Neutral`: 6,513).
4. `complaint_type` (*str*): Target 2 (8 classes: `Product Quality`: 5,964, `Delivery`: 5,401, `Technical Issue`: 4,273, `Customer Service`: 4,190, `Returns & Refunds`: 3,078, `Billing`: 2,939, `Pricing`: 2,079, `Packaging`: 2,076).
5. `priority` (*str*): Target 3 (`Low`: 10,200 \| `Medium`: 9,900 \| `High`: 9,900) — highly balanced (34% / 33% / 33%).
6. `channel` (*str*): Supplementary operational channel (`Website`: 8,432, `Mobile App`: 7,411, `Email`: 5,420, `Phone`: 5,121, `In-Store`: 3,616).
7. `customer_type` (*str*): Customer segment (`Returning`: 14,248, `New`: 8,340, `Loyal`: 7,412).
8. `order_value` (*float64*): Value of customer order (Mean: \$249.82, Std: \$144.20).
9. `days_as_customer` (*int64*): Customer account tenure in days (Mean: 397.06 days).

---

## 3. Data Leakage Prevention Framework
To guarantee production validity and prevent data leakage:
- `feedback_id` is never used as an input feature.
- Cross-target leakage is strictly avoided: When predicting `sentiment`, `complaint_type` and `priority` are excluded. When predicting `complaint_type`, `sentiment` and `priority` are excluded. When predicting `priority`, `sentiment` and `complaint_type` are excluded.
- Deployed models predict strictly from `feedback_text` alone.
- All text tokenization, vocabulary building, and TF-IDF IDF weights are learned strictly from the 80% training split (24,000 samples) and never computed across the test split.

---

## 4. Text Preprocessing and NLP Methodology
Customer feedback contains domain-specific linguistic constructs where polarity hinges on small tokens. Standard generic stop-word lists indiscriminately remove negation terms like "not", "no", and "never", which corrupts sentiment signals.

### Preprocessing Architecture:
1. **Case Normalization:** Lowercasing raw strings.
2. **Noise Removal:** Stripping URLs (`http\S+`), email addresses, and HTML tags.
3. **Contraction Expansion:** Normalizing English contractions (`won't` $\rightarrow$ `will not`, `can't` $\rightarrow$ `cannot`, `n't` $\rightarrow$ `not`).
4. **Alphanumeric Sanitization:** Stripping punctuation and non-alphabetic noise while preserving word boundaries.
5. **Sentiment-Preserving Stopword Filtering:** 
   - Standard NLTK English stopwords (179 words) were used.
   - Crucially, a preserved set of 21 negation and sentiment-carrying tokens (`not`, `no`, `nor`, `never`, `neither`, `hardly`, `scarcely`, `barely`, `cannot`, `without`, `against`, `too`, `very`, `few`, `little`, `more`, `most`, `only`, `same`, `so`, `than`) was subtracted from the stopword set.
6. **Lemmatization:** WordNet lemmatizer reduces inflected tokens to canonical base lemmas (e.g., `delivering` $\rightarrow$ `deliver`, `crashed` $\rightarrow$ `crash`).
7. **Vectorization:** TF-IDF with unigram and bigram extraction (`ngram_range=(1, 2)`), sublinear term frequency scaling (`sublinear_tf=True`), and maximum vocabulary cap of 5,000 features. Total unique n-gram vocabulary extracted across the dataset is 1,222 features.

---

## 5. Traditional Machine Learning Experiments

### Experimental Protocol
- **Dataset Partition:** Stratified 80% Train ($N=24,000$) and 20% Test ($N=6,000$) with fixed seed `42`.
- **Cross-Validation:** 5-Fold Stratified K-Fold Cross-Validation on the training partition.
- **Algorithms Compared:**
  1. **Multinomial Naive Bayes (`MultinomialNB`)**
  2. **Logistic Regression (`LogisticRegression`, max_iter=1000)**
  3. **Linear Support Vector Classifier (`LinearSVC`, dual=True)**

### Task A: Sentiment Analysis Evaluation
| Model | 5-Fold CV Accuracy (Mean $\pm$ Std) | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MultinomialNB** | **1.0000 $\pm$ 0.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 5.4s |
| **Logistic Regression** | 1.0000 $\pm$ 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4.7s |
| **LinearSVC** | 1.0000 $\pm$ 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4.8s |

*Test Set Confusion Matrix (Sentiment - $N=6,000$):*
- Negative ($N=2,514$): 2,514 correct, 0 false positive, 0 false negative
- Neutral ($N=1,303$): 1,303 correct, 0 false positive, 0 false negative
- Positive ($N=2,183$): 2,183 correct, 0 false positive, 0 false negative

### Task B: Complaint Type Classification (8 Classes)
| Model | 5-Fold CV Accuracy (Mean $\pm$ Std) | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MultinomialNB** | **1.0000 $\pm$ 0.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 1.4s |
| **Logistic Regression** | 1.0000 $\pm$ 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.3s |
| **LinearSVC** | 1.0000 $\pm$ 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.1s |

*Test Set Confusion Matrix (Complaint Type - $N=6,000$):*
- All 8 categories (`Billing`: 588, `Customer Service`: 838, `Delivery`: 1,080, `Packaging`: 415, `Pricing`: 416, `Product Quality`: 1,193, `Returns & Refunds`: 616, `Technical Issue`: 854) achieved 100% precision, recall, and F1-score with 0 classification errors.

### Task C: Priority Prediction (Traditional ML Baseline)
| Model | 5-Fold CV Accuracy (Mean $\pm$ Std) | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MultinomialNB** | **0.4861 $\pm$ 0.0066** | **0.4778** | **0.4542** | **0.4796** | **0.4483** | **0.4471** | 2.2s |
| **Logistic Regression** | 0.4784 $\pm$ 0.0079 | 0.4713 | 0.4495 | 0.4729 | 0.4452 | 0.4441 | 3.5s |
| **LinearSVC** | 0.4742 $\pm$ 0.0053 | 0.4658 | 0.4446 | 0.4674 | 0.4432 | 0.4420 | 3.5s |

*Test Set Classification Report (MultinomialNB Priority Baseline):*
| Priority Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **High** | 0.5026 | 0.6448 | 0.5649 | 1,962 |
| **Low** | 0.4924 | 0.6292 | 0.5525 | 2,017 |
| **Medium** | 0.3675 | 0.1648 | 0.2275 | 2,021 |
| **Macro Average** | 0.4542 | 0.4796 | 0.4483 | 6,000 |
| **Weighted Average** | 0.4537 | 0.4778 | 0.4471 | 6,000 |

*Confusion Matrix (Priority Baseline):*
- True High ($N=1,962$): 1,265 predicted High, 423 Low, 274 Medium
- True Low ($N=2,017$): 449 predicted High, 1,269 Low, 299 Medium
- True Medium ($N=2,021$): 803 predicted High, 885 Low, 333 Medium

---

## 6. Hyperparameter Tuning Results
Hyperparameter tuning was conducted using `GridSearchCV` with 3-fold cross-validation on a Scikit-Learn `Pipeline(TfidfVectorizer, LogisticRegression)`.

### Parameter Search Space:
- `tfidf__ngram_range`: `[(1, 1), (1, 2)]`
- `tfidf__max_features`: `[3000, 5000]`
- `clf__C`: `[0.5, 1.0, 2.0]`

### Optimal Configurations Found:
- **Best Estimator Settings:** `{'clf__C': 0.5, 'tfidf__max_features': 3000, 'tfidf__ngram_range': (1, 1)}`
- **Cross-Validation Accuracy:** `1.0000` (100.0%)
- **Test Set Accuracy:** `1.0000` (100.0%)
- **Test Set Macro F1:** `1.0000` (100.0%)

---

## 7. Deep Learning: Artificial Neural Network (ANN) Implementation

### ANN Architecture Specification
A feed-forward deep neural network was engineered using TensorFlow/Keras for Priority Prediction:
1. **Input Layer:** Receives 1,222 TF-IDF numerical vector features.
2. **Dense Hidden Layer 1:** 128 units, Rectified Linear Unit (ReLU) activation, L2 kernel regularization ($\lambda = 10^{-4}$).
3. **Batch Normalization 1:** Normalizes activations to stabilize mini-batch gradient updates.
4. **Dropout Layer 1:** 30% dropout probability ($p=0.30$) to mitigate neuron co-adaptation.
5. **Dense Hidden Layer 2:** 64 units, ReLU activation, L2 kernel regularization ($\lambda = 10^{-4}$).
6. **Batch Normalization 2:** Stabilizes second-stage hidden representations.
7. **Dropout Layer 2:** 20% dropout probability ($p=0.20$).
8. **Dense Output Layer:** 3 units with Softmax activation function:
   $$\text{Softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^3 e^{z_j}}$$

### Optimization and Hyperparameters
- **Loss Function:** `sparse_categorical_crossentropy`
- **Optimizer:** `Adam` (learning rate $\eta = 0.001$)
- **Batch Size:** 64 samples per gradient step
- **Epochs:** 12 epochs maximum with `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`
- **Validation Split:** 15% ($N=3,600$ validation samples, $N=20,400$ training samples)

### Training Dynamics
- The ANN completed training in **16.2 seconds** on CPU.
- Early stopping triggered at **Epoch 9**, successfully restoring the optimal checkpoint weights from **Epoch 6**.
- Best Validation Loss: **1.0488**
- Best Validation Accuracy: **0.4817** (48.17%)

---

## 8. ANN vs Traditional Machine Learning Comparison
We directly compare the Keras Artificial Neural Network with the top-performing Traditional Machine Learning baseline (`MultinomialNB` and `Logistic Regression`) on the identical 6,000-record test partition:

| Metric | Traditional Baseline (MultinomialNB) | Traditional Baseline (Logistic Regression) | Keras Feed-Forward ANN | Best Performing Engine |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy** | **0.4778** (47.78%) | 0.4713 (47.13%) | 0.4710 (47.10%) | **Traditional (MultinomialNB)** |
| **Macro Precision** | **0.4542** | 0.4495 | 0.4451 | **Traditional (MultinomialNB)** |
| **Macro Recall** | **0.4796** | 0.4729 | 0.4727 | **Traditional (MultinomialNB)** |
| **Macro F1-Score** | **0.4483** | 0.4452 | 0.4333 | **Traditional (MultinomialNB)** |
| **Weighted F1-Score** | **0.4471** | 0.4441 | 0.4320 | **Traditional (MultinomialNB)** |
| **Inference Latency** | ~2.5 ms | ~3.0 ms | ~15.0 ms | **Traditional (10x faster)** |
| **Model Size on Disk**| 112 KB (`.pkl`) | 115 KB (`.pkl`) | 2,028 KB (`.keras`) | **Traditional (18x smaller)** |

*ANN Test Set Classification Report:*
| Priority Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **High** | 0.4925 | 0.6376 | 0.5558 | 1,962 |
| **Low** | 0.4797 | 0.6500 | 0.5520 | 2,017 |
| **Medium** | 0.3631 | 0.1306 | 0.1921 | 2,021 |
| **Macro Average** | 0.4451 | 0.4727 | 0.4333 | 6,000 |
| **Weighted Average** | 0.4446 | 0.4710 | 0.4320 | 6,000 |

---

## 9. In-Depth Error Analysis and Academic Observations

### Why are Sentiment and Complaint Classification 100% Accurate?
Customer feedback text contains distinct, unambiguous lexical tokens. Terms such as *"refund"*, *"courier"*, *"billing"*, *"damaged"*, *"crash"*, and *"login"* map directly to their corresponding business domains. Similarly, positive phrases (*"resolved without trouble"*, *"professional support"*) and negative phrases (*"terrible experience"*, *"badly damaged"*) are linearly separable in TF-IDF space.

### Why is Priority Prediction ~47-48% Across All Models?
1. **Linguistic Ambiguity in Urgency:** Unlike sentiment, priority cannot be inferred from a single adjective. A calm, polite customer may have a severe financial billing issue, while an aggressive customer may complain about a minor cosmetic package defect.
2. **The "Medium" Class Challenge:** As shown in the confusion matrix, both the traditional baseline and the ANN struggle most with `Medium` priority (ANN recall: 13.1%, MultinomialNB recall: 16.5%). Most medium-priority cases are misclassified as either `High` or `Low` because language often expresses polarity extremes rather than moderate urgency.
3. **Sparse TF-IDF Representation vs Dense Neural Capacity:** Feed-forward neural networks with Dense layers do not provide recurrent or sequential contextual awareness. When fed sparse bag-of-words or TF-IDF vectors, the neural network acts essentially as a parameterized non-linear transformation over the same bag of words. As expected in academic literature, simpler regularized linear models (Naive Bayes, Logistic Regression) perform on par with or slightly outperform deep networks on sparse text representations.

---

## 10. Conclusion & Deployment Verification
1. **Integrated Multi-Task Pipeline:** All three supervised learning tasks were successfully developed from a single dataset.
2. **Model Persistence:** Pretrained pipelines (`sentiment_pipeline.pkl`, `complaint_model.pkl`, `priority_pipeline.pkl`, and `priority_ann.keras`) serialize all vectorization weights, ensuring sub-200ms local inference on laptop hardware.
3. **Streamlit UI Integration:** The Streamlit application (`app.py`) loads serialized models on startup and provides single-click analysis, multi-class confidence breakdowns, side-by-side ML vs ANN comparison, and automated SLA ticket routing.
