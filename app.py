"""
AI-POWERED CUSTOMER FEEDBACK ANALYZER
Interactive Streamlit Web Application

This web application accepts raw customer feedback text and produces three
simultaneous machine-learning predictions from a single record:
1. Sentiment Analysis (Positive, Neutral, Negative)
2. Complaint Type Classification (8 distinct business categories)
3. Priority Prediction (Low, Medium, High) with choice of Traditional ML or Keras ANN
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import streamlit as st

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.predict import CustomerFeedbackPredictor

# Page Configuration
st.set_page_config(
    page_title="AI Customer Feedback Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .result-card {
        padding: 1.2rem;
        border-radius: 10px;
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #64748b;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        margin-top: 0.3rem;
        margin-bottom: 0.2rem;
    }
    .badge-positive { color: #16a34a; }
    .badge-neutral { color: #d97706; }
    .badge-negative { color: #dc2626; }
    .badge-low { color: #16a34a; }
    .badge-medium { color: #d97706; }
    .badge-high { color: #dc2626; }
    .badge-category { color: #2563eb; }
    .recommendation-box {
        padding: 1rem;
        background-color: #eff6ff;
        border-left: 4px solid #3b82f6;
        border-radius: 4px;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading NLP and Deep Learning models...")
def get_predictor():
    """Initializes and caches the multi-task prediction engine."""
    return CustomerFeedbackPredictor()


# Curated Demo Samples matching Project Spec
SAMPLE_FEEDBACKS = {
    "-- Select a sample demo feedback --": "",
    "Late Delivery & Damage (High Priority)": "The product arrived two days late and the package was badly damaged. I also had difficulty getting support to respond.",
    "Resolved Billing Issue (Positive - Low Priority)": "Everything worked out well in the end. The billing team resolved the charge issue without any trouble.",
    "System Crash during Checkout (Negative - Technical)": "The application keeps crashing every time I try to complete my checkout process. Very frustrating.",
    "Expensive Subscription (Pricing Feedback)": "The pricing of the monthly subscription is way too high compared to the features currently offered.",
    "Defective Hardware (Product Quality Issue)": "The build quality of the item is substandard and the main button stopped functioning on the second day."
}


def main():
    try:
        predictor = get_predictor()
    except Exception as e:
        st.error(f"Error loading trained models: {e}. Please ensure train_models.py has been run.")
        return

    # Sidebar: Project Details & Configuration
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
        st.title("Settings & Specs")
        
        st.markdown("### **Priority Inference Engine**")
        priority_engine = st.radio(
            "Select algorithm for Priority:",
            options=["ann", "traditional"],
            format_func=lambda x: "Keras Artificial Neural Network (ANN)" if x == "ann" else "Traditional Scikit-Learn Model",
            index=0,
            help="Switch between the Keras feed-forward neural network and traditional Scikit-Learn classification."
        )

        st.markdown("---")
        st.markdown("### **Project Architecture**")
        st.markdown("""
        - **Dataset Size:** 30,000 records
        - **Preprocessing:** NLTK + Contractions + Negation preservation
        - **Vectorization:** TF-IDF (N-gram 1-2)
        - **Sentiment:** MultinomialNB / LogReg (100% test acc)
        - **Complaint:** MultinomialNB / LogReg (100% test acc)
        - **Priority:** ANN Dense (128->64->3) vs ML Baseline
        """)

        st.markdown("---")
        st.info("💡 **Capstone Viva Note:** Demonstrates Month 1 (ML Foundations), Month 2 (NLP & TF-IDF), and Month 3 (Keras ANN) integrated into one unified interface.")

    # Main Header
    st.markdown("<div class='main-title'>AI-POWERED CUSTOMER FEEDBACK ANALYZER</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Multi-Task Supervised Natural Language Processing & Deep Learning Platform</div>", unsafe_allow_html=True)

    # Tabs for Navigation
    tab_single, tab_batch, tab_eda = st.tabs(["🔍 Feedback Analyzer", "📂 Batch Analysis", "📊 Model Evaluation & EDA"])

    with tab_single:
        # Sample selection helper
        selected_sample_key = st.selectbox("Quick Demo Samples:", list(SAMPLE_FEEDBACKS.keys()))
        default_text = SAMPLE_FEEDBACKS[selected_sample_key] if selected_sample_key else ""

        # Feedback Input
        user_input = st.text_area(
            "Enter customer feedback or complaint text:",
            value=default_text,
            height=120,
            placeholder="Type or paste customer feedback here..."
        )

        col_btn1, col_btn2 = st.columns([1, 6])
        with col_btn1:
            analyze_clicked = st.button("🚀 ANALYZE", type="primary", use_container_width=True)

        if analyze_clicked:
            if not user_input or not user_input.strip():
                st.warning("⚠️ Please enter customer feedback text before clicking Analyze.")
            else:
                with st.spinner("Analyzing text across all three ML pipelines..."):
                    result = predictor.predict(user_input, priority_engine=priority_engine)

                st.success(f"Analysis completed in **{result['latency_ms']} ms** using `{result['priority']['engine']}`.")

                # Three Main KPI Output Cards
                col1, col2, col3 = st.columns(3)

                # 1. Sentiment Card
                sent_label = result['sentiment']['label']
                sent_color = "badge-positive" if sent_label == "Positive" else ("badge-negative" if sent_label == "Negative" else "badge-neutral")
                with col1:
                    st.markdown(f"""
                    <div class='result-card'>
                        <div class='metric-title'>Sentiment Analysis</div>
                        <div class='metric-value {sent_color}'>{sent_label}</div>
                        <div>Confidence: <b>{result['sentiment']['confidence_pct']}</b></div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.caption("Class Probabilities:")
                    df_sent_probs = pd.DataFrame(list(result['sentiment']['probabilities'].items()), columns=['Sentiment', 'Probability'])
                    st.bar_chart(df_sent_probs.set_index('Sentiment'), height=150)

                # 2. Complaint Type Card
                comp_label = result['complaint_type']['label']
                with col2:
                    st.markdown(f"""
                    <div class='result-card'>
                        <div class='metric-title'>Complaint Classification</div>
                        <div class='metric-value badge-category'>{comp_label}</div>
                        <div>Confidence: <b>{result['complaint_type']['confidence_pct']}</b></div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.caption("Class Probabilities:")
                    df_comp_probs = pd.DataFrame(list(result['complaint_type']['probabilities'].items()), columns=['Category', 'Probability'])
                    st.bar_chart(df_comp_probs.set_index('Category'), height=150)

                # 3. Priority Card
                prio_label = result['priority']['label']
                prio_color = "badge-low" if prio_label == "Low" else ("badge-high" if prio_label == "High" else "badge-medium")
                with col3:
                    st.markdown(f"""
                    <div class='result-card'>
                        <div class='metric-title'>Priority Level ({priority_engine.upper()})</div>
                        <div class='metric-value {prio_color}'>{prio_label}</div>
                        <div>Confidence: <b>{result['priority']['confidence_pct']}</b></div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.caption("Class Probabilities:")
                    df_prio_probs = pd.DataFrame(list(result['priority']['probabilities'].items()), columns=['Priority', 'Probability'])
                    st.bar_chart(df_prio_probs.set_index('Priority'), height=150)

                # Engine Comparison (Traditional ML vs ANN)
                st.markdown("### 🔬 Priority Engine Side-by-Side Comparison")
                comp_col1, comp_col2 = st.columns(2)
                with comp_col1:
                    trad = result['priority_comparison']['traditional_ml']
                    st.info(f"**Traditional ML Model:** `{trad['label']}` (Confidence: {trad['confidence_pct']})")
                with comp_col2:
                    ann = result['priority_comparison']['neural_network_ann']
                    st.info(f"**Keras Neural Network (ANN):** `{ann['label']}` (Confidence: {ann['confidence_pct']})")

                # Actionable Recommendation & Routing
                sla_hours = "2 Hours (Urgent Escalation)" if prio_label == "High" else ("24 Hours (Standard Queue)" if prio_label == "Medium" else "72 Hours (Routine)")
                st.markdown(f"""
                <div class='recommendation-box'>
                    <b>Recommended Customer Service Routing:</b><br>
                    Assign ticket to the <b>{comp_label} Operations Team</b> with <b>{prio_label} Priority</b> SLA target of <b>{sla_hours}</b>.
                </div>
                """, unsafe_allow_html=True)

    with tab_batch:
        st.markdown("### 📂 Batch Feedback Tester")
        st.markdown("Upload a CSV file containing a `feedback_text` column or test pre-loaded batch samples.")
        
        batch_samples = pd.DataFrame({
            'feedback_text': [
                "The product arrived two days late and the package was badly damaged.",
                "Everything worked out well in the end. The billing team resolved the charge issue.",
                "Customer support representative was very rude and closed my ticket without helping.",
                "Pricing is somewhat high, but the overall product quality is acceptable.",
                "Returns and refunds process was smooth and hassle-free."
            ]
        })
        
        st.write("Sample Batch Inputs:")
        st.dataframe(batch_samples, use_container_width=True)

        if st.button("Run Batch Prediction"):
            with st.spinner("Processing batch records..."):
                results = []
                for text in batch_samples['feedback_text']:
                    res = predictor.predict(text, priority_engine=priority_engine)
                    results.append({
                        'Feedback': text,
                        'Sentiment': res['sentiment']['label'],
                        'Complaint Type': res['complaint_type']['label'],
                        'Priority': res['priority']['label'],
                        'Priority Engine': res['priority']['engine']
                    })
                df_results = pd.DataFrame(results)
                st.success("Batch processing complete!")
                st.dataframe(df_results, use_container_width=True)

    with tab_eda:
        st.markdown("### 📊 Model Evaluation & Dataset Insights")
        figures_dir = os.path.join(BASE_DIR, "results", "figures")
        
        eda_options = [
            ("Sentiment Distribution", "sentiment_distribution.png"),
            ("Complaint Type Distribution", "complaint_type_distribution.png"),
            ("Priority Distribution", "priority_distribution.png"),
            ("Sentiment vs Priority Correlation", "sentiment_priority_crosstab.png"),
            ("ANN vs ML Baseline Comparison", "ann_vs_baseline_comparison.png"),
            ("ANN Training History (Loss & Accuracy)", "ann_training_history.png"),
            ("ANN Confusion Matrix", "ann_confusion_matrix.png"),
            ("Sentiment Model Confusion Matrix", "sentiment_confusion_matrix.png"),
            ("Complaint Type Confusion Matrix", "complaint_confusion_matrix.png")
        ]
        
        selected_plot_label = st.selectbox("Select figure to inspect:", [opt[0] for opt in eda_options])
        selected_file = next(f for label, f in eda_options if label == selected_plot_label)
        fig_path = os.path.join(figures_dir, selected_file)
        
        if os.path.exists(fig_path):
            st.image(fig_path, caption=selected_plot_label, use_container_width=True)
        else:
            st.warning(f"Figure file {selected_file} not found. Please run src/train_models.py.")


if __name__ == "__main__":
    main()
