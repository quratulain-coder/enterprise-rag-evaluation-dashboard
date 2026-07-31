import streamlit as st
import pandas as pd
from langchain_core.documents import Document
from rag_pipeline import run_rag_pipeline
from evaluator import evaluate_rag_system

st.set_page_config(page_title="Enterprise RAG Evaluation Dashboard", layout="wide")
st.title("📊 Enterprise RAG Evaluation & Parameter Optimization Dashboard")

# Mock Ground-Truth Dataset for Evaluation
MOCK_QUERIES = [
    {"question": "What is our company's remote work policy?", "ground_truth": "Employees can work remotely up to 3 days per week with manager approval."},
    {"question": "How is production data secured?", "ground_truth": "Production data is encrypted at rest using AES-256 and in transit via TLS 1.3."}
]

# Sidebar Parameters for Optimization
st.sidebar.header("🔧 RAG Parameters Tuning")
chunk_size = st.sidebar.slider("Chunk Size (Tokens)", 100, 1000, 500, step=50)
chunk_overlap = st.sidebar.slider("Chunk Overlap (Tokens)", 10, 200, 50, step=10)

# Main Area Document Uploader
st.subheader("1. Ingest Knowledge Base Documents")
uploaded_text = st.text_area(
    "Paste Corporate Wiki/Data Content Here:",
    value="Our remote work policy permits staff to work remotely up to 3 days a week. All production data systems are strictly secured. We apply AES-256 encryption at rest and TLS 1.3 encryption for any in-transit packets."
)

if st.button("🚀 Run Pipeline Evaluation Over Dataset"):
    if uploaded_text:
        documents = [Document(page_content=uploaded_text)]
        
        with st.spinner("Processing RAG Generation & Dynamic Chunking..."):
            eval_records = run_rag_pipeline(documents, MOCK_QUERIES, chunk_size, chunk_overlap)
            
        with st.spinner("Running Ragas Evaluation (LLM-as-a-Judge)..."):
            results_df = evaluate_rag_system(eval_records)
            
        # UI Metrics Display
        st.subheader("📈 Overall Performance Breakdown")
        col1, col2, col3 = st.columns(3)
        col1.metric("Faithfulness Score", f"{results_df['faithfulness'].mean():.2f}")
        col2.metric("Answer Relevancy", f"{results_df['response_relevancy'].mean():.2f}")
        col3.metric("Context Recall", f"{results_df['context_recall'].mean():.2f}")
        
        st.markdown("---")
        
        # Display Raw Telemetry Results
        st.subheader("📄 Granular Evaluation Records")
        st.dataframe(
            results_df[["user_input", "response", "faithfulness", "response_relevancy", "context_recall"]],
            use_container_width=True
        )
        
        st.markdown("---")
        
        # Performance Charting
        st.subheader("📊 Metric Comparison Chart")
        st.bar_chart(results_df[["faithfulness", "response_relevancy", "context_recall"]].mean())