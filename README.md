# 📊 Enterprise RAG Evaluation & Parameter Optimization Dashboard

An end-to-end telemetry and benchmarking platform for Retrieval-Augmented Generation (RAG) pipelines. This project addresses the **"Black Box" RAG problem** by providing an automated, local **LLM-as-a-Judge** framework to quantify answer quality, measure hallucinations, and optimize retrieval parameters in real-time.

---

## 📌 Problem Statement

Over 95% of teams building RAG systems struggle to evaluate output accuracy in production. Without quantitative metrics:
* **Hallucinations Go Unchecked:** Models fabricate claims unsupported by context.
* **Blind Parameter Tuning:** Adjusting chunk sizes or overlaps is done without measuring actual retrieval gains.
* **Silent Regressions:** Updating prompts or ingesting new documents can degrade output quality unnoticed.

---

## 💡 Solution & Features

This project provides real-time telemetry to benchmark and optimize RAG performance:

* 🎯 **Faithfulness (Grounding):** Measures hallucination rates by checking if generated answers are 100% supported by retrieved contexts.
* 📌 **Answer Relevancy:** Evaluates how directly the LLM's response addresses the original user prompt.
* 🔍 **Context Recall:** Quantifies whether vector retrieval successfully fetched all required ground-truth facts.
* ⚙️ **Dynamic Parameter Tuning:** Live interactive control over **Chunk Size** and **Chunk Overlap** to visualize retrieval trade-offs.
* 📄 **Granular Telemetry Table & Performance Charts:** Complete visibility into individual query evaluation records and comparative metric plots.

---

## 🛠️ Tech Stack

* **LLM & Embeddings:** Local execution via [Ollama](https://ollama.com/) (`llama3.2:1b`) & [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`all-MiniLM-L6-v2`)
* **Vector Store & Orchestration:** [LangChain](https://www.langchain.com/) & [FAISS](https://github.com/facebookresearch/faiss)
* **Evaluation Framework:** [Ragas](https://docs.ragas.io/)
* **Dashboard & Telemetry UI:** [Streamlit](https://streamlit.io/) & [Pandas](https://pandas.pydata.org/)

---

## 🚀 Quickstart Guide

### 1. Prerequisites
Ensure you have Python 3.10+, Git, and Ollama installed locally.

```bash
# Pull the evaluation model via Ollama
ollama pull llama3.2:1b
