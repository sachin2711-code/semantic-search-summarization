# Semantic Search & Abstractive Summarization Pipeline 🧠🔍

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Native-ee4c2c?logo=pytorch)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-ffcc00?logo=huggingface)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-lightgrey)

An end-to-end Machine Learning pipeline that processes unstructured text datasets, performs mathematical semantic retrieval using dense vector embeddings, and generates abstractive summaries of the retrieved context using a native PyTorch sequence-to-sequence transformer.

## 🏗️ Architecture Overview

This project implements an advanced Information Retrieval (IR) and Generative pipeline consisting of four core phases:

1. **Text Engineering & Ingestion:** Raw, unstructured datasets (e.g., AG News) are ingested, cleaned, and processed using dynamic sliding-window chunking. A calculated token overlap is applied to prevent the loss of semantic meaning at chunk boundaries.
2. **Dense Vectorization:** Text chunks are passed through a lightweight Sentence Transformer (`all-MiniLM-L6-v2`) to map human language into a 384-dimensional dense vector space.
3. **Mathematical Retrieval:** Embeddings are mathematically normalized (L2) and indexed using Facebook AI Similarity Search (FAISS). User queries are vectorized and matched against the index using **Cosine Similarity** (Inner Product) to retrieve highly contextual documents.
4. **Abstractive Summarization:** Instead of relying on high-level wrapper APIs, the pipeline directly interfaces with a native PyTorch `BART-Large` model. Retrieved contexts are tokenized into tensors, passed through the deep learning model, and decoded into entirely new, grammatically correct summary sequences.

## 🛠️ Tech Stack & Dependencies

* **Core Languages & Libraries:** Python, NumPy, Pandas
* **Deep Learning Framework:** PyTorch (`torch`)
* **NLP & Models:** Hugging Face `transformers`, `sentence-transformers`
* **Vector Indexing:** `faiss-cpu`

## 🚀 Getting Started

### Option 1: Google Colab (Zero-Setup)
The easiest way to explore the pipeline is to run the provided Jupyter Notebook directly in Google Colab.
1. Open `semantic_search_summarization.ipynb`.
2. Click **Open in Colab**.
3. Run the cells sequentially to observe the chunking, indexing, and generation processes.

### Option 2: Local Installation
To run this pipeline on your local machine:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/sachin2711-code/semantic-search-summarization.git](https://github.com/sachin2711-code/semantic-search-summarization.git)
   cd semantic-search-summarization
