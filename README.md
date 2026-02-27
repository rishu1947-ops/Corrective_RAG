# Corrective_RAG

# 🧠 CRAG Assistant: Corrective Retrieval-Augmented Generation

A sophisticated RAG implementation built with **LangGraph**, **Ollama**, and **Streamlit**. Unlike standard RAG, this assistant evaluates the relevance of retrieved documents and "corrects" its knowledge gap by performing web searches if the local context is insufficient.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![LangGraph](https://img.shields.io/badge/Framework-LangGraph-orange.svg)
![Ollama](https://img.shields.io/badge/LLM-Llama%203.2-white.svg)

## 🚀 Overview

Standard RAG systems often fail when retrieved documents are irrelevant or outdated. This project implements **Corrective RAG (CRAG)** logic:
1. **Hybrid Retrieval**: Combines Semantic Search (Vector) and Keyword Search (BM25).
2. **Relevance Grading**: A dedicated LLM "grader" checks every retrieved document.
3. **Query Transformation**: If documents are irrelevant, the system rewrites the user's question for better web searching.
4. **Web Search Integration**: Automatically falls back to DuckDuckGo to fill knowledge gaps.
5. **Self-Correction**: Ensures the final generation is based only on validated context.

---

## 🏗️ Architecture

The system is orchestrated using a state machine (LangGraph):

```mermaid
graph TD
    START --> Retrieve[Hybrid Retrieve]
    Retrieve --> Grade[Grade Documents]
    Grade --> Decision{Relevant?}
    Decision -- Yes --> Generate[Generate Answer]
    Decision -- No --> Transform[Transform Query]
    Transform --> WebSearch[Web Search]
    WebSearch --> Generate
    Generate --> END
```

---

## 🛠️ Tech Stack

- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph)
- **LLM:** [Ollama](https://ollama.com/) (Llama 3.2)
- **Embeddings:** [Nomic Embed Text](https://ollama.com/library/nomic-embed-text)
- **Vector Store:** [ChromaDB](https://www.trychroma.com/)
- **Search:** [DuckDuckGo Search](https://pypi.org/project/duckduckgo-search/)
- **UI:** [Streamlit](https://streamlit.io/)

---

## 📋 Prerequisites

1.  **Install Ollama:** Download from [ollama.com](https://ollama.com/).
2.  **Pull Required Models:**
    ```bash
    ollama pull llama3.2
    ollama pull nomic-embed-text
    ```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rishu1947-ops/Corrective_RAG
   cd crag-assistant
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirement.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

---

## 📂 File Structure

- `app.py`: The Streamlit frontend and UI logic.
- `graph.py`: The core LangGraph definition, state management, and node logic.
- `retriever.py`: Hybrid search implementation (Chroma + BM25) and document processing.
- `grader.py`: Logic for the "Relevance Grader" using structured LLM outputs.
- `requirement.txt`: List of Python dependencies.

---

## 🔍 How It Works

1. **Retrieval**: The system scrapes a blog post (e.g., Lilian Weng's Agent post) and stores it in a hybrid retriever.
2. **The "Check"**: When you ask a question, the `retrieval_grader` reviews the snippets.
3. **The "Correction"**:
    - If the local context is **Relevant**, it generates an answer immediately.
    - If the local context is **Irrelevant**, it triggers `transform_query` to optimize your question for the internet and then fetches results from `web_search_node`.
4. **Final Answer**: The LLM synthesizes all gathered information into a final response.

---

## 🧪 Example Queries

- **Internal Knowledge**: "What is Task Decomposition?" (Matches the local blog post).
- **External Knowledge**: "Who won the Super Bowl in 2024?" (Triggers web search fallback).

---
