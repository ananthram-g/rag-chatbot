# 🏗️ Technical Architecture

This document outlines the system design of the Local RAG Chatbot.

## 🔄 System Overview

The system follows a standard **Retrieval-Augmented Generation (RAG)** architecture, enhanced with **Hybrid Search** for better retrieval accuracy.

```mermaid
graph TD
    subgraph Data Injection
        A[Raw Documents] -->|Loader| B(Document Objects)
        B -->|Chunker| C(Text Chunks)
        C -->|Embedder| D[(Vector Store - ChromaDB)]
        C -->|BM25 Retriever| E[(Keyword Index)]
    end

    subgraph Query Pipeline
        U[User Query] -->|Embedding| F(Query Vector)
        F -->|Vector Search| D
        U -->|Keyword Search| E
        
        D -->|Top K| G[Results]
        E -->|Top K| H[Results]
        
        G -->|Ensemble| I{Hybrid Rerank}
        H -->|Ensemble| I
        
        I -->|Context| J[Prompt Template]
        U --> J
        
        J -->|API Call| K[Groq LLM]
        K -->|Response| L[User Answer]
    end
```

## 🧩 Core Components

### 1. Ingestion Pipeline
Responsibility: Converting raw text into retrievable vectors.
-   **Loader (`src/ingestion/loader.py`)**: Reads Markdown files from disk or fetches from GitHub. Uses `unstructured` for parsing.
-   **Chunker (`src/ingestion/chunker.py`)**: Splits text into semantic chunks (default: 500 chars, 50 overlap) to preserve context while fitting context windows.
-   **Embedder (`src/ingestion/embedder.py`)**: Generates vector embeddings using `all-MiniLM-L6-v2`. This model runs locally on CPU/GPU.

### 2. Retrieval Layer
Responsibility: Finding the most relevant information for a query.
-   **Vector Search**: Uses **ChromaDB** to find semantically similar chunks (e.g., "deployment" matches "hosting").
-   **Keyword Search**: Uses **BM25** to find exact keyword matches (e.g., specific error codes or variable names).
-   **Hybrid Search (`src/retrieval/hybrid_search.py`)**: Combines results from both streams using Reciprocal Rank Fusion (RRF) or weighted scoring (EnsembleRetriever) to give the best of both worlds.

### 3. Generation Layer
Responsibility: Synthesizing the answer.
-   **LLM Client (`src/generation/llm_client.py`)**: Interface for the Groq API.
-   **Model**: defaults to `llama-3.3-70b-versatile` for a balance of speed and high reasoning capability.
-   **Prompt Engineering**: A strict system prompt enforces "grounding" (answering only from context) and citation.

### 4. User Interface
Responsibility: Interaction.
-   **Streamlit (`src/ui/app.py`)**: A persistent web app that manages chat session state.

## 💾 Data Storage
-   **ChromaDB**: Persists vector data in `./chroma_db/`. This folder should be ignored in git but backed up if data is critical.
-   **BM25**: Replaces index in memory on startup (fast for small-medium datasets).
