# 📚 API Reference

## Project Structure

```
rag-chatbot/
├── data/               # Raw and processed data
├── docs/               # Documentation
├── src/
│   ├── ingestion/      # Data processing
│   ├── retrieval/      # Search algorithms
│   ├── generation/     # LLM integration
│   └── ui/             # Streamlit app
└── tests/              # Integration tests
```

## Key Modules

### `src.ingestion`

#### `loader.load_docs()`
Loads documentation from the configured source (GitHub repo or local folder).
- **Returns**: List of LangChain `Document` objects.

#### `chunker.chunk_documents(documents)`
Splits documents into smaller overlapping chunks.
- **Args**: `documents` (List[Document])
- **Returns**: List[Document] (chunked)

---

### `src.retrieval`

#### `hybrid_search.HybridRetriever`
Main retrieval class implementing Ensemble (Vector + BM25).

**Methods**:
- `__init__(vector_store, documents)`: Initializes sub-retrievers.
- `search(query, k=5)`: Returns top-k relevant documents.

---

### `src.generation`

#### `llm_client.LLMClient`
Wrapper for the Groq API.

**Methods**:
- `generate_answer(query, context)`: Sends prompt to LLM and returns answer with metadata.
