"""Integration tests for retrieval pipeline using real data."""
import pytest
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.retrieval.hybrid_search import HybridSearcher

def test_real_retrieval():
    """Test hybrid search returns results from real ChromaDB."""
    if not os.path.exists("chroma_db"):
        pytest.skip("ChromaDB not found. Skipping integration test.")
    
    searcher = HybridSearcher()
    query = "How do I create a new feature flag?"
    results = searcher.search(query, final_top_k=3)
    
    print(f"\nQuery: {query}")
    for i, res in enumerate(results):
        print(f"Result {i+1}: {res['text'][:100]}... (Score: {res['score']:.4f})")
        assert "text" in res
        assert "metadata" in res
        assert res['score'] > 0
    
    assert len(results) > 0

if __name__ == "__main__":
    test_real_retrieval()
