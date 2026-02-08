"""Tests for retrieval pipeline."""
import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.retrieval.hybrid_search import HybridSearcher
import os
from unittest.mock import MagicMock, patch

@pytest.fixture
def mock_searcher():
    with patch('src.retrieval.hybrid_search.VectorSearcher') as MockVector, \
         patch('src.retrieval.hybrid_search.BM25Searcher') as MockBM25, \
         patch('src.retrieval.hybrid_search.CrossEncoder') as MockCross:
        
        # Setup mocks
        vector_instance = MockVector.return_value
        vector_instance.search.return_value = [("doc1", {"chunk_id": "1"}, 0.9)]
        
        bm25_instance = MockBM25.return_value
        bm25_instance.search.return_value = [("doc1", {"chunk_id": "1"}, 0.8)]
        
        cross_instance = MockCross.return_value
        cross_instance.predict.return_value = [0.95]
        
        searcher = HybridSearcher()
        return searcher

def test_hybrid_search(mock_searcher):
    """Test hybrid search returns results."""
    results = mock_searcher.search("test query", final_top_k=5)
    
    assert isinstance(results, list)
    assert len(results) <= 5
    
    if results:
        assert "text" in results[0]
        assert "metadata" in results[0]
        assert "score" in results[0]

def test_empty_query(mock_searcher):
    """Test handling of empty query."""
    # Mocking behaviors for empty query if needed, generally searchers handle it
    results = mock_searcher.search("", final_top_k=5)
    assert isinstance(results, list)
