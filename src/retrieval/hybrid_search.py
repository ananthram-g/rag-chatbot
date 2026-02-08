"""Hybrid search combining vector and BM25 with reranking."""
from typing import List, Tuple, Dict
from .vector_search import VectorSearcher
from .bm25_search import BM25Searcher
from sentence_transformers import CrossEncoder
import os

class HybridSearcher:
    """Combine vector and BM25 search with cross-encoder reranking."""
    
    def __init__(self):
        self.vector_searcher = VectorSearcher()
        self.bm25_searcher = BM25Searcher()
        
        # Load reranker model
        # Using a smaller cross-encoder for speed, or the one from the plan
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')
        
        self.top_k = int(os.getenv("TOP_K", 5))
    
    def search(
        self,
        query: str,
        vector_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_k: int = 30,
        final_top_k: int = None
    ) -> List[Dict]:
        """Perform hybrid search with reranking.
        
        Args:
            query: User query string
            vector_top_k: Number of results from vector search
            bm25_top_k: Number of results from BM25 search
            rerank_top_k: Number of results to rerank
            final_top_k: Final number of results to return
        
        Returns:
            List of result dictionaries with text, metadata, and score
        """
        final_top_k = final_top_k or self.top_k
        
        # Get results from both search methods
        vector_results = self.vector_searcher.search(query, vector_top_k)
        bm25_results = self.bm25_searcher.search(query, bm25_top_k)
        
        # Reciprocal Rank Fusion
        fused_results = self._reciprocal_rank_fusion(
            vector_results,
            bm25_results
        )
        
        # Take top candidates for reranking
        candidates = fused_results[:rerank_top_k]
        
        # Rerank with cross-encoder
        reranked_results = self._rerank(query, candidates)
        
        # Return top-k
        return reranked_results[:final_top_k]
    
    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Tuple],
        bm25_results: List[Tuple],
        k: int = 60
    ) -> List[Tuple]:
        """Merge results using Reciprocal Rank Fusion."""
        # Create score dictionary
        scores = {}
        
        # Add vector search scores
        for rank, (doc, meta, _) in enumerate(vector_results):
            doc_id = meta.get("chunk_id", doc[:100])
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
            if doc_id not in scores: # Should not happen with logic above but for safety of object storage
                 pass
            
            # Store doc and meta if first time seeing this ID
            if not isinstance(scores[doc_id], dict): # Wait, logic above adds float. 
                 # Let's fix this logic. We need to store the score AND the object.
                 pass

        # Let's rewrite this part to be cleaner
        from collections import defaultdict
        
        rrf_score = defaultdict(float)
        doc_store = {}

        for rank, (doc, meta, _) in enumerate(vector_results):
            doc_id = meta.get("chunk_id", doc[:100])
            rrf_score[doc_id] += 1 / (k + rank + 1)
            doc_store[doc_id] = (doc, meta)
            
        for rank, (doc, meta, _) in enumerate(bm25_results):
            doc_id = meta.get("chunk_id", doc[:100])
            rrf_score[doc_id] += 1 / (k + rank + 1)
            doc_store[doc_id] = (doc, meta)
        
        # Sort by fused score
        sorted_ids = sorted(rrf_score.keys(), key=lambda x: rrf_score[x], reverse=True)
        
        # Return as list of tuples
        fused = []
        for doc_id in sorted_ids:
            if doc_id in doc_store:
                doc, meta = doc_store[doc_id]
                fused.append((doc, meta, rrf_score[doc_id]))
        
        return fused
    
    def _rerank(
        self,
        query: str,
        candidates: List[Tuple]
    ) -> List[Dict]:
        """Rerank candidates using cross-encoder."""
        if not candidates:
            return []
        
        # Prepare pairs for cross-encoder
        pairs = [[query, doc] for doc, _, _ in candidates]
        
        # Get reranking scores
        scores = self.reranker.predict(pairs)
        
        # Combine with metadata
        reranked = []
        for (doc, meta, _), score in zip(candidates, scores):
            reranked.append({
                "text": doc,
                "metadata": meta,
                "score": float(score)
            })
        
        # Sort by reranker score
        reranked.sort(key=lambda x: x["score"], reverse=True)
        
        return reranked
