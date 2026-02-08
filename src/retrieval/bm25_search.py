"""Sparse keyword search using BM25."""
from typing import List, Tuple
from rank_bm25 import BM25Okapi
import chromadb
from chromadb.config import Settings

class BM25Searcher:
    """Perform keyword-based search using BM25."""
    
    def __init__(
        self,
        collection_name: str = "knowledge_base",
        persist_directory: str = "chroma_db"
    ):
        # Load all documents from ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        try:
             self.collection = self.client.get_collection(name=collection_name)
             # Get all documents
             all_data = self.collection.get(include=["documents", "metadatas"])
             self.documents = all_data["documents"]
             self.metadatas = all_data["metadatas"]
        except Exception:
             # Collection might not exist yet
             self.documents = []
             self.metadatas = []
        
        # Tokenize and create BM25 index
        if self.documents:
            tokenized_corpus = [doc.lower().split() for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None
    
    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, dict, float]]:
        """Search for relevant documents using BM25.
        
        Returns:
            List of (document_text, metadata, bm25_score) tuples
        """
        if not self.bm25:
            return []

        # Tokenize query
        tokenized_query = query.lower().split()
        
        # Get scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        # We need to ensure top_k isn't larger than the number of docs
        actual_k = min(top_k, len(scores))
        if actual_k == 0:
            return []

        top_indices = scores.argsort()[-actual_k:][::-1]
        
        # Format results
        results = []
        for idx in top_indices:
            results.append((
                self.documents[idx],
                self.metadatas[idx],
                float(scores[idx])
            ))
        
        return results
