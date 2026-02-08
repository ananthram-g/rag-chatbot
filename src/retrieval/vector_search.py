"""Dense vector search using ChromaDB."""
from typing import List, Tuple
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()

class VectorSearcher:
    """Perform dense vector similarity search."""
    
    def __init__(
        self,
        collection_name: str = "knowledge_base",
        persist_directory: str = "chroma_db"
    ):
        self.collection_name = collection_name
        
        # Load embedding model
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.embedding_model = SentenceTransformer(model_name)
        
        # Connect to ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_collection(name=collection_name)
    
    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, dict, float]]:
        """Search for similar documents.
        
        Returns:
            List of (document_text, metadata, similarity_score) tuples
        """
        # Embed query
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        if results and results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                # Convert distance to similarity (cosine distance -> similarity)
                # Chroma uses cosine distance (1 - cosine similarity) by default for 'cosine'
                # So similarity = 1 - distance
                similarity = 1 - dist
                formatted_results.append((doc, meta, similarity))
        
        return formatted_results
