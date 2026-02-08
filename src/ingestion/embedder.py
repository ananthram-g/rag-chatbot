"""Embedding generation and vector storage."""
from typing import List
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
import logging

load_dotenv()
logger = logging.getLogger(__name__)

class VectorStoreManager:
    """Manage embeddings and vector storage with ChromaDB."""
    
    def __init__(
        self,
        collection_name: str = "knowledge_base",
        persist_directory: str = "chroma_db"
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Initialize embedding model
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        logger.info(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to vector store."""
        if not documents:
            logger.warning("No documents to add")
            return
        
        # Extract texts and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        ids = [doc.metadata["chunk_id"] for doc in documents]
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} documents...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        ).tolist()
        
        # Add to ChromaDB
        logger.info("Adding to vector store...")
        # Add in batches to avoid hitting limits if any
        batch_size = 500
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]
            
            self.collection.add(
                embeddings=batch_embeddings,
                documents=batch_texts,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
        
        logger.info(f"Successfully added {len(documents)} documents to vector store")
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the collection."""
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata
        }

# Usage example
if __name__ == "__main__":
    from .loader import DocumentLoader
    from .chunker import TextChunker
    
    # Load and chunk documents
    loader = DocumentLoader()
    docs = loader.load_documents()
    
    chunker = TextChunker()
    chunked_docs = chunker.chunk_documents(docs)
    
    # Embed and store
    store = VectorStoreManager()
    store.add_documents(chunked_docs)
    
    print(store.get_collection_stats())
