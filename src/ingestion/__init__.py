"""Main ingestion pipeline orchestrator."""
from .loader import DocumentLoader
from .chunker import TextChunker
from .embedder import VectorStoreManager
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_ingestion_pipeline(data_dir: str = "data/raw") -> None:
    """Run the complete ingestion pipeline."""
    logger.info("Starting ingestion pipeline...")
    
    # Step 1: Load documents
    logger.info("Step 1: Loading documents...")
    loader = DocumentLoader(data_dir=data_dir)
    documents = loader.load_documents()
    logger.info(f"Loaded {len(documents)} document elements")
    
    if not documents:
        logger.warning("No documents found. Cleaning up.")
        return

    # Step 2: Chunk documents
    logger.info("Step 2: Chunking documents...")
    chunker = TextChunker()
    chunked_docs = chunker.chunk_documents(documents)
    logger.info(f"Created {len(chunked_docs)} chunks")
    
    # Step 3: Embed and store
    logger.info("Step 3: Embedding and storing...")
    store = VectorStoreManager()
    store.add_documents(chunked_docs)
    
    # Stats
    stats = store.get_collection_stats()
    logger.info(f"Pipeline complete! Collection stats: {stats}")

if __name__ == "__main__":
    run_ingestion_pipeline()
