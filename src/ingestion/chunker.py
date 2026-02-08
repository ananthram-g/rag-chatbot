"""Text chunking with semantic boundaries."""
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

class TextChunker:
    """Chunk documents into smaller pieces with overlap."""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        self.chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", 500))
        self.chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", 50))
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        chunked_docs = []
        
        for doc in documents:
            chunks = self.splitter.split_documents([doc])
            
            # Add chunk metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = f"{doc.metadata['source']}_{i}"
                chunk.metadata["chunk_index"] = i
                # Ensure we propagate page numbers if they exist
                if 'page' not in chunk.metadata and 'page' in doc.metadata:
                    chunk.metadata['page'] = doc.metadata['page']
                
                chunked_docs.append(chunk)
        
        return chunked_docs

# Usage example
if __name__ == "__main__":
    from .loader import DocumentLoader
    
    loader = DocumentLoader()
    docs = loader.load_documents()
    
    chunker = TextChunker()
    chunked = chunker.chunk_documents(docs)
    
    if chunked:
        print(f"Original: {len(docs)} chunks")
        print(f"After chunking: {len(chunked)} chunks")
        print(f"Sample chunk: {chunked[0].page_content[:200]}...")
