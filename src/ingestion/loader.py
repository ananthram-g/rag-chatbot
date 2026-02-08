"""Document loading and parsing."""
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import UnstructuredFileLoader
from unstructured.partition.auto import partition
import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)

class DocumentLoader:
    """Load and parse documents from local directory or GitHub repository."""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.supported_formats = {'.md', '.markdown', '.txt', '.pdf'}
    
    def load_documents(self) -> List[Document]:
        """Load all documents from data directory."""
        documents = []
        
        if not self.data_dir.exists():
            logger.info(f"Data directory {self.data_dir} does not exist. Creating it.")
            self.data_dir.mkdir(parents=True, exist_ok=True)

        # Check if we need to clone the repo
        # If dir is empty, clone
        repo_url = os.getenv("GITHUB_REPO_URL")
        # Check if empty (ignoring .git if it exists but failed)
        is_empty = not any(self.data_dir.iterdir())
        
        if repo_url and is_empty:
             logger.info(f"Cloning repository from {repo_url}...")
             try:
                 subprocess.run(["git", "clone", repo_url, str(self.data_dir)], check=True)
                 logger.info("Repository cloned successfully.")
             except subprocess.CalledProcessError as e:
                 logger.error(f"Failed to clone repository: {e}")
                 return []

        # Target specific directory if it exists
        # PostHog structure: contents/handbook
        target_dir = self.data_dir / "contents" / "handbook"
        if not target_dir.exists():
            logger.warning(f"Target directory {target_dir} not found. Falling back to root {self.data_dir}")
            search_dir = self.data_dir
        else:
            logger.info(f"Loading documents from {target_dir}")
            search_dir = target_dir

        for file_path in search_dir.rglob('*'):
            if file_path.suffix.lower() in self.supported_formats:
                # Skip hidden files and git directory
                if ".git" in str(file_path):
                    continue
                
                try:
                    docs = self._load_single_file(file_path)
                    documents.extend(docs)
                    # Log every 100 files to avoid spam
                    if len(documents) % 100 == 0:
                        logger.info(f"Loaded {len(documents)} chunks so far...")
                except Exception as e:
                    logger.error(f"Failed to load {file_path.name}: {e}")
                    continue
        
        return documents
    
    def _load_single_file(self, file_path: Path) -> List[Document]:
        """Load a single document file."""
        # For markdown and text, we can just read the file directly to avoid complex parsing overhead
        if file_path.suffix.lower() in ['.md', '.markdown', '.txt']:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "doc_type": file_path.suffix.lower(),
                        "path": str(file_path)
                    }
                )
                return [doc]
            except Exception as e:
                logger.warning(f"Failed to read text file {file_path}: {e}")
                return []
        
        # Use Unstructured for other formats like PDF
        try:
             elements = partition(filename=str(file_path))
        except Exception as e:
            logger.error(f"Error partitioning file {file_path}: {e}")
            return []
        
        documents = []
        for i, element in enumerate(elements):
            metadata = {
                "source": file_path.name,
                "element_id": i,
                "doc_type": file_path.suffix.lower()
            }
            if hasattr(element.metadata, 'page_number'):
                metadata['page'] = element.metadata.page_number
            else:
                metadata['page'] = 0

            doc = Document(
                page_content=str(element),
                metadata=metadata
            )
            documents.append(doc)
        
        return documents
