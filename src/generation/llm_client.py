"""LLM client for answer generation."""
from typing import List, Dict
import os
from dotenv import load_dotenv
import logging
from langchain_groq import ChatGroq

load_dotenv()
logger = logging.getLogger(__name__)

class LLMClient:
    """Client for generating answers using Groq API."""
    
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY")
        # Using Llama 3 70B for high quality, or 8B for speed. 
        # Groq has strict rate limits on free tier, 8B might be safer but 70B is better.
        # Let's use llama-3.3-70b-versatile as it is the current flagship on Groq.
        self.model_name = "llama-3.3-70b-versatile" 
        
        if not self.api_key:
            logger.warning("GROQ_API_KEY not found in environment variables.")
            self.llm = None
        else:
            try:
                self.llm = ChatGroq(
                    temperature=0.1,
                    model_name=self.model_name,
                    groq_api_key=self.api_key
                )
                logger.info(f"Using Groq Model: {self.model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize Groq Client: {e}")
                self.llm = None

    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict]
    ) -> Dict[str, any]:
        """Generate grounded answer from context.
        
        Args:
            query: User's question
            context_chunks: List of retrieved chunks with metadata
        
        Returns:
            Dict with answer, sources, and metadata
        """
        if not self.llm:
            return {
                "answer": "Groq API Key is missing. Please set GROQ_API_KEY in .env file.",
                "sources": [],
                "tokens_used": 0,
                "model": "None"
            }

        # Format context
        formatted_context = self._format_context(context_chunks)
        
        # Create prompt
        prompt = self._create_prompt(query, formatted_context)
        
        answer_text = ""
        
        try:
            response = self.llm.invoke(prompt)
            answer_text = response.content
        except Exception as e:
            logger.error(f"Error calling Groq API: {e}")
            answer_text = f"I encountered an error generating the response: {e}"
        
        # Extract sources
        sources = self._extract_sources(context_chunks)
        
        return {
            "answer": answer_text,
            "sources": sources,
            "tokens_used": 0, 
            "model": self.model_name
        }
    
    def _format_context(self, chunks: List[Dict]) -> str:
        """Format retrieved chunks into context string."""
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("source", "Unknown")
            page = chunk["metadata"].get("page", "N/A")
            text = chunk["text"]
            
            context_parts.append(
                f"[Source {i}: {source}, Page {page}]\n{text}\n"
            )
        
        return "\n".join(context_parts)
    
    def _extract_sources(self, chunks: List[Dict]) -> List[Dict]:
        """Extract source information from chunks."""
        sources = []
        for chunk in chunks:
            sources.append({
                "source": chunk["metadata"].get("source", "Unknown"),
                "page": chunk["metadata"].get("page", "N/A"),
                "score": chunk.get("score", 0.0)
            })
        return sources
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create the full prompt for the LLM."""
        return f"""You are a helpful assistant that answers questions based ONLY on the provided context.

CRITICAL RULES:
1. If the context doesn't contain the answer, say "I don't have information about that in the provided documents."
2. Always cite your sources using [Source: filename, Page X] format
3. Do not use your general knowledge. Stick strictly to the context provided.
4. Keep your answer concise and direct.

Context:
{context}

Question: {query}
Answer:"""
