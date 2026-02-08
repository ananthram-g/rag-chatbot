"""Validate generated answers for grounding and quality."""
from typing import List, Dict
from difflib import SequenceMatcher

class AnswerValidator:
    """Validate that answers are grounded in source context."""
    
    def __init__(self, similarity_threshold: float = 0.6):
        self.similarity_threshold = similarity_threshold
    
    def validate_answer(
        self,
        answer: str,
        context_chunks: List[Dict]
    ) -> Dict[str, any]:
        """Validate answer against context.
        
        Returns:
            Dict with validation results and confidence score
        """
        # Extract context texts
        context_texts = [chunk["text"] for chunk in context_chunks]
        
        # Check if answer is grounded
        is_grounded, confidence = self._check_grounding(answer, context_texts)
        
        # Check for "I don't know" responses
        is_refusal = self._is_refusal(answer)
        
        # Check for citation presence
        has_citations = self._has_citations(answer)
        
        return {
            "is_valid": is_grounded or is_refusal,
            "is_grounded": is_grounded,
            "is_refusal": is_refusal,
            "has_citations": has_citations,
            "confidence": confidence,
            "validation_passed": (is_grounded and has_citations) or is_refusal
        }
    
    def _check_grounding(
        self,
        answer: str,
        context_texts: List[str]
    ) -> tuple[bool, float]:
        """Check if answer claims are supported by context."""
        # Split answer into sentences
        sentences = [s.strip() for s in answer.split('.') if len(s.strip()) > 10]
        
        if not sentences:
            return True, 1.0  # Empty answer is technically grounded
        
        grounded_count = 0
        total_sentences = len(sentences)
        
        for sentence in sentences:
            # Skip citation-only sentences
            if sentence.startswith('[Source'):
                total_sentences -= 1
                continue
            
            # Check if sentence is similar to any context
            max_similarity = 0
            for context in context_texts:
                similarity = self._calculate_similarity(sentence, context)
                max_similarity = max(max_similarity, similarity)
            
            if max_similarity >= self.similarity_threshold:
                grounded_count += 1
        
        if total_sentences == 0:
            return True, 1.0
        
        confidence = grounded_count / total_sentences
        is_grounded = confidence >= 0.7  # At least 70% of sentences grounded
        
        return is_grounded, confidence
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts."""
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
    
    def _is_refusal(self, answer: str) -> bool:
        """Check if answer is a refusal/uncertainty statement."""
        refusal_phrases = [
            "i don't have information",
            "i don't know",
            "i cannot find",
            "not mentioned in",
            "not available in",
            "insufficient information"
        ]
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in refusal_phrases)
    
    def _has_citations(self, answer: str) -> bool:
        """Check if answer contains source citations."""
        return "[source" in answer.lower() or "[page" in answer.lower()
