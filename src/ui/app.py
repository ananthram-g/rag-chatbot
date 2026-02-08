"""Streamlit UI for RAG chatbot."""
import streamlit as st
import sys
import os
from pathlib import Path

# Add parent directory to path
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
sys.path.append(str(project_root))

from src.retrieval.hybrid_search import HybridSearcher
from src.generation.llm_client import LLMClient
from src.generation.validator import AnswerValidator
import time
from dotenv import load_dotenv

load_dotenv()

# Page config
st.set_page_config(
    page_title="PostHog Handbook RAG",
    page_icon="🦔",
    layout="wide"
)

# Initialize components
@st.cache_resource
def init_components():
    """Initialize search and generation components."""
    # Ensure directories exist to avoid errors if run before ingestion
    os.makedirs(os.path.join(project_root, "chroma_db"), exist_ok=True)
    
    return {
        "searcher": HybridSearcher(),
        "llm": LLMClient(),
        "validator": AnswerValidator()
    }

def main():
    st.title("🦔 PostHog Handbook Chatbot")
    st.markdown("Ask questions about PostHog using the official Handbook data.")
    
    # Initialize components
    try:
        components = init_components()
        searcher = components["searcher"]
        llm = components["llm"]
        validator = components["validator"]
    except Exception as e:
        st.error(f"Failed to initialize components. Ensure GROQ_API_KEY is set. Error: {e}")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        st.info("Using **Llama-3.3-70B** (Groq Free Tier)")
        
        top_k = st.slider("Number of sources", 1, 10, 5)
        show_sources = st.checkbox("Show source chunks", value=True)
        
        st.divider()
        
        st.header("📊 Metrics")
        if "metrics" in st.session_state:
            m = st.session_state.metrics
            st.metric("Total Queries", m.get("total_queries", 0))
            if m.get("total_queries", 0) > 0:
                st.metric("Avg Latency", f"{m.get('avg_latency', 0):.2f}s")
                st.metric("Avg Confidence", f"{m.get('avg_confidence', 0):.2%}")
        
        st.divider()
        if st.button("Clear Chat History"):
             st.session_state.messages = []
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "metrics" not in st.session_state:
        st.session_state.metrics = {
            "total_queries": 0,
            "total_latency": 0,
            "total_confidence": 0,
            "avg_latency": 0,
            "avg_confidence": 0
        }
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if available
            if "sources" in message and show_sources and message["sources"]:
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**{i}. {source['source']}** (Page {source['page']}) - Score: {source['score']:.3f}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about PostHog..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                start_time = time.time()
                
                # Retrieve context
                try:
                    context_chunks = searcher.search(prompt, final_top_k=top_k)
                except Exception as e:
                    st.error(f"Error during retrieval: {e}")
                    context_chunks = []
                
                if not context_chunks:
                    response = "I couldn't find any relevant information in the Handbook to answer your question."
                    sources = []
                    validation = {"confidence": 0.0, "validation_passed": False}
                else:
                    # Generate answer
                    result = llm.generate_answer(prompt, context_chunks)
                    answer = result["answer"]
                    sources = result["sources"]
                    
                    # Validate
                    validation = validator.validate_answer(answer, context_chunks)
                    
                    if not validation["validation_passed"]:
                        response = f"{answer}\n\n> **Note:** I'm not confident in my answer. The information might not be fully supported by the documents."
                    else:
                        response = answer
                
                # Calculate latency
                latency = time.time() - start_time
                
                # Display response
                st.markdown(response)
                
                # Show sources
                if sources and show_sources:
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(sources, 1):
                            st.markdown(f"**{i}. {source['source']}** (Page {source['page']}) - Score: {source['score']:.3f}")
                
                # Update metrics
                m = st.session_state.metrics
                m["total_queries"] += 1
                m["total_latency"] += latency
                m["total_confidence"] += validation.get("confidence", 0)
                m["avg_latency"] = m["total_latency"] / m["total_queries"]
                m["avg_confidence"] = m["total_confidence"] / m["total_queries"]
        
        # Save assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "sources": sources
        })

if __name__ == "__main__":
    main()
