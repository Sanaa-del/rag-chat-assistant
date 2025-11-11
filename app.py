import streamlit as st
import os
import tempfile
from pathlib import Path
import traceback
from typing import List, Dict, Any
import time
import json

# Import our custom modules
from document_processor import DocumentProcessor
from rag_pipeline import RAGPipeline
from vector_store import VectorStore

# Configure page
st.set_page_config(
    page_title="RAG Document Q&A System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
        background-color: #f8f9fa;
    }
    .user-message {
        border-left-color: #28a745;
        background-color: #d4edda;
    }
    .assistant-message {
        border-left-color: #007bff;
        background-color: #e2e3ff;
    }
    .source-citation {
        font-size: 0.8rem;
        color: #6c757d;
        font-style: italic;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "document_processor" not in st.session_state:
        st.session_state.document_processor = None

def setup_rag_system(api_key: str = None, use_local: bool = True):
    """Setup the RAG system components"""
    try:
        # Initialize components
        vector_store = VectorStore()
        document_processor = DocumentProcessor()
        
        # Initialize RAG pipeline
        rag_pipeline = RAGPipeline(
            vector_store=vector_store,
            document_processor=document_processor,
            api_key=api_key,
            use_local=use_local
        )
        
        return rag_pipeline, vector_store, document_processor
    except Exception as e:
        st.error(f"Error setting up RAG system: {str(e)}")
        return None, None, None

def display_chat_history():
    """Display the chat history"""
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="chat-message user-message">
                <strong>You:</strong> {message["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            # Add source citations if available
            sources_html = ""
            if "sources" in message:
                sources_html = '<div class="source-citation">Sources: '
                for i, source in enumerate(message["sources"], 1):
                    sources_html += f"Document {i} (chunk {source['chunk_id']})"
                    if i < len(message["sources"]):
                        sources_html += ", "
                sources_html += '</div>'
            
            st.markdown(f"""
            <div class="chat-message assistant-message">
                <strong>Assistant:</strong> {message["content"]}
                {sources_html}
            </div>
            """, unsafe_allow_html=True)

def main():
    """Main application function"""
    # Initialize session state
    initialize_session_state()
    
    # Display header
    st.markdown('<h1 class="main-header">🤖 RAG Document Q&A System</h1>', unsafe_allow_html=True)
    st.markdown("Upload documents and ask questions about their content using AI-powered retrieval and generation.")
    
    # Sidebar for configuration and file upload
    with st.sidebar:
        st.markdown('<h2 class="sidebar-header">⚙️ Configuration</h2>', unsafe_allow_html=True)
        
        # API Configuration
        use_local = st.checkbox("Use Local Models (Free)", value=True, 
                               help="Use local models instead of API calls to avoid costs")
        
        api_key = None
        if not use_local:
            api_key = st.text_input("Google Gemini API Key", type="password", 
                                   help="Enter your Gemini API key for cloud-based models")
        
        # Model Settings
        with st.expander("🔧 Model Settings"):
            chunk_size = st.slider("Chunk Size", 200, 2000, 800, 100, 
                                  help="Size of text chunks for better retrieval")
            max_tokens = st.slider("Max Response Tokens", 100, 2000, 500, 100)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
        
        # File Upload
        st.markdown("### 📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX files",
            type=['pdf', 'txt', 'docx'],
            accept_multiple_files=True,
            help="Upload documents you want to ask questions about"
        )
        
        # Process uploaded files
        if uploaded_files and uploaded_files != st.session_state.uploaded_files:
            st.session_state.uploaded_files = uploaded_files
            with st.spinner("Setting up RAG system..."):
                rag_pipeline, vector_store, document_processor = setup_rag_system(api_key, use_local)
                
                if rag_pipeline:
                    st.session_state.rag_pipeline = rag_pipeline
                    st.session_state.vector_store = vector_store
                    st.session_state.document_processor = document_processor
                    
                    # Process and index documents
                    try:
                        with st.spinner("Processing and indexing documents..."):
                            for uploaded_file in uploaded_files:
                                # Save to temporary file
                                with tempfile.NamedTemporaryFile(delete=False, 
                                                               suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                                    tmp_file.write(uploaded_file.getvalue())
                                    tmp_file_path = tmp_file.name
                                
                                # Process document
                                st.session_state.rag_pipeline.add_document(tmp_file_path, uploaded_file.name)
                                
                                # Clean up temporary file
                                os.unlink(tmp_file_path)
                            
                            # Build index
                            st.session_state.rag_pipeline.build_index()
                            st.success(f"Successfully processed {len(uploaded_files)} documents!")
                            
                    except Exception as e:
                        st.error(f"Error processing documents: {str(e)}")
                        st.error(traceback.format_exc())
        
        # Display uploaded files
        if st.session_state.uploaded_files:
            st.markdown("### 📋 Uploaded Documents")
            for i, file in enumerate(st.session_state.uploaded_files, 1):
                st.text(f"{i}. {file.name}")
        
        # Clear session
        if st.button("🗑️ Clear Session", help="Clear all uploaded documents and chat history"):
            st.session_state.chat_history = []
            st.session_state.uploaded_files = []
            st.session_state.rag_pipeline = None
            st.session_state.vector_store = None
            st.session_state.document_processor = None
            st.rerun()
    
    # Main chat interface
    st.markdown("## 💬 Chat Interface")
    
    # Check if RAG system is ready
    if not st.session_state.rag_pipeline:
        st.info("👆 Please upload documents in the sidebar to get started!")
        st.markdown("""
        ### How to use:
        1. **Upload Documents**: Use the sidebar to upload PDF, TXT, or DOCX files
        2. **Ask Questions**: Type your questions about the document content
        3. **Get Answers**: The AI will answer based on the uploaded documents with source citations
        
        ### Features:
        - 📚 Multiple document support
        - 🔍 Semantic search with FAISS
        - 💭 Chat history within session
        - 📖 Source citations for answers
        - 🆓 Free with local models or Gemini API
        """)
        return
    
    # Display chat history
    display_chat_history()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # Display user message immediately
        st.markdown(f"""
        <div class="chat-message user-message">
            <strong>You:</strong> {prompt}
        </div>
        """, unsafe_allow_html=True)
        
        # Generate response
        with st.spinner("🤔 Thinking..."):
            try:
                response = st.session_state.rag_pipeline.query(
                    prompt, 
                    chunk_size=chunk_size,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                # Add assistant response to history
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": response["answer"],
                    "sources": response["sources"]
                })
                
                # Display assistant response
                sources_html = ""
                if response["sources"]:
                    sources_html = '<div class="source-citation">Sources: '
                    for i, source in enumerate(response["sources"], 1):
                        sources_html += f"Document {i} (chunk {source['chunk_id']})"
                        if i < len(response["sources"]):
                            sources_html += ", "
                    sources_html += '</div>'
                
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>Assistant:</strong> {response["answer"]}
                    {sources_html}
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")
                st.error(traceback.format_exc())

if __name__ == "__main__":
    main()