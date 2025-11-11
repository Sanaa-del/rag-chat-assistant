"""
Configuration settings for the RAG application
"""
import os
from typing import Dict, Any

class Config:
    """Application configuration"""
    
    # App settings
    APP_NAME = "RAG Document Q&A System"
    APP_VERSION = "1.0.0"
    
    # Document processing settings
    DEFAULT_CHUNK_SIZE = 800
    DEFAULT_CHUNK_OVERLAP = 100
    SUPPORTED_FILE_TYPES = ['.pdf', '.txt', '.docx', '.html']
    MAX_FILE_SIZE_MB = 50
    
    # Vector store settings
    DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    DEFAULT_SEARCH_RESULTS = 5
    MAX_SEARCH_RESULTS = 20
    
    # AI model settings
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_MAX_TOKENS = 500
    MAX_TOKENS = 2000
    
    # Streamlit settings
    PAGE_TITLE = "RAG Document Q&A System"
    PAGE_ICON = "🤖"
    LAYOUT = "wide"
    SIDEBAR_INITIAL_STATE = "expanded"
    
    # File paths
    CACHE_DIR = "cache"
    VECTOR_STORE_DIR = "vector_store"
    LOGS_DIR = "logs"
    
    # Performance settings
    BATCH_SIZE = 32
    SHOW_PROGRESS_BAR = True
    
    @classmethod
    def get_model_config(cls, use_local: bool = True) -> Dict[str, Any]:
        """Get model configuration based on deployment type"""
        if use_local:
            return {
                "embedding_model": cls.DEFAULT_EMBEDDING_MODEL,
                "text_model": None,  # Will use local fallback
                "api_key": None
            }
        else:
            return {
                "embedding_model": cls.DEFAULT_EMBEDDING_MODEL,
                "text_model": "gemini-pro",
                "api_key": os.getenv("GEMINI_API_KEY")
            }
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        directories = [
            cls.CACHE_DIR,
            cls.VECTOR_STORE_DIR,
            cls.LOGS_DIR
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    @classmethod
    def get_file_upload_config(cls) -> Dict[str, Any]:
        """Get file upload configuration for Streamlit"""
        return {
            "type": cls.SUPPORTED_FILE_TYPES,
            "accept_multiple_files": True,
            "help": f"Upload documents (PDF, TXT, DOCX, HTML) up to {cls.MAX_FILE_SIZE_MB}MB each"
        }

# Environment variables
ENV_VARS = {
    "GEMINI_API_KEY": "Your Google Gemini API key (optional for cloud models)",
    "OPENAI_API_KEY": "OpenAI API key (alternative to Gemini)",
    "HUGGINGFACE_TOKEN": "Hugging Face token (for accessing premium models)"
}