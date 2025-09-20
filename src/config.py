"""
Configuration module for RAG system
"""

import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

class Config:
    """Configuration class for RAG system settings"""
    
    # Database settings
    CHROMADB_PATH: str = os.getenv("CHROMADB_PATH", "./research_db")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "ml_publications")
    
    # Embedding model settings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
    EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "auto")  # auto, cuda, mps, cpu
    EMBEDDING_DIMENSIONS: int = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
    
    # Text chunking settings
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Retrieval settings
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))
    
    # LLM settings
    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")  # groq or gemini
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-1.5-flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    
    # Data paths
    DOCUMENTS_PATH: str = os.getenv("DOCUMENTS_PATH", "./data/publications")
    JSON_DOCUMENTS_PATH: str = os.getenv("JSON_DOCUMENTS_PATH", "./data")
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    @classmethod
    def validate(cls) -> None:
        """Validate configuration settings"""
        if cls.LLM_PROVIDER == "groq" and not cls.GROQ_API_KEY:
            print("⚠️  Warning: GROQ_API_KEY not found. Please set it in .env file or environment variables.")
        elif cls.LLM_PROVIDER == "gemini" and not cls.GEMINI_API_KEY:
            print("⚠️  Warning: GEMINI_API_KEY not found. Please set it in .env file or environment variables.")
        
        if not os.path.exists(cls.DOCUMENTS_PATH):
            print(f"📁 Creating TXT documents directory: {cls.DOCUMENTS_PATH}")
            os.makedirs(cls.DOCUMENTS_PATH, exist_ok=True)
            
        if not os.path.exists(cls.JSON_DOCUMENTS_PATH):
            print(f"📁 Creating JSON documents directory: {cls.JSON_DOCUMENTS_PATH}")
            os.makedirs(cls.JSON_DOCUMENTS_PATH, exist_ok=True)
    
    @classmethod
    def get_device(cls) -> str:
        """Get the best available device for embeddings"""
        if cls.EMBEDDING_DEVICE != "auto":
            return cls.EMBEDDING_DEVICE
            
        import torch
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
