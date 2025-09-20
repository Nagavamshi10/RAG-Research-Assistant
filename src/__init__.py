"""
RAG (Retrieval Augmented Generation) System
===========================================

A comprehensive RAG implementation using LangChain, ChromaDB, and HuggingFace embeddings.
"""

__version__ = "1.0.0"
__author__ = "RAG Development Team"

from .rag_system import RAGSystem
from .config import Config

__all__ = ["RAGSystem", "Config"]

