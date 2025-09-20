"""
Embedding functionality using HuggingFace models
"""

import torch
from typing import List, Union
from langchain_huggingface import HuggingFaceEmbeddings
from .config import Config

class EmbeddingManager:
    """Manages document and query embeddings using HuggingFace models"""
    
    def __init__(self, model_name: str = None, device: str = None):
        """
        Initialize embedding model
        
        Args:
            model_name: HuggingFace model name
            device: Device to run model on (cuda, mps, cpu)
        """
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self.device = device or Config.get_device()
        
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs={
                "normalize_embeddings": True  # Normalize for cosine similarity
            }
        )
        
        test_embedding = self.embeddings.embed_query("test")
        self.embedding_dim = len(test_embedding)
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Embed a list of documents
        
        Args:
            documents: List of document texts
            
        Returns:
            List of embedding vectors
        """
        if not documents:
            return []
        
        print(f"🔄 Embedding {len(documents)} documents...")
        embeddings = self.embeddings.embed_documents(documents)
        print(f"✅ Documents embedded successfully")
        
        return embeddings
    
    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        return self.embeddings.embed_query(query)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Embed texts in batches for better memory management
        
        Args:
            texts: List of texts to embed
            batch_size: Size of each batch
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embed_documents(batch)
            all_embeddings.extend(batch_embeddings)
            
        
        return all_embeddings
    
    def get_model_info(self) -> dict:
        """Get information about the embedding model"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "embedding_dim": self.embedding_dim,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available()
        }

