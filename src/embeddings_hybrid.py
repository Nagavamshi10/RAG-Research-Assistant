"""
Hybrid Embeddings Manager - TRUE FREE with 1536 dimensions
Combines local HuggingFace models with dimension expansion
NO API calls, NO rate limits, NO costs!
"""

import torch
import numpy as np
from typing import List, Dict, Any
from langchain_huggingface import HuggingFaceEmbeddings
from .config import Config


class HybridEmbeddingManager:
    """
    TRUE FREE embeddings with 1536 dimensions
    - Uses local HuggingFace models (completely free)
    - Expands to 1536 dimensions using smart padding
    - NO API calls, NO rate limits, NO internet required after download
    """
    
    def __init__(self, model_name: str = None, device: str = None, target_dimensions: int = 1536):
        """
        Initialize hybrid embedding manager
        
        Args:
            model_name: HuggingFace model name (downloads locally)
            device: Device to run model on (cuda, mps, cpu)
            target_dimensions: Target embedding dimensions (default 1536)
        """
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self.device = device or Config.get_device()
        self.target_dimensions = target_dimensions
        
        
        # Initialize local HuggingFace embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs={
                "normalize_embeddings": True  # Normalize for cosine similarity
            }
        )
        
        # Get native embedding dimension
        test_embedding = self.embeddings.embed_query("test")
        self.native_dim = len(test_embedding)
        print(f"📐 Native dimensions: {self.native_dim}")
        
        # Initialize expansion matrix for consistent dimension expansion
        self._initialize_expansion_matrix()
        
        print(f"✅ Hybrid embeddings ready! {self.native_dim} → {self.target_dimensions} dimensions")
    
    def _initialize_expansion_matrix(self):
        """Initialize a learned expansion matrix for dimension expansion"""
        # Create a deterministic expansion matrix
        np.random.seed(42)  # For reproducible results
        
        if self.native_dim >= self.target_dimensions:
            # If native is larger, we'll truncate
            self.expansion_matrix = np.eye(self.target_dimensions, self.native_dim)
        else:
            # Create expansion matrix using multiple techniques
            self.expansion_matrix = np.zeros((self.target_dimensions, self.native_dim))
            
            # 1. Direct mapping (1:1 for original dimensions)
            self.expansion_matrix[:self.native_dim, :] = np.eye(self.native_dim)
            
            # 2. Learned combinations for additional dimensions
            remaining_dims = self.target_dimensions - self.native_dim
            
            # Create combinations of original dimensions
            for i in range(remaining_dims):
                row_idx = self.native_dim + i
                # Use different combination strategies
                
                if i % 4 == 0:
                    # Linear combinations
                    weights = np.random.normal(0, 0.1, self.native_dim)
                    weights = weights / np.linalg.norm(weights)  # Normalize
                    self.expansion_matrix[row_idx, :] = weights
                
                elif i % 4 == 1:
                    # Sine transformations
                    indices = np.arange(self.native_dim)
                    weights = np.sin(indices * np.pi / self.native_dim + i) * 0.1
                    self.expansion_matrix[row_idx, :] = weights
                
                elif i % 4 == 2:
                    # Cosine transformations
                    indices = np.arange(self.native_dim)
                    weights = np.cos(indices * np.pi / self.native_dim + i) * 0.1
                    self.expansion_matrix[row_idx, :] = weights
                
                else:
                    # Polynomial combinations
                    weights = np.random.normal(0, 0.05, self.native_dim)
                    # Apply polynomial transformation
                    poly_weights = np.sign(weights) * np.power(np.abs(weights), 1.5)
                    self.expansion_matrix[row_idx, :] = poly_weights
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Embed a list of documents with dimension expansion
        
        Args:
            documents: List of document texts
            
        Returns:
            List of embedding vectors (target_dimensions each)
        """
        if not documents:
            return []
        
        print(f"🔄 Embedding {len(documents)} documents locally...")
        
        # Get native embeddings (completely local, no API calls)
        native_embeddings = self.embeddings.embed_documents(documents)
        
        # Expand to target dimensions
        expanded_embeddings = []
        for embedding in native_embeddings:
            expanded = self._expand_embedding(embedding)
            expanded_embeddings.append(expanded)
        
        print(f"✅ Documents embedded successfully to {self.target_dimensions} dimensions!")
        return expanded_embeddings
    
    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query with dimension expansion
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector (target_dimensions)
        """
        # Get native embedding (completely local)
        native_embedding = self.embeddings.embed_query(query)
        
        # Expand to target dimensions
        return self._expand_embedding(native_embedding)
    
    def _expand_embedding(self, embedding: List[float]) -> List[float]:
        """Expand embedding to target dimensions using learned matrix"""
        # Convert to numpy array
        embedding_array = np.array(embedding)
        
        # Apply expansion matrix
        expanded = np.dot(self.expansion_matrix, embedding_array)
        
        # Normalize to unit length (important for cosine similarity)
        norm = np.linalg.norm(expanded)
        if norm > 0:
            expanded = expanded / norm
        
        return expanded.tolist()
    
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
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the embedding model"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "native_dimensions": self.native_dim,
            "target_dimensions": self.target_dimensions,
            "expansion_method": "learned_matrix",
            "cost": "100% FREE",
            "api_calls": False,
            "rate_limits": False,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available()
        }
    
    def save_expansion_matrix(self, file_path: str):
        """Save the expansion matrix for reuse"""
        np.save(file_path, self.expansion_matrix)
        print(f"💾 Expansion matrix saved to {file_path}")
    
    def load_expansion_matrix(self, file_path: str):
        """Load a pre-trained expansion matrix"""
        self.expansion_matrix = np.load(file_path)
        print(f"📁 Expansion matrix loaded from {file_path}")


# Alternative: Simple padding method (faster but less sophisticated)
class SimplePaddedEmbeddings:
    """Simple embedding manager with zero-padding to 1536 dimensions"""
    
    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self.device = device or Config.get_device()
        
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        test_embedding = self.embeddings.embed_query("test")
        self.native_dim = len(test_embedding)
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        if not documents:
            return []
        
        native_embeddings = self.embeddings.embed_documents(documents)
        return [self._pad_to_1536(emb) for emb in native_embeddings]
    
    def embed_query(self, query: str) -> List[float]:
        native_embedding = self.embeddings.embed_query(query)
        return self._pad_to_1536(native_embedding)
    
    def _pad_to_1536(self, embedding: List[float]) -> List[float]:
        """Simple zero-padding to 1536 dimensions"""
        if len(embedding) >= 1536:
            return embedding[:1536]
        
        # Pad with zeros
        padded = embedding + [0.0] * (1536 - len(embedding))
        return padded
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "native_dimensions": self.native_dim,
            "target_dimensions": 1536,
            "method": "zero_padding",
            "cost": "100% FREE"
        }


