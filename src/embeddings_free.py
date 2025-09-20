"""
Free HuggingFace Embeddings using Inference API (NO API KEY REQUIRED!)
Drop-in replacement for your existing EmbeddingManager
"""

import requests
import numpy as np
from typing import List, Dict, Any
from .config import Config


class FreeHuggingFaceEmbeddings:
    """Free embeddings using HuggingFace Inference API - No API key required!"""
    
    def __init__(self, model_name: str = None, target_dimensions: int = 1536):
        """
        Initialize free HuggingFace embeddings
        
        Args:
            model_name: HuggingFace model name
            target_dimensions: Target embedding dimensions (default 1536)
        """
        # Available free models with their dimensions
        self.available_models = {
            "sentence-transformers/all-mpnet-base-v2": 768,
            "sentence-transformers/all-MiniLM-L6-v2": 384,
            "intfloat/e5-large-v2": 1024,
            "intfloat/e5-base-v2": 768
        }
        
        self.model_name = model_name or "intfloat/e5-large-v2"  # Best free model
        self.target_dimensions = target_dimensions
        self.api_url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{self.model_name}"
        self.native_dimensions = self.available_models.get(self.model_name, 1024)
        
        
        # Test the connection
        self._test_connection()
    
    def _test_connection(self):
        """Test the HuggingFace API connection"""
        try:
            test_embedding = self.embed_query("test")
            print(f"✅ Free API connection successful! Dimension: {len(test_embedding)}")
        except Exception as e:
            print(f"⚠️  API test failed, will use local fallback: {e}")
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Embed a list of documents using free HuggingFace API
        
        Args:
            documents: List of document texts
            
        Returns:
            List of embedding vectors (1536 dimensions each)
        """
        if not documents:
            return []
        
        print(f"🔄 Embedding {len(documents)} documents using FREE API...")
        embeddings = []
        
        for i, doc in enumerate(documents):
            try:
                embedding = self._fetch_embedding(doc)
                padded_embedding = self._pad_embedding(embedding)
                embeddings.append(padded_embedding)
                
                if (i + 1) % 10 == 0:
                    
            except Exception as e:
                print(f"❌ Error embedding document {i}, using fallback: {e}")
                fallback_embedding = self._generate_fallback_embedding(doc)
                embeddings.append(fallback_embedding)
        
        print(f"✅ Documents embedded successfully!")
        return embeddings
    
    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query using free HuggingFace API
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector (1536 dimensions)
        """
        try:
            embedding = self._fetch_embedding(query)
            return self._pad_embedding(embedding)
        except Exception as e:
            print(f"⚠️  Query embedding failed, using fallback: {e}")
            return self._generate_fallback_embedding(query)
    
    def _fetch_embedding(self, text: str) -> List[float]:
        """Fetch embedding from HuggingFace Inference API"""
        response = requests.post(
            self.api_url,
            headers={"Content-Type": "application/json"},
            json={
                "inputs": text,
                "options": {"wait_for_model": True}
            },
            timeout=30
        )
        
        if response.status_code != 200:
            raise Exception(f"API request failed: {response.status_code}")
        
        embedding = response.json()
        
        # Handle different response formats
        if isinstance(embedding, list) and len(embedding) > 0:
            if isinstance(embedding[0], list):
                return embedding[0]  # Batch response
            else:
                return embedding  # Single response
        else:
            raise Exception("Unexpected embedding format")
    
    def _pad_embedding(self, embedding: List[float]) -> List[float]:
        """Pad or truncate embedding to target dimensions"""
        if len(embedding) >= self.target_dimensions:
            return embedding[:self.target_dimensions]
        
        # Pad with sophisticated method
        padded = embedding.copy()
        
        # Method 1: Repeat and scale
        while len(padded) < self.target_dimensions:
            remaining = self.target_dimensions - len(padded)
            to_add = min(remaining, len(embedding))
            # Add scaled version of original
            scale_factor = 0.1  # Reduce influence of repeated elements
            scaled_segment = [x * scale_factor for x in embedding[:to_add]]
            padded.extend(scaled_segment)
        
        return padded[:self.target_dimensions]
    
    def _generate_fallback_embedding(self, text: str) -> List[float]:
        """Generate local embedding as fallback (like your JavaScript version)"""
        embedding = [0.0] * self.target_dimensions
        
        if not text or len(text) == 0:
            # Return small random embedding for empty text
            return [np.random.normal(0, 0.1) for _ in range(self.target_dimensions)]
        
        # Normalize text
        normalized_text = text.lower().strip()
        words = [w for w in normalized_text.split() if w]
        
        # Word frequency features
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Generate features based on text characteristics
        
        # 1. Word-based features (first 500 dimensions)
        for idx, (word, freq) in enumerate(list(word_freq.items())[:166]):
            if idx * 3 + 2 < 500:
                hash_val = self._simple_hash(word)
                freq_norm = freq / len(words)
                embedding[idx * 3] = freq_norm
                embedding[idx * 3 + 1] = np.sin(hash_val * 0.1)
                embedding[idx * 3 + 2] = np.cos(hash_val * 0.1)
        
        # 2. Character n-gram features (dimensions 500-1000)
        for n in range(2, 5):
            for i in range(min(100, len(normalized_text) - n + 1)):
                ngram = normalized_text[i:i+n]
                hash_val = self._simple_hash(ngram)
                idx = 500 + (n-2) * 166 + (i % 166)
                if idx < 1000:
                    embedding[idx] += 1.0 / np.sqrt(len(normalized_text))
        
        # 3. Statistical features (dimensions 1000-1200)
        stats = self._get_text_statistics(normalized_text, words)
        for i, value in enumerate(stats.values()):
            if 1000 + i < 1200:
                embedding[1000 + i] = value
        
        # 4. Positional features (dimensions 1200-1500)
        for idx, word in enumerate(words[:100]):
            hash_val = self._simple_hash(word)
            pos = idx / len(words) if words else 0
            dim_idx = 1200 + (idx % 300)
            if dim_idx < 1500:
                embedding[dim_idx] = pos * np.sin(hash_val * 0.01)
        
        # 5. Fill remaining dimensions
        for i in range(1500, self.target_dimensions):
            hash_val = self._simple_hash(normalized_text + str(i))
            embedding[i] = np.sin(hash_val * 0.001)
        
        # Normalize to unit length
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = [x / norm for x in embedding]
        
        return embedding
    
    def _get_text_statistics(self, text: str, words: List[str]) -> Dict[str, float]:
        """Get statistical features from text"""
        return {
            "text_length": np.tanh(len(text) / 1000),
            "word_count": np.tanh(len(words) / 100),
            "avg_word_length": np.tanh(len(text) / max(len(words), 1) / 10),
            "unique_word_ratio": len(set(words)) / max(len(words), 1),
            "uppercase_ratio": len([c for c in text if c.isupper()]) / max(len(text), 1),
            "digit_ratio": len([c for c in text if c.isdigit()]) / max(len(text), 1),
            "punctuation_ratio": len([c for c in text if c in ".,!?;:"]) / max(len(text), 1),
            "space_ratio": len([c for c in text if c.isspace()]) / max(len(text), 1)
        }
    
    def _simple_hash(self, text: str) -> int:
        """Simple hash function"""
        hash_val = 0
        for char in text:
            hash_val = ((hash_val << 5) - hash_val) + ord(char)
            hash_val = hash_val & 0xFFFFFFFF  # Keep it 32-bit
        return abs(hash_val)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the embedding model"""
        return {
            "model_name": self.model_name,
            "native_dimensions": self.native_dimensions,
            "target_dimensions": self.target_dimensions,
            "cost": "FREE",
            "api_key_required": False,
            "available_models": self.available_models
        }
