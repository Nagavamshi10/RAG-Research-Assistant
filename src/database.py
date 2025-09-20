"""
ChromaDB database operations for vector storage and retrieval
"""

import chromadb
from typing import List, Dict, Any, Optional
from .config import Config

class VectorDatabase:
    """Handles ChromaDB operations for the RAG system"""
    
    def __init__(self, db_path: str = None, collection_name: str = None):
        """
        Initialize ChromaDB client and collection
        
        Args:
            db_path: Path to store the database
            collection_name: Name of the collection
        """
        self.db_path = db_path or Config.CHROMADB_PATH
        self.collection_name = collection_name or Config.COLLECTION_NAME
        
        self.client = chromadb.PersistentClient(path=self.db_path)
        
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
    
    def add_documents(
        self, 
        documents: List[str], 
        embeddings: List[List[float]], 
        metadatas: List[Dict[str, Any]] = None,
        ids: List[str] = None
    ) -> None:
        """
        Add documents to the collection
        
        Args:
            documents: List of document texts
            embeddings: List of embedding vectors
            metadatas: List of metadata dictionaries
            ids: List of document IDs
        """
        if ids is None:
            start_id = self.collection.count()
            ids = [f"doc_{start_id + i}" for i in range(len(documents))]
        
        if metadatas is None:
            metadatas = [{"source": "unknown"} for _ in documents]
        
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ Added {len(documents)} documents to collection")
    
    def search(
        self, 
        query_embedding: List[float], 
        top_k: int = None,
        filter_dict: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_dict: Metadata filters
            
        Returns:
            Search results dictionary
        """
        top_k = top_k or Config.RETRIEVAL_TOP_K
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
            where=filter_dict
        )
        
        return results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        return {
            "total_documents": self.collection.count(),
            "collection_name": self.collection_name,
            "db_path": self.db_path
        }
    
    def delete_collection(self) -> None:
        """Delete the entire collection"""
        self.client.delete_collection(name=self.collection_name)
        print(f"🗑️ Deleted collection: {self.collection_name}")
    
    def reset_collection(self) -> None:
        """Reset collection (delete and recreate)"""
        try:
            self.client.delete_collection(name=self.collection_name)
        except:
            pass
        
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"🔄 Reset collection: {self.collection_name}")
