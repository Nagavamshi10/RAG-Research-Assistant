"""
Search and retrieval functionality for the RAG system
"""

from typing import List, Dict, Any, Optional
from .database import VectorDatabase
from .embeddings import EmbeddingManager
from .config import Config

class DocumentRetriever:
    """Handles intelligent document retrieval using semantic search"""
    
    def __init__(
        self, 
        database: VectorDatabase, 
        embedding_manager: EmbeddingManager,
        top_k: int = None,
        similarity_threshold: float = None
    ):
        """
        Initialize document retriever
        
        Args:
            database: Vector database instance
            embedding_manager: Embedding manager instance
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.database = database
        self.embedding_manager = embedding_manager
        self.top_k = top_k or Config.RETRIEVAL_TOP_K
        self.similarity_threshold = similarity_threshold or Config.SIMILARITY_THRESHOLD
        
        print(f"🎯 Retriever initialized with top_k={self.top_k}, threshold={self.similarity_threshold}")
    
    def search(
        self, 
        query: str, 
        top_k: int = None,
        filter_dict: Dict[str, Any] = None,
        include_similarity: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents using semantic similarity
        
        Args:
            query: Search query
            top_k: Number of results to return
            filter_dict: Metadata filters
            include_similarity: Whether to include similarity scores
            
        Returns:
            List of relevant document chunks with metadata
        """
        if not query.strip():
            return []
        
        top_k = top_k or self.top_k
        
        print(f"🔍 Searching for: '{query}'")
        query_embedding = self.embedding_manager.embed_query(query)
        
        results = self.database.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_dict=filter_dict
        )
        
        formatted_results = []
        
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][i]
                similarity = 1 - distance
                
                if similarity < self.similarity_threshold:
                    continue
                
                result = {
                    "content": doc,
                    "metadata": results["metadatas"][0][i],
                    "rank": i + 1
                }
                
                if include_similarity:
                    result["similarity"] = round(similarity, 4)
                    result["distance"] = round(distance, 4)
                
                formatted_results.append(result)
        
        return formatted_results
    
    def search_with_context(
        self, 
        query: str, 
        context_window: int = 1,
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Search and include context from neighboring chunks
        
        Args:
            query: Search query
            context_window: Number of chunks before/after to include
            top_k: Number of results to return
            
        Returns:
            List of results with extended context
        """
        results = self.search(query, top_k)
        
        return results
    
    def multi_query_search(
        self, 
        queries: List[str], 
        aggregation: str = "union",
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Search using multiple queries and aggregate results
        
        Args:
            queries: List of search queries
            aggregation: How to combine results ("union", "intersection")
            top_k: Number of results per query
            
        Returns:
            Aggregated search results
        """
        all_results = []
        seen_docs = set()
        
        for query in queries:
            query_results = self.search(query, top_k)
            
            for result in query_results:
                doc_id = result["metadata"].get("chunk_id", str(hash(result["content"])))
                
                if aggregation == "union":
                    if doc_id not in seen_docs:
                        all_results.append(result)
                        seen_docs.add(doc_id)
                elif aggregation == "intersection":
                    pass
        
        if all_results and "similarity" in all_results[0]:
            all_results.sort(key=lambda x: x["similarity"], reverse=True)
        
        return all_results[:top_k or self.top_k]
    
    def get_similar_documents(
        self, 
        document_id: str, 
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Find documents similar to a given document
        
        Args:
            document_id: ID of the reference document
            top_k: Number of similar documents to return
            
        Returns:
            List of similar documents
        """
        pass
    
    def explain_retrieval(self, query: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Explain why a particular document was retrieved for a query
        
        Args:
            query: Original search query
            result: Retrieved document result
            
        Returns:
            Explanation of the retrieval
        """
        return {
            "query": query,
            "document_title": result["metadata"].get("title", "Unknown"),
            "similarity": result.get("similarity", "N/A"),
            "key_terms": self._extract_key_terms(query, result["content"]),
            "chunk_info": {
                "chunk_index": result["metadata"].get("chunk_index", "N/A"),
                "total_chunks": result["metadata"].get("total_chunks", "N/A"),
                "filename": result["metadata"].get("filename", "N/A")
            }
        }
    
    def _extract_key_terms(self, query: str, content: str) -> List[str]:
        """Extract overlapping terms between query and content"""
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())
        common_words = query_words.intersection(content_words)
        
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        key_terms = [word for word in common_words if word not in stop_words and len(word) > 2]
        
        return key_terms
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval system statistics"""
        db_stats = self.database.get_collection_stats()
        
        return {
            "database_stats": db_stats,
            "retrieval_config": {
                "top_k": self.top_k,
                "similarity_threshold": self.similarity_threshold,
                "embedding_model": self.embedding_manager.model_name,
                "embedding_info": self._get_embedding_info()
            }
        }
    
    def _get_embedding_info(self):
        """Get embedding dimension info handling different manager types"""
        if hasattr(self.embedding_manager, 'embedding_dim'):
            return f"{self.embedding_manager.embedding_dim}D"
        elif hasattr(self.embedding_manager, 'target_dimensions') and hasattr(self.embedding_manager, 'native_dim'):
            return f"{self.embedding_manager.native_dim}→{self.embedding_manager.target_dimensions}D (hybrid)"
        elif hasattr(self.embedding_manager, 'target_dimensions'):
            return f"{self.embedding_manager.target_dimensions}D"
        else:
            return "Unknown"
