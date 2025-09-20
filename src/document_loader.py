"""
Document loading and text chunking functionality
"""

import os
import json
from typing import List, Dict, Any
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import Config

class DocumentProcessor:
    """Handles document loading and chunking operations"""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len
        )
        
    
    def load_documents_from_directory(self, documents_path: str = None) -> List[Dict[str, Any]]:
        """
        Load all .txt and .json documents from their respective directories
        
        Args:
            documents_path: Path to TXT documents directory (optional, uses config default)
            
        Returns:
            List of document dictionaries with content and metadata
        """
        # Use provided path or default paths from config
        txt_path = documents_path or Config.DOCUMENTS_PATH
        json_path = Config.JSON_DOCUMENTS_PATH
        
        documents = []
        
        
        if os.path.exists(txt_path):
            print(f"📄 Searching for .txt files in: {txt_path}")
            txt_files_found = 0
            for filename in os.listdir(txt_path):
                if filename.endswith('.txt'):
                    file_path = os.path.join(txt_path, filename)
                    documents.extend(self._load_txt_file(file_path, filename))
                    txt_files_found += 1
            print(f"📄 Found {txt_files_found} .txt files")
        else:
            print(f"📁 Creating TXT documents directory: {txt_path}")
            os.makedirs(txt_path, exist_ok=True)
        
        if os.path.exists(json_path):
            json_files_found = 0
            for filename in os.listdir(json_path):
                if filename.endswith('.json'):
                    file_path = os.path.join(json_path, filename)
                    documents.extend(self._load_json_file(file_path, filename))
                    json_files_found += 1
        else:
            print(f"📁 Creating JSON documents directory: {json_path}")
            os.makedirs(json_path, exist_ok=True)
        
        if len(documents) > 0:
            print(f"📄 Loaded {len(documents)} documents")
        return documents
    
    def _load_txt_file(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Load a single .txt file"""
        documents = []
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            loaded_docs = loader.load()
            
            for doc in loaded_docs:
                documents.append({
                    "content": doc.page_content,
                    "filename": filename,
                    "source": file_path,
                    "title": filename.replace('.txt', '').replace('_', ' ').title(),
                    "type": "text_file"
                })
            
            print(f"✅ Loaded TXT: {filename}")
            
        except Exception as e:
            print(f"❌ Error loading {filename}: {str(e)}")
        
        return documents
    
    def _load_json_file(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Load a JSON file containing publications data"""
        documents = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle different JSON structures
            if isinstance(data, list):
                # Array of publications
                publications = data
            elif isinstance(data, dict) and 'publications' in data:
                # Object with publications key
                publications = data['publications']
            else:
                # Single publication object
                publications = [data]
            
            for i, pub in enumerate(publications):
                # Extract main content fields
                content_parts = []
                
                if 'title' in pub:
                    content_parts.append(f"Title: {pub['title']}")
                
                if 'publication_description' in pub:
                    content_parts.append(f"Content: {pub['publication_description']}")
                elif 'description' in pub:
                    content_parts.append(f"Content: {pub['description']}")
                elif 'content' in pub:
                    content_parts.append(f"Content: {pub['content']}")
                
                if 'username' in pub:
                    content_parts.append(f"Author: {pub['username']}")
                elif 'author' in pub:
                    content_parts.append(f"Author: {pub['author']}")
                
                if 'license' in pub:
                    content_parts.append(f"License: {pub['license']}")
                
                # Combine all content
                combined_content = "\n\n".join(content_parts)
                
                if combined_content.strip():  # Only add if there's actual content
                    documents.append({
                        "content": combined_content,
                        "filename": filename,
                        "source": file_path,
                        "title": pub.get('title', f'Publication {i+1}'),
                        "type": "json_publication",
                        "publication_id": pub.get('id', f'pub_{i}'),
                        "author": pub.get('username', pub.get('author', 'Unknown')),
                        "license": pub.get('license', 'Not specified')
                    })
            
            print(f"✅ Loaded JSON: {filename} ({len(publications)} publications)")
            
        except Exception as e:
            print(f"❌ Error loading JSON {filename}: {str(e)}")
        
        return documents
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk a single document
        
        Args:
            document: Document dictionary with content and metadata
            
        Returns:
            List of chunk dictionaries
        """
        content = document["content"]
        chunks = self.text_splitter.split_text(content)
        
        chunk_data = []
        for i, chunk in enumerate(chunks):
            chunk_data.append({
                "content": chunk,
                "chunk_id": f"{document['filename']}_{i}",
                "chunk_index": i,
                "total_chunks": len(chunks),
                "title": document["title"],
                "filename": document["filename"],
                "source": document["source"]
            })
        
        return chunk_data
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk multiple documents
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of chunk dictionaries
        """
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        
        print(f"🔢 Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def load_and_chunk_documents(self, documents_path: str = None) -> List[Dict[str, Any]]:
        """
        Load documents from directory and chunk them
        
        Args:
            documents_path: Path to documents directory
            
        Returns:
            List of chunk dictionaries ready for embedding
        """
        documents = self.load_documents_from_directory(documents_path)
        
        if not documents:
            print("⚠️  No documents found. Please add .txt files to ./data/publications/ or .json files to ./data/")
            return []
        
        chunks = self.chunk_documents(documents)
        return chunks
    
    def get_chunk_texts(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """Extract text content from chunk dictionaries"""
        return [chunk["content"] for chunk in chunks]
    
    def get_chunk_metadatas(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract metadata from chunk dictionaries"""
        metadatas = []
        for chunk in chunks:
            metadata = {k: v for k, v in chunk.items() if k != "content"}
            metadatas.append(metadata)
        return metadatas
    
    def get_stats(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about the chunks"""
        if not chunks:
            return {"total_chunks": 0}
        
        chunk_lengths = [len(chunk["content"]) for chunk in chunks]
        unique_sources = set(chunk["filename"] for chunk in chunks)
        
        return {
            "total_chunks": len(chunks),
            "unique_documents": len(unique_sources),
            "avg_chunk_length": sum(chunk_lengths) / len(chunk_lengths),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "document_files": list(unique_sources)
        }

