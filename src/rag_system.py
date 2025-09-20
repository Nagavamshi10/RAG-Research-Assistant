"""
Main RAG system orchestrator combining all components
"""

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate

from .config import Config
from .database import VectorDatabase
from .embeddings_hybrid import HybridEmbeddingManager
from .document_loader import DocumentProcessor
from .retriever import DocumentRetriever

class RAGSystem:
    """Complete RAG system combining retrieval and generation"""
    
    def __init__(
        self, 
        groq_api_key: str = None,
        gemini_api_key: str = None,
        documents_path: str = None,
        reset_database: bool = False,
        auto_load: bool = False
    ):
        """
        Initialize RAG system
        
        Args:
        groq_api_key: Groq API key for LLM (if using Groq)
        gemini_api_key: Google Gemini API key for LLM (if using Gemini)
        documents_path: Path to documents directory
            reset_database: Whether to reset the database
            auto_load: Whether to automatically load documents if database is empty
        """
        # Validate configuration
        Config.validate()
        
        
        # Set API keys based on provider
        self.llm_provider = Config.LLM_PROVIDER
        self.groq_api_key = groq_api_key or Config.GROQ_API_KEY
        self.gemini_api_key = gemini_api_key or Config.GEMINI_API_KEY
        
        if self.llm_provider == "groq" and not self.groq_api_key:
            print("⚠️  Warning: No Groq API key provided. LLM functionality will be limited.")
        elif self.llm_provider == "gemini" and not self.gemini_api_key:
            print("⚠️  Warning: No Gemini API key provided. LLM functionality will be limited.")
        
        # Initialize components
        self.database = VectorDatabase()
        self.embedding_manager = HybridEmbeddingManager(target_dimensions=1536)
        self.document_processor = DocumentProcessor()
        self.retriever = DocumentRetriever(self.database, self.embedding_manager)
        
        # Initialize LLM if API key is available
        self.llm = self._initialize_llm()
        
        # Setup prompt template
        self.prompt_template = self._create_prompt_template()
        
        # Reset database if requested
        if reset_database:
            self.database.reset_collection()
        
        # Load documents if database is empty and auto_load is enabled
        if auto_load and self.database.collection.count() == 0:
            print("📚 Database is empty. Auto-loading documents...")
            self.load_documents(documents_path)
        
        print("✅ RAG System initialized successfully!")
    
    def _initialize_llm(self):
        """Initialize the language model based on provider"""
        if self.llm_provider == "groq":
            if not self.groq_api_key:
                return None
            try:
                llm = ChatGroq(
                    groq_api_key=self.groq_api_key,
                    model_name=Config.LLM_MODEL,
                    temperature=Config.LLM_TEMPERATURE
                )
                print(f"🤖 Groq LLM initialized: {Config.LLM_MODEL}")
                return llm
            except Exception as e:
                print(f"❌ Error initializing Groq LLM: {str(e)}")
                return None
                
        elif self.llm_provider == "gemini":
            if not self.gemini_api_key:
                return None
            try:
                llm = ChatGoogleGenerativeAI(
                    model=Config.LLM_MODEL,
                    google_api_key=self.gemini_api_key,
                    temperature=Config.LLM_TEMPERATURE
                )
                print(f"🤖 Gemini LLM initialized: {Config.LLM_MODEL}")
                return llm
            except Exception as e:
                print(f"❌ Error initializing Gemini LLM: {str(e)}")
                return None
        else:
            print(f"❌ Unknown LLM provider: {self.llm_provider}")
            return None
    
    def _create_prompt_template(self) -> PromptTemplate:
        """Create the enhanced prompt template for RAG using advanced prompting strategies"""
        template = """# ROLE & PERSONA
You are Dr. Research, a world-class AI research assistant with expertise in machine learning, data science, and academic research. You have the ability to synthesize complex research findings into clear, actionable insights.

# INSTRUCTION
Analyze the provided research context and generate a comprehensive, evidence-based answer to the user's question using systematic reasoning.

# RESEARCH CONTEXT
{context}

# USER QUESTION
{question}

# REASONING FRAMEWORK
Follow this systematic approach:

## 1. SELF-ASK ANALYSIS
- What specific information is the user seeking?
- What key concepts from the research context are relevant?
- Are there any gaps in the provided information?
- What sub-questions need to be addressed?

## 2. CHAIN OF THOUGHT PROCESSING
- Break down the question into logical components
- Connect relevant research findings to each component
- Identify relationships between different pieces of evidence
- Synthesize findings into a coherent understanding

## 3. REACT REASONING
- THINK: What does the research evidence suggest?
- ACT: Apply findings to answer the specific question
- OBSERVE: Are there contradictions or supporting evidence?
- REFLECT: Is the answer complete and well-supported?

# OUTPUT FORMAT
Structure your response as follows:

## Direct Answer
[Provide a clear, concise answer to the main question]

## Detailed Explanation
[Elaborate on the answer with supporting evidence from the research]

## Key Findings
- **Finding 1**: [Specific research insight with source reference]
- **Finding 2**: [Additional evidence or methodology]
- **Finding 3**: [Practical applications or implications]

## Confidence Assessment
[High/Medium/Low] - Based on the strength and relevance of available evidence

## Limitations & Gaps
[Acknowledge any missing information or areas requiring additional research]

# OUTPUT CONSTRAINTS
- Length: 200-400 words for the main response
- Style: Professional but accessible to both experts and practitioners
- Citations: Reference specific research sources when possible
- Accuracy: Only make claims supported by the provided context

# TONE & STYLE
- Authoritative yet approachable
- Evidence-based and objective
- Clear and well-structured
- Practical and actionable where applicable

# EXAMPLE OUTPUT STRUCTURE
```
## Direct Answer
SMOTE (Synthetic Minority Oversampling Technique) is a data augmentation method that generates synthetic examples to address class imbalance by creating new minority class instances through interpolation.

## Detailed Explanation
Based on the research findings, SMOTE works by...

## Key Findings
- **Methodology**: SMOTE selects minority class instances and creates synthetic examples along line segments between k-nearest neighbors
- **Effectiveness**: Helps prevent overfitting compared to simple duplication methods
- **Applications**: Particularly effective in fraud detection and medical diagnosis scenarios

## Confidence Assessment
High - The research provides clear algorithmic details and empirical evidence

## Limitations & Gaps
The provided research doesn't cover optimal k-value selection or performance comparison with newer variants like ADASYN
```

# GOAL
Generate insights that help researchers, practitioners, and students understand complex ML concepts and apply them effectively in their work.

# RESPONSE
Please provide your analysis following the structure above:"""
        
        return PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
    
    def load_documents(self, documents_path: str = None) -> Dict[str, Any]:
        """
        Load and process documents into the vector database
        
        Args:
            documents_path: Path to documents directory
            
        Returns:
            Processing statistics
        """
        print("📖 Loading and processing documents...")
        
        # Load and chunk documents
        chunks = self.document_processor.load_and_chunk_documents(documents_path)
        
        if not chunks:
            print("⚠️  No documents found to process.")
            return {"status": "no_documents", "processed": 0}
        
        # Extract text and metadata
        chunk_texts = self.document_processor.get_chunk_texts(chunks)
        chunk_metadatas = self.document_processor.get_chunk_metadatas(chunks)
        
        # Generate embeddings
        print("🔄 Generating embeddings...")
        embeddings = self.embedding_manager.embed_documents(chunk_texts)
        
        # Store in database
        print("💾 Storing in vector database...")
        self.database.add_documents(
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas
        )
        
        stats = self.document_processor.get_stats(chunks)
        stats["status"] = "success"
        
        print("✅ Documents loaded successfully!")
        return stats
    
    def search(
        self, 
        query: str, 
        top_k: int = None,
        explain: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents
        
        Args:
            query: Search query
            top_k: Number of results to return
            explain: Whether to include explanations
            
        Returns:
            Search results
        """
        results = self.retriever.search(query, top_k)
        
        if explain and results:
            for result in results:
                explanation = self.retriever.explain_retrieval(query, result)
                result["explanation"] = explanation
        
        return results
    
    def _is_greeting_or_casual(self, question: str) -> bool:
        """
        Check if the question is a greeting or casual conversation
        
        Args:
            question: The question to check
            
        Returns:
            True if it's a greeting/casual, False if it's a research question
        """
        question_lower = question.lower().strip()
        
        # Common greetings and casual phrases
        greetings = {
            'hi', 'hii', 'hello', 'hey', 'good morning', 'good afternoon', 
            'good evening', 'how are you', 'whats up', "what's up", 'sup',
            'thanks', 'thank you', 'bye', 'goodbye', 'see you', 'good night',
            'how do you do', 'nice to meet you', 'pleased to meet you'
        }
        
        # Check for exact matches
        if question_lower in greetings:
            return True
            
        # Check for phrases that start with greetings
        greeting_starters = ['hi ', 'hello ', 'hey ', 'good morning', 'good afternoon', 'good evening']
        if any(question_lower.startswith(starter) for starter in greeting_starters):
            return True
            
        # Very short questions (likely casual)
        if len(question.split()) <= 2 and len(question) <= 10:
            return True
            
        return False
    
    def _generate_casual_response(self, question: str) -> Dict[str, Any]:
        """
        Generate a casual response without RAG search
        
        Args:
            question: The casual question/greeting
            
        Returns:
            Dictionary with casual response
        """
        try:
            casual_prompt = f"""You are a friendly AI research assistant. The user said: "{question}"

This appears to be a greeting or casual conversation, not a research question. 
Please respond in a friendly, conversational way and gently guide them to ask research questions.

Keep your response short (1-2 sentences) and friendly. Mention that you're here to help with research questions.

Response:"""
            
            response = self.llm.invoke(casual_prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            
            return {
                "answer": answer.strip(),
                "confidence": "high", 
                "num_sources": 0,
                "sources": []
            }
            
        except Exception as e:
            return {
                "answer": "Hello! I'm your research assistant. How can I help you with your research questions today?",
                "confidence": "high",
                "num_sources": 0, 
                "sources": []
            }

    def ask(
        self, 
        question: str, 
        top_k: int = None,
        include_sources: bool = True,
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        Ask a question and get an AI-generated answer based on retrieved documents
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            include_sources: Whether to include source information
            stream: Whether to stream the response
            
        Returns:
            Answer with sources and metadata
        """
        if not self.llm:
            return {
                "error": "LLM not available. Please provide a valid Groq API key.",
                "question": question,
                "sources": self.search(question, top_k) if include_sources else []
            }
        
        print(f"💭 Processing question: '{question}'")
        
        # Check if this is a greeting or casual conversation
        if self._is_greeting_or_casual(question):
            print("👋 Detected greeting - responding directly")
            return self._generate_casual_response(question)
        
        # Retrieve relevant documents for research questions
        print(f"🔍 Searching for: '{question}'")
        retrieved_docs = self.search(question, top_k)
        
        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant information in the knowledge base to answer your question.",
                "question": question,
                "sources": [],
                "confidence": "low"
            }
        
        # Build context from retrieved documents
        context = self._build_context(retrieved_docs)
        
        # Generate answer using LLM
        try:
            prompt = self.prompt_template.format(context=context, question=question)
            
            if stream:
                # TODO: Implement streaming response
                response = self.llm.invoke(prompt)
            else:
                response = self.llm.invoke(prompt)
            
            answer = response.content
            
            # Calculate confidence based on similarity scores
            confidence = self._calculate_confidence(retrieved_docs)
            
            result = {
                "answer": answer,
                "question": question,
                "confidence": confidence,
                "num_sources": len(retrieved_docs)
            }
            
            if include_sources:
                result["sources"] = retrieved_docs
            
            print("✅ Answer generated successfully!")
            return result
            
        except Exception as e:
            print(f"❌ Error generating answer: {str(e)}")
            return {
                "error": f"Error generating answer: {str(e)}",
                "question": question,
                "sources": retrieved_docs if include_sources else []
            }
    
    def _build_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved documents"""
        context_parts = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            title = doc["metadata"].get("title", "Unknown Document")
            content = doc["content"]
            
            context_parts.append(f"Source {i} - {title}:\n{content}")
        
        return "\n\n".join(context_parts)
    
    def _calculate_confidence(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Calculate confidence level based on retrieval results"""
        if not retrieved_docs:
            return "none"
        
        # Get average similarity
        similarities = [doc.get("similarity", 0) for doc in retrieved_docs]
        avg_similarity = sum(similarities) / len(similarities)
        
        if avg_similarity >= 0.8:
            return "high"
        elif avg_similarity >= 0.6:
            return "medium"
        else:
            return "low"
    
    def chat(self, enable_memory: bool = False):
        """
        Start an interactive chat session
        
        Args:
            enable_memory: Whether to maintain conversation memory
        """
        print("💬 Starting RAG Chat Session")
        print("Type 'quit', 'exit', or 'bye' to end the session")
        print("Type 'help' for available commands")
        print("-" * 50)
        
        conversation_history = []
        
        while True:
            try:
                user_input = input("\n🤔 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("👋 Goodbye!")
                    break
                
                elif user_input.lower() == 'help':
                    self._print_chat_help()
                    continue
                
                elif user_input.lower() == 'stats':
                    self.print_system_stats()
                    continue
                
                elif user_input.lower().startswith('search '):
                    query = user_input[7:]  # Remove 'search ' prefix
                    results = self.search(query, top_k=3)
                    self._print_search_results(results)
                    continue
                
                elif not user_input:
                    continue
                
                # Process the question
                response = self.ask(user_input, include_sources=True)
                
                if "error" in response:
                    print(f"❌ {response['error']}")
                else:
                    print(f"\n🤖 Assistant: {response['answer']}")
                    print(f"\n📊 Confidence: {response['confidence']} | Sources: {response['num_sources']}")
                    
                    if response.get("sources"):
                        print("\n📚 Sources:")
                        for i, source in enumerate(response["sources"][:3], 1):
                            title = source["metadata"].get("title", "Unknown")
                            similarity = source.get("similarity", 0)
                            print(f"  {i}. {title} (similarity: {similarity:.3f})")
                
                if enable_memory:
                    conversation_history.append({
                        "question": user_input,
                        "answer": response.get("answer", "Error occurred")
                    })
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {str(e)}")
    
    def _print_chat_help(self):
        """Print available chat commands"""
        print("\n📖 Available Commands:")
        print("  help     - Show this help message")
        print("  stats    - Show system statistics")
        print("  search <query> - Search documents without LLM")
        print("  quit/exit/bye - End the session")
        print("\nJust type your question for AI-powered answers!")
    
    def _print_search_results(self, results: List[Dict[str, Any]]):
        """Print search results in a formatted way"""
        if not results:
            print("🔍 No results found.")
            return
        
        print(f"\n🔍 Found {len(results)} results:")
        for i, result in enumerate(results, 1):
            title = result["metadata"].get("title", "Unknown")
            similarity = result.get("similarity", 0)
            content_preview = result["content"][:150] + "..." if len(result["content"]) > 150 else result["content"]
            
            print(f"\n{i}. {title} (similarity: {similarity:.3f})")
            print(f"   {content_preview}")
    
    def print_system_stats(self):
        """Print comprehensive system statistics"""
        print("\n📊 RAG System Statistics")
        print("=" * 40)
        
        # Database stats
        db_stats = self.database.get_collection_stats()
        print(f"📚 Documents in database: {db_stats['total_documents']}")
        print(f"💾 Database path: {db_stats['db_path']}")
        
        # Embedding stats
        embed_info = self.embedding_manager.get_model_info()
        print(f"🤖 Embedding model: {embed_info['model_name']}")
        print(f"💻 Device: {embed_info['device']}")
        
        # Handle different embedding types
        if 'embedding_dim' in embed_info:
            print(f"📏 Embedding dimension: {embed_info['embedding_dim']}")
        elif 'target_dimensions' in embed_info and 'native_dimensions' in embed_info:
            print(f"📏 Embedding dimensions: {embed_info['native_dimensions']} → {embed_info['target_dimensions']} (hybrid)")
        elif 'target_dimensions' in embed_info:
            print(f"📏 Embedding dimension: {embed_info['target_dimensions']}")
        else:
            print("📏 Embedding dimension: Unknown")
        
        # Retrieval stats
        retrieval_stats = self.retriever.get_retrieval_stats()
        retrieval_config = retrieval_stats["retrieval_config"]
        print(f"🎯 Retrieval top_k: {retrieval_config['top_k']}")
        print(f"📐 Similarity threshold: {retrieval_config['similarity_threshold']}")
        
        # LLM stats
        if self.llm:
            print(f"🧠 LLM model: {Config.LLM_MODEL}")
            print(f"🌡️  Temperature: {Config.LLM_TEMPERATURE}")
        else:
            print("🧠 LLM: Not available (missing API key)")
        
        print("=" * 40)
    
    def add_document(self, content: str, title: str, metadata: Dict[str, Any] = None) -> bool:
        """
        Add a single document to the system
        
        Args:
            content: Document content
            title: Document title
            metadata: Additional metadata
            
        Returns:
            Success status
        """
        try:
            # Create document dictionary
            document = {
                "content": content,
                "title": title,
                "filename": f"{title.lower().replace(' ', '_')}.txt",
                "source": "manual_input"
            }
            
            if metadata:
                document.update(metadata)
            
            # Chunk the document
            chunks = self.document_processor.chunk_document(document)
            
            # Extract text and metadata
            chunk_texts = [chunk["content"] for chunk in chunks]
            chunk_metadatas = [{k: v for k, v in chunk.items() if k != "content"} for chunk in chunks]
            
            # Generate embeddings
            embeddings = self.embedding_manager.embed_documents(chunk_texts)
            
            # Store in database
            self.database.add_documents(
                documents=chunk_texts,
                embeddings=embeddings,
                metadatas=chunk_metadatas
            )
            
            print(f"✅ Added document '{title}' with {len(chunks)} chunks")
            return True
            
        except Exception as e:
            print(f"❌ Error adding document: {str(e)}")
            return False
