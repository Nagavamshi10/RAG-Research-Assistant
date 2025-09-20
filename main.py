"""
Main application entry point for the RAG system
"""

import os
import sys
import argparse
from dotenv import load_dotenv

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.rag_system import RAGSystem
from src.config import Config

def main():
    """Main application function"""
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="RAG Research Assistant")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat mode")
    parser.add_argument("--load-docs", action="store_true", help="Load documents from directory")
    parser.add_argument("--reset-db", action="store_true", help="Reset the vector database")
    parser.add_argument("--docs-path", type=str, help="Path to documents directory")
    parser.add_argument("--api-key", type=str, help="Groq API key")
    parser.add_argument("--query", type=str, help="Single query to process")
    parser.add_argument("--stats", action="store_true", help="Show system statistics")
    
    args = parser.parse_args()
    
    print_banner()
    
    try:
        rag = RAGSystem(
            groq_api_key=args.api_key,
            gemini_api_key=None,
            documents_path=args.docs_path,
            reset_database=args.reset_db
        )
        
        executed_command = False
        
        if args.load_docs:
            stats = rag.load_documents(args.docs_path)
            print(f"📊 Loading completed: {stats}")
            executed_command = True
        
        if args.stats:
            rag.print_system_stats()
            executed_command = True
        
        if args.query:
            response = rag.ask(args.query)
            print_response(response)
            executed_command = True
        
        if args.chat:
            rag.chat(enable_memory=True)
            executed_command = True
        
        if not executed_command:
            print_usage_examples()
            choice = input("\nWould you like to start chat mode? (y/n): ").lower().strip()
            if choice in ['y', 'yes']:
                rag.chat(enable_memory=True)
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        sys.exit(1)

def print_banner():
    """Print application banner"""
    print("=" * 60)
    print("🤖 RAG Research Assistant")
    print("   Powered by LangChain, ChromaDB & HuggingFace")
    print("=" * 60)

def print_usage_examples():
    """Print usage examples"""
    print("\n📖 Usage Examples:")
    print("  python main.py --chat                    # Interactive chat")
    print("  python main.py --load-docs              # Load documents")
    print("  python main.py --query \"Your question\"  # Single question")
    print("  python main.py --stats                  # Show statistics")
    print("  python main.py --reset-db               # Reset database")
    
    print("\n⚙️  Setup Instructions:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Create .env file with GROQ_API_KEY=your_api_key")
    print("3. Add .txt files to data/publications/ directory")
    print("4. Run: python main.py --chat")

def print_response(response):
    """Print formatted response"""
    if "error" in response:
        print(f"❌ Error: {response['error']}")
        return
    
    print(f"\n🤖 Answer: {response['answer']}")
    print(f"\n📊 Confidence: {response.get('confidence', 'unknown')}")
    print(f"📚 Sources used: {response.get('num_sources', 0)}")
    
    if response.get('sources'):
        print("\n📖 Source documents:")
        for i, source in enumerate(response['sources'][:3], 1):
            title = source['metadata'].get('title', 'Unknown')
            similarity = source.get('similarity', 0)
            print(f"  {i}. {title} (similarity: {similarity:.3f})")

def demo_mode():
    """Run a demo with sample questions"""
    print("\n🎯 Demo Mode - Sample Questions")
    print("-" * 40)
    
    sample_questions = [
        "What are effective techniques for handling class imbalance?",
        "How does SMOTE work for data augmentation?",
        "What is the difference between precision and recall?",
        "Explain threshold calibration in machine learning",
        "What are the best practices for model evaluation?"
    ]
    
    try:
        rag = RAGSystem()
        
        for i, question in enumerate(sample_questions, 1):
            print(f"\n📝 Question {i}: {question}")
            response = rag.ask(question, top_k=3)
            
            if "error" not in response:
                print(f"🤖 Answer: {response['answer'][:200]}...")
                print(f"📊 Confidence: {response['confidence']}")
            else:
                print(f"❌ {response['error']}")
            
            input("Press Enter to continue...")
    
    except Exception as e:
        print(f"❌ Demo error: {str(e)}")

if __name__ == "__main__":
    main()
