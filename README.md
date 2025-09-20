# 🤖 Advanced RAG Research Assistant

A state-of-the-art Retrieval Augmented Generation (RAG) system built with LangChain, ChromaDB, and HuggingFace embeddings. This system uses **advanced prompting strategies** and **dual-format document support** to provide research-grade answers with systematic reasoning.

## ✨ Enhanced Features

- **🧠 Advanced Reasoning**: Self-Ask + Chain of Thought + ReAct prompting frameworks
- **🤖 Smart LLM Support**: Google Gemini (FREE) and Groq integration with automatic provider switching
- **👋 Intelligent Chat**: Greeting detection - casual conversations get direct responses, research questions trigger RAG
- **📊 Structured Outputs**: Professional responses with confidence assessment and limitations
- **📚 Dual Format Support**: Both `.txt` files and `.json` publications data
- **🔍 Hybrid Embeddings**: Enhanced 768→1536 dimension expansion for better semantic search
- **💾 Persistent Storage**: ChromaDB vector database for fast retrieval
- **🎯 Smart Chunking**: Intelligent text splitting with overlap for context preservation
- **📊 Confidence Scoring**: Transparent reliability assessment for every answer
- **⚙️ Environment Config**: Fully configurable via `.env` file - no hard-coded values
- **🔧 Production Ready**: Professional architecture with comprehensive error handling

## 🏗️ Enhanced Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Documents     │    │   Hybrid        │    │  Vector DB      │
│ .txt (research) │───▶│   Embeddings    │───▶│  (ChromaDB)     │
│ .json (pubs)    │    │768→1536 dims    │    │ Persistent      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
        User Query ──── Greeting Detection ────────────┤
             │                   │                     │
             │                   ▼                     ▼
             │          ┌─────────────────┐   ┌─────────────────┐
             │          │ Direct Response │   │ RAG Retrieval   │
             │          │ (Casual Chat)   │   │ (Research Q's)  │
             │          └─────────────────┘   └─────────────────┘
             │                   │                     │
             └───────────────────┴─────────────────────┘
                                 │
                      ┌─────────────────┐
                      │ Smart LLM       │
                      │ Gemini (FREE)   │
                      │ or Groq (Paid)  │
                      └─────────────────┘
                                 │
                      ┌─────────────────┐
                      │ Structured      │
                      │ Expert Answer   │
                      │• Direct Answer  │
                      │• Explanation    │
                      │• Key Findings   │
                      │• Confidence     │
                      └─────────────────┘
```

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Rag
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables:**
   ```bash
   # Copy the example environment file
   cp env.example .env
   
   # Edit .env and add your API key
   # For FREE usage (recommended):
   GEMINI_API_KEY=your_gemini_api_key_here
   LLM_PROVIDER=gemini
   
   # OR for Groq (paid):
   GROQ_API_KEY=your_groq_api_key_here
   LLM_PROVIDER=groq
   ```

4. **Get your API key:**

   **🆓 For FREE Gemini (Recommended):**
   - Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
   - Sign in with your Google account
   - Click "Create API Key" and copy it
   - Add to your `.env` file: `GEMINI_API_KEY=your_key_here`

   **💰 For Groq (Paid but Fast):**
   - Visit [Groq Console](https://console.groq.com/keys)
   - Create an account and generate an API key
   - Add to your `.env` file: `GROQ_API_KEY=your_key_here`

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🚀 Quick Start

### 1. Add Your Documents

**Two ways to add documents:**

**📄 Text Files** - Place in `data/publications/`:
```
data/publications/
├── research_paper_1.txt
├── ml_fundamentals.txt
└── your_research.txt
```

**📊 JSON Publications** - Place in `data/`:
```
data/
└── project_1_publications.json   # Array of publication objects
```

**JSON Format Example:**
```json
[
  {
    "id": "pub1",
    "title": "How to Add Memory to RAG Applications",
    "publication_description": "Content here...",
    "username": "author_name",
    "license": "mit"
  }
]
```

### 2. Start the System
```bash
# Interactive chat mode (recommended)
python main.py --chat

# Load documents and start chat
python main.py --load-docs --chat

# Single question mode
python main.py --query "What are effective techniques for handling class imbalance?"

# Show system statistics
python main.py --stats
```

### 3. Enhanced Sample Interaction
```
🤔 You: hii
👋 Detected greeting - responding directly

🤖 Assistant: Hello! I'm your research assistant, here to help you with research questions and technical inquiries. What would you like to explore today?

📊 Confidence: high | Sources: 0

🤔 You: My RAG bot can't remember previous conversations. How do I fix this?
🔍 Searching for: 'My RAG bot can't remember previous conversations. How do I fix this?'

🤖 Answer: **Direct Answer**
To add memory to RAG applications and AI agents, you can create a database to store user questions, answers, and chat IDs, and implement a function that retrieves past questions to provide context for new questions.

**Detailed Explanation**
Memory is essential for RAG applications and AI agents to make inferences from previous questions and provide relevant answers. By storing user questions, answers, and chat IDs in a database, you can enable the AI agent to recall previous conversations and use that information to inform its responses. The function that retrieves past questions can be used to combine the system prompt with the past questions and the new question, allowing the AI agent to generate a standalone question with sufficient context.

**Key Findings**

* **Methodology**: Store user questions, answers, and chat IDs in a database and implement a function to retrieve past questions.
* **Effectiveness**: Enables AI agents to make inferences from previous questions and provide relevant answers.
* **Applications**: Particularly effective in chatbots, virtual assistants, and other conversational AI systems.

**Confidence Assessment**
High - The research provides clear methodology and empirical evidence for adding memory to RAG applications and AI agents.

**Limitations & Gaps**
The provided research doesn't cover the optimal database schema or data storage solutions for large-scale applications.

**Tone & Style**
Authoritative yet approachable, evidence-based and objective, clear and well-structured, practical and actionable where applicable.

**Example Output Structure**
```
## Direct Answer
To add memory to RAG applications and AI agents, you can create a database to store user questions, answers, and chat IDs, and implement a function that retrieves past questions to provide context for new questions.

## Detailed Explanation
Memory is essential for RAG applications and AI agents to make inferences from previous questions and provide relevant answers. By storing user questions, answers, and chat IDs in a database, you can enable the AI agent to recall previous conversations and use that information to inform its responses.

## Key Findings
* **Methodology**: Store user questions, answers, and chat IDs in a database and implement a function to retrieve past questions.
* **Effectiveness**: Enables AI agents to make inferences from previous questions and provide relevant answers.
* **Applications**: Particularly effective in chatbots, virtual assistants, and other conversational AI systems.

## Confidence Assessment
High - The research provides clear methodology and empirical evidence for adding memory to RAG applications and AI agents.

## Limitations & Gaps
The provided research doesn't cover the optimal database schema or data storage solutions for large-scale applications.
```

**Systematic Approach**

1. **Self-Ask Analysis**: What specific information is the user seeking? What key concepts from the research context are relevant? Are there any gaps in the provided information? What sub-questions need to be addressed?
2. **Chain of Thought Processing**: Break down the question into logical components, connect relevant research findings to each component, identify relationships between different pieces of evidence, and synthesize findings into a coherent understanding.
3. **React Reasoning**: THINK: What does the research evidence suggest? ACT: Apply findings to answer the specific question. OBSERVE: Are there contradictions or supporting evidence? REFLECT: Is the answer complete and well-supported?

By following this systematic approach, we can generate insights that help researchers, practitioners, and students understand complex ML concepts and apply them effectively in their work.

📊 Confidence: low
📚 Sources used: 5

📖 Source documents:
  1. How to Add Memory to RAG Applications and AI Agents (similarity: 0.507)
  2. How to Add Memory to RAG Applications and AI Agents (similarity: 0.500)
  3. How to Add Memory to RAG Applications and AI Agents (similarity: 0.422)
```

## 🛠️ Enhanced Configuration

The system is fully configurable via environment variables in your `.env` file:

```bash
# 🔑 LLM Configuration (Choose one)
# FREE Option (Recommended):
GEMINI_API_KEY=your_gemini_api_key_here
LLM_PROVIDER=gemini
LLM_MODEL=gemini-1.5-flash

# Paid Option (Fast but costs money):
GROQ_API_KEY=your_groq_api_key_here  
LLM_PROVIDER=groq
LLM_MODEL=mixtral-8x7b-32768

# 🔧 System Settings (Optional - All have sensible defaults)
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
EMBEDDING_DEVICE=auto
EMBEDDING_DIMENSIONS=768
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVAL_TOP_K=5
SIMILARITY_THRESHOLD=0.3
LLM_TEMPERATURE=0.1
CHROMADB_PATH=./research_db
COLLECTION_NAME=ml_publications
DOCUMENTS_PATH=./data/publications
JSON_DOCUMENTS_PATH=./data
LOG_LEVEL=INFO
```

### 🎛️ Configuration Features:

- **🆓 FREE Gemini Support**: Use Google's Gemini-1.5-Flash completely free
- **🔄 Multi-Provider**: Switch between Gemini and Groq with one variable
- **⚙️ Environment-Based**: No hard-coded values - everything configurable
- **🔧 Sensible Defaults**: Works out of the box with minimal configuration
- **🎯 Production Ready**: Full control over all system parameters

All configuration is loaded from environment variables with fallback defaults defined in `src/config.py`.

### 🧠 Advanced Prompting Features

The system uses a sophisticated **Dr. Research** persona with:

- **Self-Ask Analysis**: Breaks down what information is being sought
- **Chain of Thought**: Systematic logical progression through evidence
- **ReAct Reasoning**: Think → Act → Observe → Reflect cycles
- **Structured Output**: Consistent professional format every time

### 👋 Smart Conversation Handling

**NEW Feature**: The system intelligently detects conversation types:

**Greetings & Casual Chat:**
- Detects: `hi`, `hello`, `thanks`, `how are you`, etc.
- Response: Direct, friendly chat without database search
- Speed: Instant responses, no wasted API calls

**Research Questions:**
- Detects: Technical questions, research queries
- Response: Full RAG pipeline with document retrieval
- Quality: Comprehensive answers with sources

This makes the system much more natural and efficient!

## 📖 Usage Examples

### Command Line Options
```bash
# Interactive chat with memory
python main.py --chat

# Reset database and load both .txt and .json files
python main.py --reset-db --load-docs --stats

# Single query examples (natural questions)
python main.py --query "My RAG bot can't remember previous conversations. How do I fix this?"
python main.py --query "Is it worth training my own model or should I just use a pre-trained one?"
python main.py --query "My GitHub looks messy. How do I make it more professional?"

# Check system statistics
python main.py --stats
```

### 🧪 Test Questions

Based on your JSON publications data, try these natural questions:

**🧠 RAG & Memory:**
- "My RAG bot can't remember previous conversations. How do I fix this?"
- "Why does my chatbot give weird answers when I ask follow-up questions?"

**👁️ Computer Vision:**
- "I'm trying to detect objects in images. Should I use YOLO or something else?"
- "My image model keeps identifying sunglasses instead of dogs. What's wrong?"

**📚 Best Practices:**
- "My GitHub looks messy. How do I make it more professional?"
- "Will having better documented code actually help my career?"

**📊 Performance:**
- "Which algorithm works best for time series classification?"
- "Why is my time series model performing so poorly?"

### Python API
```python
from src.rag_system import RAGSystem

# Initialize system
rag = RAGSystem(groq_api_key="your_key")

# Ask a question
response = rag.ask("What are the best practices for model evaluation?")
print(response["answer"])

# Search without LLM
results = rag.search("machine learning metrics", top_k=3)
for result in results:
    print(f"Title: {result['metadata']['title']}")
    print(f"Similarity: {result['similarity']}")

# Add a new document
rag.add_document(
    content="Your research content here...",
    title="New Research Paper",
    metadata={"author": "You", "year": 2024}
)
```

## 🎯 Chat Commands

In interactive chat mode, you can use special commands:

- `help` - Show available commands
- `search <query>` - Search documents without LLM generation
- `stats` - Display system statistics  
- `quit` / `exit` / `bye` - End the session

## 📁 Project File Structure

```
Rag/
├── 📄 main.py                     # Main application entry point
├── 📄 requirements.txt            # Python dependencies
├── 📄 .env.example               # Environment template (copy to .env)
├── 📄 .env                       # Your environment variables (create this)
├── 📄 .gitignore                 # Git ignore file
├── 📄 README.md                  # This file
│
├── 📁 src/                       # Core application modules
│   ├── 📄 __init__.py           # Package initialization
│   ├── 📄 config.py             # Configuration management
│   ├── 📄 rag_system.py         # Main RAG orchestrator
│   ├── 📄 database.py           # ChromaDB vector database
│   ├── 📄 embeddings.py         # Standard HuggingFace embeddings
│   ├── 📄 embeddings_hybrid.py  # Hybrid 768→1536 dimension embeddings
│   ├── 📄 embeddings_free.py    # Free HuggingFace API embeddings
│   ├── 📄 document_loader.py    # Document processing & chunking
│   └── 📄 retriever.py          # Semantic search & retrieval
│
├── 📁 data/                     # Document storage
│   ├── 📄 *.json                # Publication databases (auto-detected)
│   └── 📁 publications/         # Text documents (.txt files)
│       └── 📄 *.txt             # Research papers, documentation
│
└── 📁 research_db/              # ChromaDB vector database (auto-created)
    ├── 📄 chroma.sqlite3        # Database file
    └── 📁 [collections]/        # Vector embeddings storage
```

### 🔑 Key Files Explained:

- **`main.py`**: Entry point with CLI interface and chat mode
- **`src/rag_system.py`**: Core orchestrator with greeting detection and LLM integration
- **`src/config.py`**: Environment-based configuration (no hard-coded values)
- **`src/embeddings_hybrid.py`**: Advanced embedding system with dimension expansion
- **`src/database.py`**: ChromaDB integration for vector storage
- **`data/`**: Your documents go here (`.txt` in publications/, `.json` in root)
- **`.env`**: Your API keys and configuration (create from `env.example`)

## 📊 System Components

### 🗄️ Vector Database (`database.py`)
- ChromaDB for persistent vector storage
- Cosine similarity for semantic search
- Automatic indexing and retrieval

### 🧠 Embeddings (`embeddings.py`)
- HuggingFace sentence transformers
- Automatic device detection (CUDA/MPS/CPU)
- Batch processing for efficiency

### 📄 Document Processing (`document_loader.py`)
- Intelligent text chunking with overlap
- Metadata preservation and enhancement
- Support for multiple file formats

### 🎯 Retrieval (`retriever.py`)
- Semantic similarity search
- Configurable similarity thresholds
- Result ranking and explanation

### 🤖 RAG System (`rag_system.py`)
- Complete system orchestration
- LLM integration with Groq
- Context building and answer generation

## 🔧 Advanced Features

### 📊 Dual-Format Document Support

**Automatic Detection**: The system automatically processes both formats:

```python
# System automatically finds and processes:
# ./data/publications/*.txt        → Research papers, documentation
# ./data/*.json                   → Publication databases, structured content
```

**JSON Publication Format**:
```python
{
  "id": "unique_id",
  "title": "Publication Title",
  "publication_description": "Full content...",
  "username": "author_name", 
  "license": "mit"
}
```

**Extracted Fields**: `title`, `publication_description`, `username`, `license`

### Custom Embedding Models
```python
# Use a different embedding model
from src.embeddings import EmbeddingManager

embeddings = EmbeddingManager(
    model_name="sentence-transformers/all-mpnet-base-v2"  # Current default
)
```

### Search with Filters
```python
# Search with metadata filters
results = rag.search(
    "machine learning", 
    filter_dict={"author": "specific_author"}
)
```

### Batch Document Processing
```python
# Process multiple documents at once
documents = [
    {"content": "Doc 1 content", "title": "Paper 1"},
    {"content": "Doc 2 content", "title": "Paper 2"}
]

for doc in documents:
    rag.add_document(doc["content"], doc["title"])
```

## 🐛 Troubleshooting

### Common Issues

**1. "No Groq API key found"**
- Ensure you've created a `.env` file with `GROQ_API_KEY=your_key`
- Copy from template: `cp env.example .env`
- Or pass the key directly: `python main.py --api-key your_key`

**2. "No documents found"**
- Check that `.txt` files are in `data/publications/` directory
- Verify `.json` files are in `data/` directory  
- Ensure file encoding is UTF-8
- JSON files must be valid JSON arrays or objects
- Use `python main.py --load-docs --stats` to see what was loaded

**3. "CUDA out of memory"**
- Set `EMBEDDING_DEVICE=cpu` in config
- Reduce batch size for embedding generation
- Use a smaller embedding model

**4. "ChromaDB permission errors"**
- Check write permissions in current directory
- Specify custom database path in config

**5. "Duplicate documents being loaded"**
- Use `--reset-db` flag to clean start if needed
- The system handles duplicates automatically

**6. "Low similarity scores with JSON data"**
- Ensure JSON has `publication_description` field with substantial content
- Try lowering `SIMILARITY_THRESHOLD` to 0.2 or 0.3
- The new `all-mpnet-base-v2` model should provide better semantic understanding

### Performance Tips

- **Use GPU**: Set `EMBEDDING_DEVICE=cuda` if available
- **Optimize chunk size**: Adjust `CHUNK_SIZE` based on your documents
- **Tune similarity threshold**: 0.3 works well with all-mpnet-base-v2 model
- **Use appropriate top_k**: Higher values provide more context but slower response
- **JSON Performance**: Large JSON files are processed efficiently in batches
- **Mixed Content**: Combine .txt and .json files for comprehensive knowledge base

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License. See LICENSE file for details.

## 🙏 Acknowledgments

- **LangChain** for the excellent RAG framework
- **ChromaDB** for efficient vector storage
- **HuggingFace** for state-of-the-art embeddings
- **Groq** for fast LLM inference

## 📞 Support

For questions, issues, or contributions:

1. Check the [Issues](https://github.com/Nagavamshi10/RAG-Research-Assistant/issues) page
2. Create a new issue with detailed description
3. Include system information and error messages
4. Provide minimal reproduction steps

---

**Happy researching! 🚀📚**
