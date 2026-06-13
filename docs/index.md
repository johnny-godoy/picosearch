# PicoSearch

A fast, memory-efficient semantic search engine that combines the speed and precision of BM25 with the contextual understanding of modern keyword extraction.

## 🚀 Why PicoSearch?

Keyword search engines are very fast, accurate and efficient, but struggle to understand semantic meaning. This is usually solved by using vector embeddings and similarity search, but these approaches can often slow down search performance and not improve accuracy as much as expected. PicoSearch uses semantic keyword extraction to enhance traditional BM25 search, providing a middle ground that's both fast and context-aware.

!!! note
    This is primarily a minimalistic demonstration. You can use it as a demo for a fast semantic search, but it requires more accuracy testing for production use.

### Key Benefits

- **⚡ Fast**: Significantly faster than vector-based semantic search
- **🧠 Memory Efficient**: Minimal memory footprint compared to embedding-based approaches
- **🔄 Flexible**: Less strict than traditional keyword matching

## 🧪 PicoSearch's Approach

PicoSearch demonstrates a simple hybrid method using **keyword extraction** combined with **BM25 retrieval**:

1. **Keyword Extraction**: Uses KeyBERT to identify semantically relevant keywords from documents
2. **Semantic Understanding**: Leverages transformer models for basic context-aware keyword selection
3. **BM25 Retrieval**: Uses the proven BM25 algorithm for fast retrieval
4. **Vocabulary Learning**: Builds a vocabulary from your corpus to improve keyword candidate selection

!!! warning "Limitations"
    The semantic understanding is basic compared to full vector search systems. Results may not capture complex semantic relationships as effectively as dedicated semantic search engines.

```mermaid
flowchart LR
    A[Document] --> B[Chunking]
    B --> C[Keyword Extraction]
    C --> D[BM25 Index]
    
    E[Query] --> F[Keyword Extraction]
    F --> G[BM25 Retrieval]
    G --> H[Ranked Results]
```

## 🛠 Installation

=== "uv (Recommended)"

    ```bash
    uv add picosearch
    ```

=== "pip"

    ```bash
    pip install picosearch
    ```

## 📖 Quick Start

```python
from picosearch import PicoSearch

# Initialize the search engine
search_engine = PicoSearch(
    model="sentence-transformers/all-MiniLM-L6-v2",
    chunk_size=512,
    language="english"
)

# Ingest your documents
documents = [
    "Machine learning algorithms are transforming artificial intelligence research.",
    "Python programming is essential for data science and AI development.",
    "Natural language processing enables computers to understand human language.",
    "Deep learning neural networks can recognize patterns in complex data."
]

search_engine.ingest(documents)

# Perform a search
results = search_engine.search("AI and programming", top_k=3)

for result in results:
    print(f"Score: {result.score:.3f}")
    print(f"Text: {result.text}")
    print("---")
```

## 🔧 Features

- **Incremental Ingestion**: Add documents on-the-fly without rebuilding the index
- **Batch Processing**: Efficiently handle multiple queries simultaneously
- **Configurable Models**: Use any sentence transformer model for keyword extraction
- **Multiple Languages**: Support for various languages through stop word configuration
- **Verbose Logging**: Detailed logging for debugging and optimization

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 🙏 Acknowledgments

- **BM25S**: For the efficient BM25 implementation
- **KeyBERT**: For intelligent keyword extraction
- **SemChunk**: For fast text chunking