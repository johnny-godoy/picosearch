# Getting Started

This guide will help you get started with PicoSearch and understand its core concepts.

## Installation

First, install PicoSearch using uv (recommended) or pip:

=== "uv"

    ```bash
    uv add picosearch
    ```

=== "pip"

    ```bash
    pip install picosearch
    ```

## Basic Usage

### 1. Initialize PicoSearch

```python
from picosearch import PicoSearch

# Create a search engine instance
search_engine = PicoSearch(
    model="sentence-transformers/all-MiniLM-L6-v2",  # Embedding model
    chunk_size=512,                                  # Max tokens per chunk
    language="english",                              # Language for stop words
    verbose=False                                    # Enable debug logging
)
```

### 2. Ingest Documents

You can add documents one at a time or in batches:

```python
# Single document
search_engine.ingest("This is a single document about machine learning.")

# Multiple documents
documents = [
    "Artificial intelligence is revolutionizing technology.",
    "Machine learning algorithms learn from data patterns.",
    "Natural language processing helps computers understand text.",
    "Deep learning uses neural networks for complex tasks."
]

search_engine.ingest(documents)
```

### 3. Search Documents

Perform searches and get ranked results:

```python
# Basic search
results = search_engine.search("machine learning AI", top_k=3)

# Process results
for i, result in enumerate(results):
    print(f"Result {i+1}:")
    print(f"  Score: {result.score:.3f}")
    print(f"  Text: {result.text}")
    print()
```

## Configuration Options

### Model Selection

PicoSearch uses sentence transformer models for keyword extraction. You can use any model from the Hugging Face Hub:

```python
# Fast, smaller model (default)
search_engine = PicoSearch(model="sentence-transformers/all-MiniLM-L6-v2")

# More accurate, larger model
search_engine = PicoSearch(model="sentence-transformers/all-mpnet-base-v2")

# Multilingual model
search_engine = PicoSearch(model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
```

### Chunk Size

Control how documents are split into chunks:

```python
# Smaller chunks (more precise matching)
search_engine = PicoSearch(chunk_size=256)

# Larger chunks (more context)
search_engine = PicoSearch(chunk_size=1024)
```

### Language Support

Configure stop words for different languages:

```python
search_engine = PicoSearch(language="spanish")
search_engine = PicoSearch(language="french")
search_engine = PicoSearch(language="german")
```

### Verbose Logging

Enable detailed logging for debugging:

```python
search_engine = PicoSearch(verbose=True)
```

## Advanced Features

### Incremental Updates

Add new documents without rebuilding the entire index:

```python
# Initial ingestion
search_engine.ingest(initial_documents)

# Later, add more documents
search_engine.ingest(new_documents)

# The search index is automatically updated
results = search_engine.search("your query")
```

### Batch Searching

Process multiple queries efficiently:

```python
queries = [
    "machine learning algorithms",
    "natural language processing",
    "deep learning networks"
]

# Search all queries
all_results = []
for query in queries:
    results = search_engine.search(query, top_k=5)
    all_results.append(results)
```

### Corpus Information

Get information about your corpus:

```python
# Check corpus size
print(f"Documents in corpus: {search_engine.corpus_size}")

# Access keyword vocabulary (after ingestion)
print(f"Vocabulary size: {len(search_engine.keyword_vocabulary)}")
print(f"Sample keywords: {search_engine.keyword_vocabulary[:10]}")
```

## Best Practices

### Document Preparation

1. **Clean your text**: Remove excessive whitespace and formatting
2. **Consistent format**: Keep documents in a similar structure
3. **Appropriate length**: Neither too short (< 50 words) nor too long (> 2000 words)

```python
# Good document preparation
documents = [
    "Clean, well-formatted text about topic A with sufficient detail.",
    "Another well-structured document covering topic B comprehensively.",
    "Consistent formatting helps the search engine work effectively."
]
```

### Query Optimization

1. **Use descriptive terms**: Include key concepts and synonyms
2. **Avoid stop words**: Focus on meaningful words
3. **Context matters**: Include related terms for better matching

```python
# Good queries
results = search_engine.search("machine learning algorithms neural networks")
results = search_engine.search("natural language processing text analysis")

# Less effective queries
results = search_engine.search("ML")  # Too short/ambiguous
results = search_engine.search("the quick brown fox")  # Irrelevant to corpus
```

### Performance Tips

1. **Choose appropriate chunk size**: Balance between precision and context
2. **Select efficient models**: Smaller models are faster but less accurate
3. **Batch operations**: Ingest multiple documents at once when possible

## Troubleshooting

### Common Issues

**No results returned**:
- Check if documents are properly ingested
- Verify query relevance to corpus
- Try broader search terms

**Poor search quality**:
- Experiment with different models
- Adjust chunk size
- Ensure documents have sufficient content

**Memory issues**:
- Use smaller models
- Reduce chunk size
- Process documents in smaller batches

### Debug Mode

Enable verbose logging to diagnose issues:

```python
search_engine = PicoSearch(verbose=True)
# Now you'll see detailed logs about keyword extraction and retrieval
```