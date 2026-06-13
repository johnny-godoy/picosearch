# Examples

Practical examples showing how to use PicoSearch in different scenarios.

## Basic Example

Here's a simple example to get you started:

```python
from picosearch import PicoSearch

# Initialize
search_engine = PicoSearch()

# Add some documents
documents = [
    "Python is a popular programming language for data science.",
    "Machine learning algorithms can predict patterns in data.",
    "Natural language processing helps computers understand text.",
    "Deep learning uses neural networks for complex tasks."
]

search_engine.ingest(documents)

# Search
results = search_engine.search("programming data science", top_k=2)

for result in results:
    print(f"Score: {result.score:.3f}")
    print(f"Text: {result.text}")
    print()
```

## Scientific Paper Search

Search through academic papers or abstracts:

```python
from picosearch import PicoSearch

# Use a model optimized for scientific text
search_engine = PicoSearch(
    model="sentence-transformers/allenai-specter",
    chunk_size=768,  # Larger chunks for academic content
    verbose=True
)

papers = [
    """
    Abstract: We present a novel approach to neural machine translation
    that uses attention mechanisms to improve translation quality.
    Our experiments show significant improvements over baseline models.
    """,
    """
    Abstract: This paper introduces a new method for sentiment analysis
    using transformer-based models. We achieve state-of-the-art results
    on multiple benchmark datasets.
    """,
    """
    Abstract: We propose a framework for few-shot learning in computer vision
    that leverages meta-learning techniques. Our approach generalizes well
    to unseen classes with minimal training data.
    """,
]

search_engine.ingest(papers)

# Search for papers about attention mechanisms
results = search_engine.search("attention mechanisms neural networks", top_k=2)

for i, result in enumerate(results, 1):
    print(f"Paper {i} (Score: {result.score:.3f}):")
    print(result.text.strip())
    print("-" * 50)
```

## Document Q&A System

Create a simple question-answering system over documents:

```python
from picosearch import PicoSearch

# Initialize for Q&A
qa_engine = PicoSearch(
    model="sentence-transformers/all-mpnet-base-v2",
    chunk_size=256,  # Smaller chunks for precise answers
    language="english"
)

# Company documentation
docs = [
    """
    Our company offers flexible work arrangements including remote work,
    hybrid schedules, and flexible hours. Employees can work from home
    up to 3 days per week with manager approval.
    """,
    """
    Health benefits include comprehensive medical insurance, dental coverage,
    vision care, and mental health support. All full-time employees are
    eligible after 30 days of employment.
    """,
    """
    The vacation policy provides 15 days of PTO for new employees,
    increasing to 20 days after 2 years and 25 days after 5 years.
    Sick leave is separate with 10 days per year.
    """,
    """
    Professional development budget is $2000 per employee annually.
    This can be used for conferences, courses, certifications, or books.
    Approval is required from your manager.
    """
]

qa_engine.ingest(docs)

# Ask questions
questions = [
    "What are the remote work options?",
    "When do health benefits start?",
    "How many vacation days do new employees get?",
    "What is the professional development budget?"
]

for question in questions:
    print(f"Q: {question}")
    results = qa_engine.search(question, top_k=1)
    if results:
        print(f"A: {results[0].text.strip()}")
    print()
```

## Multi-language Search

Handle documents in different languages:

```python
from picosearch import PicoSearch

# Spanish documents
spanish_engine = PicoSearch(
    model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    language="spanish"
)

spanish_docs = [
    "La inteligencia artificial está transformando la medicina moderna.",
    "Los algoritmos de aprendizaje automático pueden detectar patrones complejos.",
    "El procesamiento de lenguaje natural ayuda a analizar textos médicos.",
]

spanish_engine.ingest(spanish_docs)
results = spanish_engine.search("medicina inteligencia artificial", top_k=2)

print("Spanish Results:")
for result in results:
    print(f"Score: {result.score:.3f} - {result.text}")
print()

# French documents
french_engine = PicoSearch(
    model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    language="french"
)

french_docs = [
    "L'intelligence artificielle révolutionne la recherche scientifique.",
    "Les réseaux de neurones profonds excellent dans la reconnaissance d'images.",
    "Le traitement du langage naturel permet l'analyse de textes complexes.",
]

french_engine.ingest(french_docs)
results = french_engine.search("intelligence artificielle recherche", top_k=2)

print("French Results:")
for result in results:
    print(f"Score: {result.score:.3f} - {result.text}")
```

## Incremental Document Processing

Add documents progressively without rebuilding the index:

```python
from picosearch import PicoSearch
import time

search_engine = PicoSearch(verbose=True)

# Initial batch
initial_docs = [
    "Introduction to machine learning and its applications.",
    "Supervised learning algorithms for classification tasks.",
]

search_engine.ingest(initial_docs)
print(f"Initial corpus size: {search_engine.corpus_size}")

# Simulate real-time document addition
new_docs = [
    "Unsupervised learning techniques for clustering data.",
    "Reinforcement learning for game playing and robotics.",
    "Deep learning architectures for computer vision.",
]

for i, doc in enumerate(new_docs):
    time.sleep(1)  # Simulate processing delay
    search_engine.ingest(doc)
    print(f"Added document {i+1}, corpus size: {search_engine.corpus_size}")

# Search across all documents
results = search_engine.search("learning algorithms", top_k=3)
print(f"\nFound {len(results)} results:")
for result in results:
    print(f"- {result.text[:50]}...")
```

## Custom Result Processing

Process and format search results in different ways:

```python
from picosearch import PicoSearch
from typing import NamedTuple

class FormattedResult(NamedTuple):
    rank: int
    relevance: str
    snippet: str
    full_text: str

def format_results(results, max_snippet_length=100):
    """Format search results with custom formatting."""
    formatted = []
    
    for i, result in enumerate(results, 1):
        # Determine relevance level
        if result.score > 0.8:
            relevance = "High"
        elif result.score > 0.5:
            relevance = "Medium"
        else:
            relevance = "Low"
        
        # Create snippet
        text = result.text
        snippet = text[:max_snippet_length] + "..." if len(text) > max_snippet_length else text
        
        formatted.append(FormattedResult(
            rank=i,
            relevance=relevance,
            snippet=snippet,
            full_text=text
        ))
    
    return formatted

# Usage
search_engine = PicoSearch()
docs = [
    "Artificial intelligence systems are becoming increasingly sophisticated.",
    "Machine learning models require large amounts of training data.",
    "Neural networks can learn complex patterns from examples.",
    "Deep learning has revolutionized computer vision and NLP tasks.",
]

search_engine.ingest(docs)
results = search_engine.search("AI machine learning", top_k=3)

formatted_results = format_results(results)

print("Search Results:")
print("=" * 60)
for result in formatted_results:
    print(f"Rank: {result.rank}")
    print(f"Relevance: {result.relevance}")
    print(f"Snippet: {result.snippet}")
    print("-" * 40)
```

## Performance Monitoring

Monitor search performance and corpus statistics:

```python
from picosearch import PicoSearch
import time
from datetime import datetime

class SearchMonitor:
    def __init__(self, search_engine):
        self.engine = search_engine
        self.search_times = []
        self.queries = []
    
    def search_with_timing(self, query, top_k=5):
        """Perform search and record timing."""
        start_time = time.time()
        results = self.engine.search(query, top_k=top_k)
        end_time = time.time()
        
        search_time = end_time - start_time
        self.search_times.append(search_time)
        self.queries.append(query)
        
        print(f"Query: '{query}'")
        print(f"Time: {search_time:.4f}s")
        print(f"Results: {len(results)}")
        print()
        
        return results
    
    def get_stats(self):
        """Get performance statistics."""
        if not self.search_times:
            return "No searches performed yet."
        
        avg_time = sum(self.search_times) / len(self.search_times)
        max_time = max(self.search_times)
        min_time = min(self.search_times)
        
        return {
            'total_searches': len(self.search_times),
            'avg_time': avg_time,
            'max_time': max_time,
            'min_time': min_time,
            'corpus_size': self.engine.corpus_size,
            'vocab_size': len(self.engine.keyword_vocabulary)
        }

# Usage
search_engine = PicoSearch()
monitor = SearchMonitor(search_engine)

# Ingest documents
large_corpus = [
    f"Document {i}: This is about topic {i % 10} with various content and information."
    for i in range(100)
]

print("Ingesting documents...")
start = time.time()
search_engine.ingest(large_corpus)
ingest_time = time.time() - start
print(f"Ingestion took {ingest_time:.2f}s for {len(large_corpus)} documents")
print()

# Perform monitored searches
queries = [
    "topic information",
    "document content",
    "various data",
    "specific information"
]

for query in queries:
    monitor.search_with_timing(query, top_k=3)

# Print statistics
stats = monitor.get_stats()
print("Performance Statistics:")
print("=" * 30)
for key, value in stats.items():
    if 'time' in key:
        print(f"{key}: {value:.4f}s")
    else:
        print(f"{key}: {value}")
```

## Integration with Data Sources

Example of integrating with different data sources:

```python
import json
import csv
from pathlib import Path
from picosearch import PicoSearch

def load_from_json(file_path):
    """Load documents from JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Assume JSON structure with 'documents' array
    return [item.get('text', str(item)) for item in data.get('documents', [])]

def load_from_csv(file_path, text_column='text'):
    """Load documents from CSV file."""
    documents = []
    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if text_column in row:
                documents.append(row[text_column])
    return documents

def load_from_text_files(directory_path):
    """Load documents from text files in a directory."""
    path = Path(directory_path)
    documents = []
    
    for file_path in path.glob('*.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            documents.append(f.read())
    
    return documents

# Usage example
search_engine = PicoSearch()

# Load from different sources
try:
    # json_docs = load_from_json('data/documents.json')
    # csv_docs = load_from_csv('data/articles.csv', text_column='content')
    # text_docs = load_from_text_files('data/texts/')
    
    # For demonstration, use sample data
    sample_docs = [
        "Sample document from JSON source with metadata and content.",
        "CSV row containing article text with structured information.",
        "Text file content loaded from directory with various topics.",
    ]
    
    search_engine.ingest(sample_docs)
    
    results = search_engine.search("document content information", top_k=2)
    
    print("Loaded and searchable documents:")
    for result in results:
        print(f"- Score: {result.score:.3f}")
        print(f"  Text: {result.text[:80]}...")
        print()
        
except Exception as e:
    print(f"Error loading data: {e}")
    print("Make sure your data files exist and have the correct format.")
```

These examples demonstrate the flexibility and power of PicoSearch across different use cases. Experiment with different models, chunk sizes, and configurations to find what works best for your specific application!