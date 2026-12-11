"""
Mini Search Engine
A standard-library-only educational search engine:
- Inverted index implemented with Python dictionaries (hash maps)
- Simple keyword-match ranking
- TF-IDF ranking with cosine similarity
- Query-time benchmarking
"""
from pathlib import Path
from collections import defaultdict, Counter
import math
import re
import time

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "documents"

STOP_WORDS = {
    "a","an","and","are","as","at","be","by","for","from","in","is","it","of",
    "on","or","that","the","this","to","was","were","with","which","can","how",
    "what","when","where","why","about","into","their","they","these","those"
}

def tokenize(text):
    """Lowercase text and return alphabetic/numeric tokens, excluding stop words."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]

class MiniSearchEngine:
    def __init__(self, documents_dir=DOCS_DIR):
        self.documents_dir = Path(documents_dir)
        self.documents = {}
        self.tokens = {}
        self.inverted_index = defaultdict(set)
        self.term_frequencies = {}
        self.idf = {}
        self._load_documents()
        self._build_index()

    def _load_documents(self):
        for path in sorted(self.documents_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            self.documents[path.stem] = text
            self.tokens[path.stem] = tokenize(text)

    def _build_index(self):
        total_docs = len(self.documents)
        for doc_id, words in self.tokens.items():
            counts = Counter(words)
            self.term_frequencies[doc_id] = counts
            for term in counts:
                self.inverted_index[term].add(doc_id)

        # Smoothed IDF avoids division by zero and gives finite values.
        for term, posting_list in self.inverted_index.items():
            df = len(posting_list)
            self.idf[term] = math.log((1 + total_docs) / (1 + df)) + 1

    def keyword_search(self, query, limit=10):
        """Rank by raw number of query-term occurrences (simple baseline)."""
        start = time.perf_counter()
        query_terms = tokenize(query)
        scores = defaultdict(int)
        for term in query_terms:
            for doc_id in self.inverted_index.get(term, ()):
                scores[doc_id] += self.term_frequencies[doc_id][term]
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ranked, elapsed_ms

    def tfidf_search(self, query, limit=10):
        """Build a TF-IDF query vector and rank documents using cosine similarity."""
        start = time.perf_counter()
        query_terms = tokenize(query)
        q_counts = Counter(query_terms)
        q_weights = {t: (1 + math.log(count)) * self.idf.get(t, 0.0)
                     for t, count in q_counts.items() if t in self.idf}
        q_norm = math.sqrt(sum(v*v for v in q_weights.values()))
        scores = defaultdict(float)

        # Only visit documents in the postings for query terms.
        for term, q_weight in q_weights.items():
            for doc_id in self.inverted_index.get(term, ()):
                tf = self.term_frequencies[doc_id][term]
                d_weight = (1 + math.log(tf)) * self.idf[term]
                scores[doc_id] += d_weight * q_weight

        # Cosine normalization of each document vector.
        for doc_id in list(scores):
            d_norm_sq = 0.0
            for term, tf in self.term_frequencies[doc_id].items():
                weight = (1 + math.log(tf)) * self.idf[term]
                d_norm_sq += weight * weight
            d_norm = math.sqrt(d_norm_sq)
            scores[doc_id] = scores[doc_id] / (d_norm * q_norm) if d_norm and q_norm else 0.0

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ranked, elapsed_ms

    def search_details(self, query, limit=10):
        keyword, kt = self.keyword_search(query, limit)
        tfidf, tt = self.tfidf_search(query, limit)
        return keyword, kt, tfidf, tt

    def get_document(self, doc_id):
        return self.documents.get(doc_id, "")

def print_results(engine, results, method):
    print(f"\n{method}")
    if not results:
        print("No matching documents found.")
        return
    for rank, (doc_id, score) in enumerate(results, start=1):
        title = engine.get_document(doc_id).splitlines()[0]
        print(f"{rank:>2}. {title} [{doc_id}]  score={score:.4f}")

def main():
    engine = MiniSearchEngine()
    print("=" * 66)
    print("                 MINI SEARCH ENGINE")
    print("=" * 66)
    print(f"Documents loaded : {len(engine.documents)}")
    print(f"Unique terms     : {len(engine.inverted_index)}")
    print(f"Indexed terms    : {sum(len(v) for v in engine.inverted_index.values())}")
    print("\nEnter a search query, or type 'help' for examples and 'exit' to quit.")
    while True:
        query = input("\nSearch query > ").strip()
        if query.lower() in {"exit", "quit"}:
            print("Thank you for using Mini Search Engine.")
            break
        if query.lower() == "help":
            print("Examples: inverted index, machine learning, climate change, data structures")
            continue
        if not query:
            print("Please enter a non-empty query.")
            continue
        keyword, kt, tfidf, tt = engine.search_details(query)
        print_results(engine, keyword, "A) SIMPLE KEYWORD MATCH")
        print_results(engine, tfidf, "B) TF-IDF + COSINE SIMILARITY")
        print("\nQUERY-TIME ANALYSIS")
        print(f"Keyword matching : {kt:.4f} ms")
        print(f"TF-IDF ranking   : {tt:.4f} ms")
        if kt > 0:
            print(f"TF-IDF / keyword : {tt/kt:.2f}x")
        print("-" * 66)

if __name__ == "__main__":
    main()
