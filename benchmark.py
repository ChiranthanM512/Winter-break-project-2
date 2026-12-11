"""Run repeatable query-time experiments and save results as CSV."""
import csv
import statistics
import time
from search_engine import MiniSearchEngine

QUERIES = [
    "inverted index tf idf search engine",
    "machine learning neural networks",
    "data structures hash tables algorithms",
    "cybersecurity encryption network security",
    "climate change renewable energy",
    "space science planets satellites",
    "healthcare medical imaging diagnosis",
    "education online learning students",
    "computer networks TCP IP router",
    "business finance market customers",
]

def measure(fn, query, repeats=30):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(query, limit=10)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.mean(samples), min(samples), max(samples)

def main():
    engine = MiniSearchEngine()
    output = engine.documents_dir.parent / "benchmark_results.csv"
    rows = []
    for query in QUERIES:
        km, kmin, kmax = measure(engine.keyword_search, query)
        tm, tmin, tmax = measure(engine.tfidf_search, query)
        rows.append([query, f"{km:.6f}", f"{kmin:.6f}", f"{kmax:.6f}",
                     f"{tm:.6f}", f"{tmin:.6f}", f"{tmax:.6f}"])
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query","keyword_mean_ms","keyword_min_ms","keyword_max_ms",
                         "tfidf_mean_ms","tfidf_min_ms","tfidf_max_ms"])
        writer.writerows(rows)
    print(f"Documents tested: {len(engine.documents)}")
    print(f"Queries tested: {len(QUERIES)}; repetitions per method/query: 30")
    print(f"CSV saved to: {output}")
    print("\nQuery | Keyword mean (ms) | TF-IDF mean (ms)")
    for row in rows:
        print(f"{row[0]} | {row[1]} | {row[4]}")

if __name__ == "__main__":
    main()
