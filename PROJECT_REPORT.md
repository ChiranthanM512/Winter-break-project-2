# Mini Search Engine — Project Report

## 1. Title
Mini Search Engine: Comparison of Keyword Matching and TF-IDF Ranking

## 2. Aim
To design and implement a small search engine that retrieves relevant text documents using an inverted index and compares simple keyword matching with TF-IDF ranking.

## 3. Objectives
- Build an inverted index using a hash map.
- Search a corpus containing more than 100 text documents.
- Implement a simple keyword-based ranking method.
- Implement TF-IDF ranking with cosine similarity.
- Measure and compare query execution time.

## 4. Problem Statement
Searching every document from beginning to end for each query is inefficient as the document collection grows. A search engine needs an index that quickly identifies documents containing query terms and a ranking method that orders the most useful results first.

## 5. Tools and Technologies
- Language: Python 3
- Data structure: dictionary (hash map), set, and Counter
- Libraries: Python standard library only
- Dataset: 120 original educational text documents included with the project

## 6. System Design
The system loads documents, preprocesses their text, creates an inverted index, accepts a query, retrieves matching documents, ranks them using two methods, and displays the results with query-time measurements.

## 7. Algorithms

### 7.1 Inverted Index
For every document, each unique token is added to a dictionary entry. The dictionary key is the token and its value is a set of document IDs containing that token.

### 7.2 Simple Keyword Matching
For every query term, the program looks up its posting list and adds the term's raw frequency to each matching document's score. Documents are sorted by descending score.

### 7.3 TF-IDF
Term frequency is calculated as `1 + ln(count)`. Inverse document frequency is calculated using smoothed IDF: `ln((1 + N)/(1 + df)) + 1`, where N is the number of documents and df is the number of documents containing the term. The document and query weights are compared using cosine similarity.

## 8. Complexity Discussion
Let D be the number of documents, V the total number of token occurrences, U the number of unique terms, and P the total number of postings.
- Building the index takes approximately O(V) expected time with hash-map operations.
- Looking up a query term in the hash map is O(1) expected time, excluding the cost of visiting its posting list.
- Candidate retrieval visits the postings for the query terms.
- Sorting R matching documents costs O(R log R).
- TF-IDF adds weight calculations and vector normalization for candidate documents.
These are expected/approximate bounds; actual performance depends on corpus size, query terms, and hardware.

## 9. Testing
Use the queries listed in README.md. Run `python benchmark.py` to test ten queries 30 times per method. The program exports mean, minimum, and maximum query time to `data/benchmark_results.csv`.

## 10. Results and Discussion
The benchmark output should be used to fill this section after running the project on the target computer. Do not assume one ranking method is always faster: keyword matching performs less scoring work, while TF-IDF performs additional weighting and normalization. TF-IDF can improve ranking quality because common terms across many documents receive less importance than more discriminative terms.

## 11. Conclusion
The project demonstrates how an inverted index makes document retrieval more efficient than scanning the full corpus for every query. It also shows the difference between frequency-based keyword ranking and TF-IDF ranking. The benchmark provides measured query-time evidence for the tested corpus and computer.

## 12. Future Enhancements
- Add a graphical user interface.
- Import a larger Wikipedia or news corpus.
- Add phrase search and Boolean operators.
- Add stemming and improved language processing.
- Evaluate ranking quality using precision@k and recall.
