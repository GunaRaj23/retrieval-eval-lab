# Retrieval Eval Lab

A small, offline experiment for the retrieval stage of RAG. Compare BM25 and cosine TF-IDF on the same judged queries, see which slices fail, and add a regression gate before changing your retriever. No API key, model download, or Python dependency.

## Run it

From this repository with Python 3.10 or later:

```bash
python -m retrieval_eval benchmark
python -m retrieval_eval benchmark --k 3 --format json > report.json
python -m retrieval_eval search --k 2 "telescope hold photo ID"
python -m retrieval_eval benchmark --min-bm25-ndcg 0.77
python -m unittest discover -s tests -v
```

Use `py -3` instead of `python` on Windows if needed. The gate prints the report even when it fails; exit codes are 0 for success, 1 for score below threshold, 2 for bad inputs. The CLI hashes the exact fixture bytes; use those hashes and k when comparing runs.

## What the benchmark shows

| Ranker | Recall@3 | MRR@3 | nDCG@3 |
| --- | ---: | ---: | ---: |
| Cosine TF-IDF | 0.812 | 0.781 | 0.779 |
| BM25 | 0.812 | 0.781 | 0.779 |

Both rankers tie on this fixture. Both retrieve all positive judgments in the keyword slice, but miss three of the four paraphrase queries. For example, searching for the “step-free way in” fails to surface the document describing a ramp and automatic opener. Tuning BM25 alone won't give a bag-of-words model a synonym it cannot see. Test query expansion or semantic retrieval on separate held-out judgments before claiming an improvement.

See the [full report](examples/benchmark.md) for per-slice scores and missed documents. JSON also includes each ranking and its query text.

## How it works

```text
JSONL documents → shared postings index → BM25 / cosine TF-IDF
JSONL questions → rank each query → score against grades → report by slice
```

- **Rankers:** Unicode casefolded word/number tokens; document title and body concatenated; no stemming, synonyms, or stopword filtering. BM25 uses k1=1.2 and b=0.75. TF-IDF uses log-scaled term frequency and smoothed IDF. Ties break by document ID; zero-match documents aren't returned.
- **Metrics:** Recall@k is the share of positive judgments retrieved. MRR@k rewards the first positive hit. nDCG@k discounts lower-ranked results and gives stronger judgments more credit (gain = 2^grade − 1). Reports macro-average over queries; unjudged documents score zero.
- **Fixture:** 15 fictional support articles and 16 hand-labeled queries covering keyword lookup, paraphrases, hard negatives and multi-document questions. The `q08` subscription-freeze query labels the cancellation article as related (grade 1), not an answer. Hard negatives can still rank highly because neither implementation understands negation.
- **Limits:** This is a reproducible smoke test, not a leaderboard or an end-to-end RAG score. It doesn't evaluate generated answers, chunking performance, latency, unlabeled positives, or behavior on a production corpus.

## Run on your own data

Pass `--corpus path/to/docs.jsonl --queries path/to/queries.jsonl` to `benchmark`. Each UTF-8 line is one JSON object. IDs must be unique within a file. Use synthetic or appropriately authorized data.

```json
{"id":"doc-1","title":"Returns","text":"Use the north lobby locker after closing."}
```

```json
{"id":"q-1","text":"Which locker is open after closing?","slice":"keyword","grades":{"doc-1":3}}
```

Grade documents as 0 (not relevant), 1 (related), 2 (supporting) or 3 (direct answer). Each query needs at least one positive judgment. Keep evaluation queries separate from any tuning data and interpret small slices accordingly.
