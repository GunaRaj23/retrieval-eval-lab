# Offline retrieval benchmark

16 queries; 15 documents.

| Ranker | Slice | N | Recall@3 | MRR@3 | nDCG@3 |
| --- | --- | ---: | ---: | ---: | ---: |
| tfidf | All | 16 | 0.812 | 0.781 | 0.779 |
| tfidf | keyword | 4 | 1.000 | 1.000 | 1.000 |
| tfidf | multi-document | 4 | 1.000 | 1.000 | 0.958 |
| tfidf | near-neighbor | 4 | 1.000 | 0.875 | 0.908 |
| tfidf | paraphrase | 4 | 0.250 | 0.250 | 0.250 |
| bm25 | All | 16 | 0.812 | 0.781 | 0.779 |
| bm25 | keyword | 4 | 1.000 | 1.000 | 1.000 |
| bm25 | multi-document | 4 | 1.000 | 1.000 | 0.958 |
| bm25 | near-neighbor | 4 | 1.000 | 0.875 | 0.908 |
| bm25 | paraphrase | 4 | 0.250 | 0.250 | 0.250 |

## Positive judgments missing from top-k

- **tfidf / q05**: aurora-renewals
- **tfidf / q06**: access
- **tfidf / q08**: membership
- **bm25 / q05**: aurora-renewals
- **bm25 / q06**: access
- **bm25 / q08**: membership

## Input fingerprints (SHA-256)

- corpus: `99df547facae76a29ec897e678e5b8ad7ac16fa6020ca00aa42303c579dcdee3`
- queries: `bed8f56b7c46d962d91efc4cf2fe1ccbcd8635c170e9a0a9a8ac5b5dca1aac87`
