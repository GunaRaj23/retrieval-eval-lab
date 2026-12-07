"""Compare two lexical retrievers on judged queries, entirely offline."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log, log1p, log2, sqrt
from pathlib import Path
import re
from statistics import mean

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RANKERS = ("tfidf", "bm25")
MEASURES = ("recall", "mrr", "ndcg")


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


class Index:
    def __init__(self, docs):
        self.n = len(docs)
        self.titles = {doc["id"]: doc["title"] for doc in docs}
        self.postings = defaultdict(dict)
        self.lengths = {}
        for doc in docs:
            counts = Counter(tokens(doc["title"] + " " + doc["text"]))
            self.lengths[doc["id"]] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][doc["id"]] = count
        self.avg = mean(self.lengths.values()) or 1
        squares = Counter()
        for term, postings in self.postings.items():
            for ident, frequency in postings.items():
                squares[ident] += (self.idf(term) * (1 + log(frequency))) ** 2
        self.norms = {ident: sqrt(value) for ident, value in squares.items()}

    def idf(self, term):
        return 1 + log((1 + self.n) / (1 + len(self.postings.get(term, {}))))

    def rank(self, query, method, k):
        counts = Counter(tokens(query))
        scores = Counter()
        if method == "tfidf":
            weights = {t: self.idf(t) * (1 + log(tf)) for t, tf in counts.items()}
            norm = sqrt(sum(w * w for w in weights.values()))
            for term, weight in weights.items():
                for ident, tf in self.postings.get(term, {}).items():
                    scores[ident] += weight * self.idf(term) * (1 + log(tf)) / (norm * self.norms[ident])
        elif method == "bm25":
            k1, b = 1.2, 0.75
            for term in counts:
                postings = self.postings.get(term, {})
                df = len(postings)
                idf = log1p((self.n - df + 0.5) / (df + 0.5))
                for ident, tf in postings.items():
                    length_factor = 1 - b + b * self.lengths[ident] / self.avg
                    scores[ident] += idf * tf * (k1 + 1) / (tf + k1 * length_factor)
        else:
            raise ValueError("unknown ranker")
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def metrics(ranking, grades, k):
    observed, seen = [], set()
    for ident in ranking[:k]:
        observed.append(0 if ident in seen else grades.get(ident, 0))
        seen.add(ident)

    def dcg(values):
        return sum((2**value - 1) / log2(rank + 1) for rank, value in enumerate(values, 1))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    relevant = sum(grade > 0 for grade in grades.values())
    return {
        "recall": sum(grade > 0 for grade in observed) / relevant if relevant else 0.0,
        "mrr": next((1 / rank for rank, grade in enumerate(observed, 1) if grade > 0), 0.0),
        "ndcg": dcg(observed) / ideal if ideal else 0.0,
    }


def load(path, fields, doc_ids=None):
    raw = path.read_bytes()
    rows, ids = [], set()
    for line_no, line in enumerate(raw.decode("utf8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != set(fields):
                raise ValueError(f"expected fields: {', '.join(fields)}")
            if any(not isinstance(row[k], str) or not row[k].strip() for k in fields if k != "grades"):
                raise ValueError("string fields must be nonempty")
            if row["id"] in ids:
                raise ValueError(f"duplicate id {row['id']}")
            if doc_ids is not None:
                grades = row["grades"]
                if (not isinstance(grades, dict) or any(d not in doc_ids or type(g) is not int or
                        not 0 <= g <= 3 for d, g in grades.items()) or not any(grades.values())):
                    raise ValueError("grades require known documents, integers 0–3, and a positive judgment")
        except ValueError as error:
            raise ValueError(f"{path}:{line_no}: {error}") from error
        rows.append(row)
        ids.add(row["id"])
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows, sha256(raw).hexdigest()


def evaluate(index, queries, k):
    report = {"k": k, "documents": index.n, "queries": len(queries), "rankers": {}}
    for ranker in RANKERS:
        def aggregate(rows):
            return {"n": len(rows), **{m: mean(row[m] for row in rows) for m in MEASURES}}

        rows = []
        for q in queries:
            ranking = [ident for ident, _ in index.rank(q["text"], ranker, k)]
            grades = q["grades"]
            missed = sorted(d for d, grade in grades.items() if grade > 0 and d not in ranking)
            rows.append({"id": q["id"], "text": q["text"], "slice": q["slice"], "ranking": ranking,
                         "missed": missed, **metrics(ranking, grades, k)})
        slices = {name: aggregate([row for row in rows if row["slice"] == name])
                  for name in sorted({q["slice"] for q in queries})}
        report["rankers"][ranker] = {"overall": aggregate(rows), "slices": slices, "per_query": rows}
    return report


def markdown(report):
    k = report["k"]
    out = ["# Offline retrieval benchmark", "", f"{report['queries']} queries; {report['documents']} documents.",
           "", f"| Ranker | Slice | N | Recall@{k} | MRR@{k} | nDCG@{k} |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for ranker, result in report["rankers"].items():
        for name, row in [("All", result["overall"]), *result["slices"].items()]:
            name = name.replace("|", "&#124;")
            values = " | ".join(f"{row[m]:.3f}" for m in MEASURES)
            out.append(f"| {ranker} | {name} | {row['n']} | {values} |")
    out.extend(["", "## Positive judgments missing from top-k", ""])
    failures = [(r, q) for r, v in report["rankers"].items() for q in v["per_query"] if q["missed"]]
    out.extend([f"- **{r} / {q['id']}**: {', '.join(q['missed'])}" for r, q in failures] or ["None."])
    out.extend(["", "## Input fingerprints (SHA-256)", ""])
    out.extend(f"- {name}: `{digest}`" for name, digest in report["sha256"].items())
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="inspect ranked hits")
    bench = sub.add_parser("benchmark", help="compare both rankers")
    for command in (search, bench):
        command.add_argument("--corpus", type=Path, default=FIXTURES / "corpus.jsonl")
        command.add_argument("--k", type=int, default=3)
    search.add_argument("query")
    search.add_argument("--ranker", choices=RANKERS, default="bm25")
    bench.add_argument("--queries", type=Path, default=FIXTURES / "queries.jsonl")
    bench.add_argument("--format", choices=("json", "markdown"), default="markdown")
    bench.add_argument("--min-bm25-ndcg", type=float, help="exit 1 if overall BM25 nDCG@k is lower")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    floor = getattr(args, "min_bm25_ndcg", None)
    if floor is not None and not 0 <= floor <= 1:
        parser.error("--min-bm25-ndcg must be between 0 and 1")
    try:
        docs, doc_hash = load(args.corpus, ("id", "title", "text"))
        index = Index(docs)
        if args.command == "search":
            hits = [{"id": ident, "title": index.titles[ident], "score": round(score, 8)}
                    for ident, score in index.rank(args.query, args.ranker, args.k)]
            print(json.dumps(hits, indent=2))
            return 0
        queries, query_hash = load(args.queries, ("id", "text", "slice", "grades"), index.titles)
        report = evaluate(index, queries, args.k)
        report["sha256"] = {"corpus": doc_hash, "queries": query_hash}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, sort_keys=True, indent=2) if args.format == "json" else markdown(report))
    return int(floor is not None and report["rankers"]["bm25"]["overall"]["ndcg"] < floor)


if __name__ == "__main__":
    raise SystemExit(main())
