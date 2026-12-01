"""Reproduce construction measurements and confirm equality on real queries."""

import argparse
import json
import platform
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from corpus import QUERIES, digest, document_terms, get_archive, load_articles, tokenize
from ir import Search, build_baseline, build_index, read_index

MODES = ("Baseline", "BSBI", "SPIMI")


def construct(docs, mode, path, capacity):
    if mode == "Baseline":
        return build_baseline(docs, path)
    return build_index(docs, mode, path, capacity)


def benchmark(articles, capacity, repeats, directory):
    rows = []
    for size in (10_000, len(articles)):
        docs = tuple(document_terms(articles[:size]))
        paths = {mode: directory / f"{mode}-{size}.tsv" for mode in MODES}
        timings = {mode: [] for mode in MODES}
        for iteration in range(repeats):
            offset = iteration % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                start = perf_counter()
                construct(docs, mode, paths[mode], capacity)
                timings[mode].append(perf_counter() - start)
        methods = {}
        for mode in MODES:
            tracemalloc.start()
            try:
                stats = construct(docs, mode, paths[mode], capacity)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            methods[mode] = {**asdict(stats), "seconds": timings[mode],
                             "median_s": median(timings[mode]), "peak_bytes": peak,
                             "sha256": digest(paths[mode])}
        if len({stats["sha256"] for stats in methods.values()}) != 1:
            raise RuntimeError(f"Index mismatch on {size:,} documents")
        print(f"{size:,}: " + ", ".join(f"{m} {methods[m]['median_s']:.3f}s" for m in MODES),
              flush=True)
        rows.append({"documents": size, "methods": methods})
    return rows, paths


def verify(paths, articles, selected):
    baseline = Search(read_index(paths["Baseline"]), len(articles))
    operations = ("單詞", "AND", "OR")
    queries = {query: {op: len(baseline.boolean(tokenize(query), op)) for op in operations}
               for query in QUERIES}
    for mode in MODES[1:]:
        other = Search(read_index(paths[mode]), len(articles))
        if baseline.index != other.index:
            raise RuntimeError(f"{mode} postings differ from Baseline")
        for query in QUERIES:
            counts = tokenize(query)
            for op in operations:
                if baseline.boolean(counts, op) != other.boolean(counts, op):
                    raise RuntimeError(f"{mode}: {op} {query} differs from Baseline")
            if baseline.rank(counts) != other.rank(counts):
                raise RuntimeError(f"{mode}: ranked results for {query} differ from Baseline")
        for number in selected:
            if baseline.related(number) != other.related(number):
                raise RuntimeError(f"{mode}: related results for {number} differ from Baseline")
        del other
    return baseline, queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()
    if args.repeats < 1 or args.capacity < 1:
        parser.error("capacity and repeats must be positive")
    articles = load_articles(get_archive())
    with TemporaryDirectory() as name:
        cases, paths = benchmark(articles, args.capacity, args.repeats, Path(name))
        oil = next(article for article in articles if "OPEC" in article.title and "quota" in article.body.lower())
        selected = [oil.id, 1, 2, 3, 5, 10_000, 21_578]
        baseline, queries = verify(paths, articles, selected)
        examples = {}
        for number in selected[:4]:
            examples[number] = {
                "article": asdict(articles[number - 1]),
                "hits": [{"title": articles[h.doc - 1].title, **asdict(h)}
                         for h in baseline.related(number, 3)]
            }
        result = {"python": platform.python_version(), "platform": platform.system(),
                  "capacity": args.capacity, "repeats": args.repeats, "runs": cases,
                  "vocabulary": len(baseline.index), "queries": queries,
                  "related_verified": selected, "examples": examples}
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
