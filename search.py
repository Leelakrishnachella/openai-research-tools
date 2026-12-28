"""Rank short abstracts by term frequency or OpenAI embedding cosine similarity."""
import argparse
from collections import Counter
import json
from math import hypot
import re


def vectors(texts, client=None, model="text-embedding-3-small"):
    if client is not None:
        if len(texts) > 2048:
            raise ValueError("Use at most 2047 papers per embedding request")
        data = client.embeddings.create(input=texts, model=model).data
        return [dict(enumerate(item.embedding)) for item in sorted(data, key=lambda x: x.index)]
    return [Counter(re.findall(r"\w+", text.casefold())) for text in texts]


def rank(query, papers, k=3, **options):
    if not query.strip() or not papers or k < 1:
        raise ValueError("Provide a query, at least one paper and a positive k")
    texts = [query]
    for paper in papers:
        if not all(isinstance(paper.get(key), str) and paper[key].strip()
                   for key in ("title", "abstract")):
            raise ValueError("Each record needs a title and abstract")
        texts.append(paper["title"] + "\n" + paper["abstract"])
    q, *docs = vectors(texts, **options)
    qnorm = hypot(*q.values())
    if not qnorm:
        raise ValueError("Query contains no searchable terms")
    results = []
    for i, doc in enumerate(docs):
        norm = hypot(*doc.values())
        dot = sum(weight * doc.get(term, 0) for term, weight in q.items())
        results.append((dot / (qnorm * norm) if norm else 0, papers[i]["title"]))
    return sorted(results, key=lambda r: -r[0])[:k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl_path")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--model", default="text-embedding-3-small")
    args = parser.parse_args()
    with open(args.jsonl_path, encoding="utf-8") as stream:
        papers = [json.loads(line) for line in stream if line.strip()]
    client = None
    if args.embed:
        from openai import OpenAI
        client = OpenAI()
    for score, title in rank(args.query, papers, args.k, client=client, model=args.model):
        print(f"{score:.4f}  {title}")
