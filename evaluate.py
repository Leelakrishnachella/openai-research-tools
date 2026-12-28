"""Evaluate binary predictions locally. Optionally explain aggregate counts."""
import argparse
import csv
import json


def metrics(rows):
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    for i, row in enumerate(rows, 2):
        pair = row.get("actual"), row.get("predicted")
        if any(v not in ("0", "1") for v in pair):
            raise ValueError(f"Row {i}: expected actual,predicted with binary values")
        counts[("t" if pair[0] == pair[1] else "f") + ("p" if pair[1] == "1" else "n")] += 1
    if not sum(counts.values()):
        raise ValueError("No predictions")
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]

    def ratio(a, b):
        return round(a / b, 6) if b else None

    return dict(**counts, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def explain(report, client, model):
    return client.responses.create(
        model=model, store=False,
        instructions="Explain the positive-class errors in two sentences. "
        "Null means undefined. Do not infer causes or invent data.",
        input=json.dumps(report),
    ).output_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--model", default="gpt-4.1-mini")
    args = parser.parse_args()
    with open(args.csv_path, newline="", encoding="utf-8-sig") as stream:
        report = metrics(csv.DictReader(stream))
    print(json.dumps(report, indent=2))
    if args.explain:
        from openai import OpenAI
        print(explain(report, OpenAI(), args.model))
