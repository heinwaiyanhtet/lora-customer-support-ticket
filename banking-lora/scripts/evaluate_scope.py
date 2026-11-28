"""Compare two prompts on a labeled scope diagnostic and the five-intent test set."""

import argparse
import csv
import json
from pathlib import Path

from mlx_lm import load
from mlx_lm.sample_utils import make_sampler

from evaluate import predict
from routing_prompt import ROUTING_PROMPT


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize(rows, supported, variant):
    def fraction(group, condition):
        return f"{sum(condition(r) for r in group)}/{len(group)}"

    diagnostic = [r for r in rows if r["split"] == "diagnostic"]
    clear = [r for r in diagnostic if r["expected"] in supported]
    outside = [r for r in diagnostic if r["expected"] == "out_of_scope"]
    ambiguous = [r for r in diagnostic if r["expected"] == "needs_clarification"]
    test = [r for r in rows if r["split"] == "test"]
    fallback = {"out_of_scope", "needs_clarification"}

    def correct(row):
        return row[variant].strip() == row["expected"]

    print(f"\n{variant} prompt")
    print("Unsupported correctly recognized:", fraction(outside, correct))
    print("Unsupported sent to a supported queue:", fraction(outside, lambda r: r[variant].strip() in supported))
    print("Ambiguous sent for clarification:", fraction(ambiguous, correct))
    print("Clear supported tickets routed correctly:", fraction(clear, correct))
    print("Clear supported tickets deferred:", fraction(clear, lambda r: r[variant].strip() in fallback))
    print("Invalid diagnostic answers:", fraction(diagnostic, lambda r: r[variant].strip() not in supported | fallback))
    print("Original five-intent test accuracy:", fraction(test, correct))
    contrasts = [r for r in rows if r["split"] == "contrast_validation"]
    if contrasts:
        groups = {}
        for row in contrasts:
            groups.setdefault(row["contrast_group"], []).append(row)
        print("New supported examples correct:", fraction([r for r in contrasts if r["expected"] in supported], correct))
        for label in ("out_of_scope", "needs_clarification"):
            print(f"New {label} examples correct:", fraction([r for r in contrasts if r["expected"] == label], correct))
        complete = sum(all(correct(r) for r in group) for group in groups.values())
        print(f"Entire contrast groups correct: {complete}/{len(groups)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="adapters/banking-v2")
    parser.add_argument("--output", type=Path, default=Path("results/scope-v2.csv"))
    parser.add_argument("--contrast-validation", type=Path,
                        help="Also score the labeled contrast groups in this validation JSONL")
    args = parser.parse_args()

    rows = [dict(split="diagnostic", **row) for row in read_jsonl("datasets/scope/diagnostic.jsonl")]
    test_messages = [r["messages"] for r in read_jsonl("datasets/processed/test.jsonl")]
    supported = {m[-1]["content"] for m in test_messages}
    # Use the exact system instruction that produced the reference accuracy.
    original_prompt, = {m[0]["content"] for m in test_messages}
    for line, messages in enumerate(test_messages, 1):
        label = messages[-1]["content"]
        rows.append(dict(split="test", id=f"processed-test-line-{line}", text=messages[-2]["content"],
                         expected=label, source_intent=label))
    if args.contrast_validation:
        contrasts = []
        for line, row in enumerate(read_jsonl(args.contrast_validation), 1):
            if "contrast_group" in row:
                messages = row["messages"]
                contrasts.append(dict(split="contrast_validation", id=f"contrast-valid-line-{line}",
                                      text=messages[-2]["content"], expected=messages[-1]["content"],
                                      source_intent=None, contrast_group=row["contrast_group"]))
        if not contrasts:
            parser.error("No contrast groups found in the validation file")
        rows.extend(contrasts)

    model, tokenizer = load("models/parent", adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)
    for variant, instruction in [("original", original_prompt), ("expanded", ROUTING_PROMPT)]:
        print(f"Evaluating {variant} prompt on {len(rows)} tickets...", flush=True)
        for row in rows:
            messages = [{"role": "system", "content": instruction}, {"role": "user", "content": row["text"]}]
            row[variant] = predict(model, tokenizer, messages, sampler)
        summarize(rows, supported, variant)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        fields = list(rows[0])
        if args.contrast_validation:
            fields.append("contrast_group")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
