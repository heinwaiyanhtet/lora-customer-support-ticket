"""Score a BANKING77 model, optionally comparing an adapter with its parent."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from sklearn.metrics import accuracy_score, classification_report, f1_score


def predict(model, tokenizer, messages, sampler):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(
        model, tokenizer, prompt=prompt, max_tokens=32, sampler=sampler,
        verbose=False,
    )


def evaluate(dataset, adapter):
    print(f"Loading model...\nAdapter: {adapter or 'None'}", flush=True)
    model, tokenizer = load("./models/parent", adapter_path=adapter)
    sampler = make_sampler(temp=0.0)
    predictions = []
    for i, row in enumerate(dataset, start=1):
        messages = row["messages"]
        answer = predict(model, tokenizer, messages[:-1], sampler)
        predictions.append(answer)
        predicted_label = answer.strip()
        actual = messages[-1]["content"]
        if predicted_label != actual:
            print("\n--- Incorrect Prediction ---")
            print("Input:", messages[-2]["content"])
            print("Expected:", actual)
            print("Predicted:", predicted_label, flush=True)
        if i % 10 == 0 or i == len(dataset):
            print(f"Evaluated {i}/{len(dataset)}", flush=True)

    expected = [row["messages"][-1]["content"] for row in dataset]
    predicted = [answer.strip() for answer in predictions]
    labels = sorted(set(expected))
    print("\n========== RESULTS ==========")
    print("Adapter:", adapter or "None")
    print(f"Accuracy: {accuracy_score(expected, predicted):.2%}")
    macro_f1 = f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(expected, predicted, labels=labels, zero_division=0))
    return predictions


def compare(dataset, parent_answers, adapter_answers, output):
    outcomes = Counter()
    confusions = Counter()
    categories = {
        (True, True): "both_correct",
        (False, True): "fixed",
        (True, False): "regression",
        (False, False): "both_wrong",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_line", "ticket", "expected", "parent_raw", "adapter_raw", "outcome"])
        for i, (row, parent, adapter) in enumerate(
            zip(dataset, parent_answers, adapter_answers, strict=True), start=1
        ):
            messages = row["messages"]
            expected = messages[-1]["content"]
            predicted = adapter.strip()
            outcome = categories[(parent.strip() == expected, predicted == expected)]
            outcomes[outcome] += 1
            writer.writerow([i, messages[-2]["content"], expected, parent, adapter, outcome])
            if predicted != expected:
                confusions[(expected, predicted)] += 1

    print("\nPaired outcomes:")
    for outcome in categories.values():
        print(f"  {outcome}: {outcomes[outcome]}")
    print("\nAdapter mistakes (expected -> generated):")
    for (expected, predicted), count in confusions.most_common():
        print(f"  {expected} -> {predicted!r}: {count}")
    print(f"Ticket-level results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="Path to the trained adapter")
    parser.add_argument("--compare-parent", action="store_true",
                        help="Evaluate both models and save paired ticket-level predictions")
    parser.add_argument("--output", type=Path, default=Path("results/error-analysis.csv"),
                        help="CSV destination when using --compare-parent")
    args = parser.parse_args()
    if args.compare_parent and not args.adapter:
        parser.error("--compare-parent requires --adapter")
    with Path("datasets/processed/test.jsonl").open(encoding="utf-8") as file:
        dataset = [json.loads(line) for line in file if line.strip()]
    if not dataset:
        parser.error("Test dataset is empty")
    print(f"Test examples: {len(dataset)}", flush=True)
    if args.compare_parent:
        parent_answers = evaluate(dataset, None)
        adapter_answers = evaluate(dataset, args.adapter)
        compare(dataset, parent_answers, adapter_answers, args.output)
    else:
        evaluate(dataset, args.adapter)


if __name__ == "__main__":
    main()
