
import json
from pathlib import Path
from collections import Counter
from datasets import load_dataset

# 1. Load raw Parquet files
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "datasets/raw/data/train-*.parquet",
        "test": "datasets/raw/data/test-*.parquet"
    }
)

print(dataset)
print("Raw sample:", dataset["train"][0])

# 2. Select five banking intents
INTENTS = {
    21: "change_pin",
    25: "declined_card_payment",
    35: "failed_transfer",
    41: "lost_or_stolen_card",
    52: "request_refund"
}

SYSTEM_PROMPT = (
    "Classify the banking customer message into "
    "one of the following intents: "
    + ", ".join(INTENTS.values())
    + ". Return only the intent label."
)

def get_intent(row):
    label = row["label"]

    if label in INTENTS.values():
        return label

    return INTENTS.get(label)

# 3. Filter dataset
train = dataset["train"].filter(
    lambda row: get_intent(row) is not None
)

test = dataset["test"].filter(
    lambda row: get_intent(row) is not None
)

print("Filtered training examples:", len(train))
print("Filtered testing examples:", len(test))

assert len(train) > 0, "Training dataset is empty"
assert len(test) > 0, "Testing dataset is empty"

# 4. Split training and validation
split = train.train_test_split(
    test_size=0.15,
    seed=42
)

# 5. Convert to chat format
def convert(row):
    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": row["text"]
            },
            {
                "role": "assistant",
                "content": get_intent(row)
            }
        ]
    }

# 6. Save JSONL files
output_dir = Path("datasets/processed")
output_dir.mkdir(parents=True, exist_ok=True)

def save_jsonl(data, filename):
    with open(output_dir / filename, "w") as f:
        for row in data:
            f.write(json.dumps(convert(row)) + "\n")

    print(f"{filename}: {len(data)} examples")
    print(Counter(get_intent(row) for row in data))

save_jsonl(split["train"], "train.jsonl")
save_jsonl(split["test"], "valid.jsonl")
save_jsonl(test, "test.jsonl")
