# Banking ticket classification with LoRA

This project serves Qwen2.5-0.5B-Instruct with the local `banking-v4` MLX adapter and the seven-label prompt used in scope evaluation. A ticket receives one of five banking intents, `out_of_scope`, or `needs_clarification`.

## Run the local API

From `banking-lora/` with the parent weights in `models/parent/` and the trained adapter in `adapters/banking-v4/`, run:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The server loads the model once at startup and processes predictions sequentially on the Mac GPU. Open the [interactive API docs](http://127.0.0.1:8000/docs) to try the endpoints. [Health and active model version](http://127.0.0.1:8000/health)

```bash
curl -sS http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"Someone stole my debit card."}'
```

Expected response:

```json
{"label":"lost_or_stolen_card","model_version":"banking-v4"}
```

Blank or missing text returns HTTP 422. If the model generates a label outside the seven allowed values, the API returns HTTP 500. A successful prediction contains a label and release ID. Ticket storage and queue assignment are separate roadmap stages.

## Training and evaluation

The original BANKING77 data is in `datasets/raw/`. Training and validation data for v4 are in `datasets/banking-v4/`, with its training settings in `configs/lora-v4.yaml`. The five-intent test and scope diagnostic are exercised by [the scope evaluator](scripts/evaluate_scope.py). The [saved v4 predictions](results/scope-v4.csv) include both the original and expanded prompt outputs. The service uses the expanded prompt.
