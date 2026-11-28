# Banking ticket classification with LoRA

A local support-ticket classifier trained on Apple Silicon with MLX-LM. Enter a customer message in the web UI and the FastAPI service returns a predicted intent and the active adapter version. For example, “Someone stole my debit card” produces `lost_or_stolen_card` with `banking-v4`.

The model recognizes five banking intents: changing a PIN, a declined card purchase, a failed bank transfer, a lost or stolen card, and a refund request. It can also return `out_of_scope` for an unsupported request or `needs_clarification` when the message lacks enough detail.

## Run the app

Use Python 3.12 on an Apple Silicon Mac. The repository includes the evaluated v4 adapter (about 0.7 MB). Download its matching Qwen parent model once. Allow about 1 GB for the parent, plus space for Python packages.

```bash
git clone https://github.com/heinwaiyanhtet/lora-customer-support-ticket.git
cd lora-customer-support-ticket/banking-lora
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/parent
HF_HUB_OFFLINE=1 python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the [local classifier](http://127.0.0.1:8000/) and submit a message or try one of the examples. The UI shows the label, its meaning and the model version. It runs against the local API. See the [API guide](banking-lora/README.md) for a curl example and response format.

## What we learned

We started with 563 training tickets, 100 validation tickets and a balanced test set of 200 tickets across five BANKING77 intents. We added unsupported requests and ambiguous messages in v3. For v4 we added examples in groups of three: similar wording with a supported request, an unsupported request or an unclear request. A stolen debit card, a stolen phone, and an unspecified missing item need different responses. The v4 training set has 822 examples, with 142 in validation.

| Experiment | Prompt | Correct on the 200 banking tickets | Unsupported recognized (20) | Vague messages clarified (10) |
| --- | --- | ---: | ---: | ---: |
| Parent Qwen | Five labels | 147 | — | — |
| v1, 300 LoRA steps | Five labels | 197 | — | — |
| v2, one more pass | Five labels | 198 | 0 | 0 |
| v2, prompt change only | Seven labels | 147 | 0 | 0 |
| v3, trained with two fallback labels | Seven labels | 198 | 6 | 1 |
| v4, trained with three-way examples | Seven labels | 195 | 13 | 7 |

The v1 adapter corrected 51 parent mistakes and introduced one. With the expanded prompt, v4 correctly handled 40 of the 50 scope-diagnostic tickets, up from 27 for v3. It still assigned a supported intent to five unsupported tickets. These are small, repeatedly inspected learning benchmarks. The 97.5% v4 figure applies to the five-intent test set. [Paired parent predictions](banking-lora/results/error-analysis.csv) · [v4 ticket-level scope results](banking-lora/results/scope-v4.csv)

## Reproduce the evaluation

With the environment active, run from `banking-lora/`:

```bash
HF_HUB_OFFLINE=1 python scripts/evaluate_scope.py \
  --adapter adapters/banking-v4 \
  --contrast-validation datasets/banking-v4/valid.jsonl \
  --output results/local-v4.csv
```

The evaluator runs both prompts on 280 tickets: 50 scope examples, 200 original test tickets, and 30 validation tickets in 10 contrast groups. The service uses the expanded prompt. Compare the CSV predictions by ticket and prompt before interpreting the summary metrics.

## Reproduce training

The versioned JSONL splits are included. The following commands train successive adapters locally from `banking-lora/`. Run training in a separate clone if you want to keep the shipped v4 files intact. The final training stage writes to the same v4 directory the service loads.

```bash
mlx_lm.lora --config configs/lora.yaml
mlx_lm.lora --config configs/lora.yaml \
  --resume-adapter-file adapters/banking/adapters.safetensors \
  --adapter-path adapters/banking-v2 --seed 43 --iters 563 \
  --learning-rate 0.00005 --save-every 563 --steps-per-eval 563 --val-batches -1
mlx_lm.lora --config configs/lora-v3.yaml
mlx_lm.lora --config configs/lora-v4.yaml
```

To inspect the original BANKING77 source or regenerate the initial five-intent chat splits, download the dataset revision first:

```bash
hf download PolyAI/banking77 --repo-type dataset \
  --revision 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6 --local-dir datasets/raw
python scripts/prepare_dataset.py
```

## Repository guide

| Path | Contents |
| --- | --- |
| `banking-lora/app/` | FastAPI service and local HTML, CSS and JavaScript UI |
| `banking-lora/scripts/` | Data preparation, prediction, evaluation and the serving prompt |
| `banking-lora/configs/` | Training settings for v1, v3 and v4 |
| `banking-lora/adapters/banking-v4/` | Final serving weights and adapter configuration |
| `banking-lora/datasets/` | Processed chat examples and the labeled scope diagnostic |
| `banking-lora/results/` | Saved development and evaluation predictions |
| [Project plan](Plan.md) | Roadmap including ticket persistence, agent review and multi-adapter serving |

## Data and model attribution

The parent checkpoint is Qwen2.5-0.5B-Instruct from the Qwen team, released under Apache 2.0. The included v4 adapter contains fine-tuned LoRA parameters. [Parent model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

BANKING77 is by PolyAI and the authors of *Efficient Intent Detection with Dual Sentence Encoders*: Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić (2020). The BANKING77-derived text here was filtered, split, reformatted as chat examples and combined with newly authored scope and clarification examples. The underlying BANKING77 material is licensed under CC BY 4.0. [Dataset card](https://huggingface.co/datasets/PolyAI/banking77) · [Paper](https://arxiv.org/abs/2003.04807) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
