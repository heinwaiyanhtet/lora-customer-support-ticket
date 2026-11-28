# From a banking intent classifier to a customer support app

Build a local support app where a customer submits a banking ticket, the model predicts its intent, and the app routes it to a queue an agent can review. By the end, the same app should be able to use a second task-specific adapter.

The working classifier uses Qwen2.5-0.5B-Instruct with MLX-LM on Apple Silicon. It covers five BANKING77 intents. The processed dataset has 563 training, 100 validation and 200 test examples. The completed training run used rank 8 across eight layers for 300 iterations. The [training configuration](banking-lora/configs/lora.yaml) and [paired predictions](banking-lora/results/error-analysis.csv) are the starting artifacts.

The sections below record the original roadmap. The [project README](README.md) describes the shipped v4 classifier, local web UI and measured results.

## 1. Error analysis

**Status.** The parent got 147/200 test tickets right and the adapter got 197/200. The adapter fixed 51 mistakes, introduced one, and missed two tickets the parent also missed. All three adapter errors were false refund predictions. On validation, the adapter got 95/100 right. Three of its five mistakes were also false refund predictions.

Review the three test errors and record the evidence a support agent could use to decide the intent. A failed house-deposit transfer explicitly describes an error while sending money. A question about “policies for card transfers” gives much weaker evidence of a failed transfer. Keep that distinction in the error notes.

From `banking-lora/`, reproduce the ticket-level comparison with:

```bash
.venv/bin/python scripts/evaluate.py --adapter ./adapters/banking --compare-parent
```

**Deliverable and check.** Save a short error report alongside the CSV. Account for all three errors, identify the single regression, and write a fresh pair of examples that distinguishes retrying a failed payment from asking for money back. Use the pair as a diagnostic and preserve the original test results for the release record.

## 2. Model versioning

Give the evaluated adapter a release ID such as `banking-intent-v1`. Training currently writes to `adapters/banking/`, so take a separate, immutable copy of the selected adapter weights and adapter config before the next training run. One verified local copy of the parent model can serve multiple releases.

**Deliverable.** Create a release manifest that ties the adapter to the exact parent weights and tokenizer, adapter checksum, training config, data split checksums, five-label prompt, decoding settings, tested package versions and evaluation results. Keep an explicit setting for the active release so switching back takes one configuration change.

**Check.** Load the release by ID in a fresh process and reproduce 197/200 and the three recorded misses. An unknown release ID should produce a clear error. Once a second release exists, switch back to v1 and repeat a known prediction.

## 3. Model serving with FastAPI

Expose the versioned classifier over HTTP. Use FastAPI, Pydantic, Uvicorn and the existing MLX-LM runtime. Load the model and adapter during application startup. Share prompt construction, greedy decoding and label validation with offline evaluation. [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/events/)

| Endpoint | Contract |
| --- | --- |
| `GET /health` | Report readiness and the active release ID. |
| `POST /classify` | Accept a ticket such as `{"text":"Someone stole my debit card."}`. Return the predicted intent and model release ID. |

**Check.** The stolen-card example should return `lost_or_stolen_card`. Run the same fixture through the API and offline evaluator and compare outputs. Blank input should return HTTP 422. An unexpected generated label should produce a documented inference error.

## 4. Business logic integration

Make a prediction useful to a support agent. Define a mapping for all five intents, for example `lost_or_stolen_card` to Card Security, `failed_transfer` to Transfers, and `request_refund` to Refunds. The model proposes an intent. Application code owns queue assignment and ticket status.

**Deliverable.** Implement `POST /tickets` to create a ticket, classify it, and store its text, predicted intent, release ID, assigned queue and status in SQLite. If classification fails, keep the ticket and send it to manual review. Preserve the original prediction when an agent corrects a routing decision.

**Check.** Test the five mappings with fixed predictions so model variability cannot hide a routing bug. Then submit one real ticket through the API and confirm its saved queue. Simulate an inference failure and confirm the ticket is still available for review.

## 5. Customer support UI

Start with two screens served by FastAPI using HTML and Jinja templates. The customer gets a message form and a ticket reference after submitting. The support agent gets a queue view with the ticket text, suggested intent, current assignment and a way to correct it.

**Check.** Submit a stolen-card ticket in the browser, find the same ticket in Card Security, then correct its queue and refresh. The correction should persist, and the original prediction and release ID should remain visible in the ticket history.

## 6. Multi-LoRA

Choose a second task with its own labeled examples and evaluation criteria. Ticket priority is one possible choice if priority-labeled data is available. BANKING77 supplies intent labels. It does not supply priority labels.

**Deliverable.** Train the second adapter against the same pinned parent and register it alongside the banking intent adapter. Map an explicit task name to each adapter release, prompt and allowed outputs. Start with one task per inference call. Measure memory and switch time on the Mac before choosing whether to keep both loaded. [MLX-LM adapter guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

**Check.** Evaluate each adapter on its own held-out examples. Alternate requests for task A, task B and task A again. Verify the release ID, output vocabulary and response for each request. Repeat with overlapping requests to catch a shared adapter being switched while another request is generating.

**Next implementation stage.** Connect classification to persistent tickets, queue assignment and agent review.
