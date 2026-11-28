"""Local inference API for the banking-v4 MLX adapter."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, get_args

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mlx_lm import load
from mlx_lm.sample_utils import make_sampler
from pydantic import BaseModel, StringConstraints

from scripts.evaluate import predict
from scripts.routing_prompt import ROUTING_PROMPT

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "banking-v4"
Intent = Literal[
    "change_pin", "declined_card_payment", "failed_transfer", "lost_or_stolen_card",
    "request_refund", "out_of_scope", "needs_clarification",
]


class Ticket(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Prediction(BaseModel):
    label: Intent
    model_version: str


class Classifier:
    def __init__(self):
        self.model, self.tokenizer = load(
            str(ROOT / "models/parent"), adapter_path=str(ROOT / "adapters" / RELEASE)
        )
        self.sampler = make_sampler(temp=0.0)

    def classify(self, text):
        messages = [
            {"role": "system", "content": ROUTING_PROMPT},
            {"role": "user", "content": text},
        ]
        answer = predict(self.model, self.tokenizer, messages, self.sampler).strip()
        if answer not in get_args(Intent):
            raise HTTPException(500, "The classifier returned an unrecognized label.")
        return Prediction(label=answer, model_version=RELEASE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load and run MLX on one thread. Health checks stay responsive during generation.
    with ThreadPoolExecutor(max_workers=1) as worker:
        classifier = await asyncio.get_running_loop().run_in_executor(worker, Classifier)
        yield {"worker": worker, "classifier": classifier}


app = FastAPI(title="Banking ticket classifier", version=RELEASE, lifespan=lifespan)
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
async def workspace():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {"status": "ready", "model": "Qwen2.5-0.5B-Instruct", "model_version": RELEASE}


@app.post("/classify", response_model=Prediction)
async def classify(ticket: Ticket, request: Request):
    return await asyncio.get_running_loop().run_in_executor(
        request.state.worker, request.state.classifier.classify, ticket.text
    )
