"""FastAPI service. Start it with `uvicorn src.api:app`."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.inference import EmptyTextError, load_classifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# shortcut: the body is read before this check, add a body limit in the reverse proxy for a public service
MAX_TEXT_LENGTH = 10_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading the model")
    app.state.classifier = load_classifier()
    logger.info("Model ready on %s", app.state.classifier.device)
    yield


app = FastAPI(
    title="Suicidal Ideation Text Classifier",
    description="Research demo. Not a medical device and not a crisis service.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class PredictResponse(BaseModel):
    label_id: int
    label: str
    confidence: float = Field(description="Softmax score of the predicted class. It is not calibrated.")
    device: str


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "device": request.app.state.classifier.device}


# A plain `def`, so that FastAPI runs the model in a thread and the event loop stays free.
@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> dict:
    # Never log the text or the label: a post about suicide is sensitive personal data.
    logger.info("Prediction request, %d characters", len(body.text))
    try:
        return request.app.state.classifier.predict(body.text)
    except EmptyTextError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
