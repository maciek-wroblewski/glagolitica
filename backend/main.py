from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from io import BytesIO
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from predict import GlagoliticaPredictor

app = FastAPI(
    title="Glagolitica API",
    description="API for handwritten Glagolitic character recognition",
    version="1.0.0"
)

predictor = GlagoliticaPredictor()


@app.get("/")
def root():
    return {"message": "Glagolitica API is running!"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/png", "image/jpeg"]:
        raise HTTPException(
            status_code=400,
            detail="Only PNG and JPEG images are supported."
        )

    contents = await file.read()

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    result = predictor.predict(image)

    return result
