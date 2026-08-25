import os
from io import BytesIO
from pathlib import Path

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from transformers import AutoModelForImageClassification, AutoProcessor

load_dotenv()

MODEL_PATH = Path(os.getenv("MODEL_PATH", "./models/siglip_finetuned"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model folder not found at '{MODEL_PATH}'. "
        "Download the fine-tuned model from Google Drive (MyDrive/siglip_finetuned) "
        "and place it there."
    )

print(f"Loading model from {MODEL_PATH} on {DEVICE}...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageClassification.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()
LABELS = list(model.config.id2label.values())
print(f"Loaded {len(LABELS)} classes: {LABELS}")

app = FastAPI(title="SigLIP Fine-Tuned Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _open_image(raw: bytes) -> Image.Image:
    try:
        return Image.open(BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_path": str(MODEL_PATH),
        "num_classes": len(LABELS),
    }


@app.get("/api/classes")
def classes():
    return {"classes": LABELS}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), top_k: int = Query(default=5, ge=1)):
    raw = await file.read()
    image = _open_image(raw)

    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits[0]

    probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
    id2label = model.config.id2label

    ranked = []
    for i, p in enumerate(probs):
        label = id2label[str(i)] if str(i) in id2label else id2label[i]
        ranked.append({"label": label, "prob": round(p, 6)})
    ranked.sort(key=lambda x: -x["prob"])

    return {"top_k": ranked[:top_k]}
