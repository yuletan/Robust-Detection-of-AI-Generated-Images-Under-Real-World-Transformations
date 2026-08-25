# SigLIP2 Fine-Tune Pipeline (Colab + Local Backend)

Train a fine-tuned `google/siglip2-large-patch16-256` image classifier on Google Colab's free GPU, save it to Google Drive, then serve predictions from a local FastAPI backend. **No tunneling needed.**

## Layout

```
colab/siglip_finetune_colab.ipynb   <- upload/run this in Google Colab
backend/main.py                     <- local FastAPI server
backend/requirements.txt
backend/.env.example                <- copy to backend/.env
backend/test_client.py              <- quick sanity checks
```

## Datasets this notebook runs on

One dataset per run - whatever is in Drive at the moment is what it trains on:

| Format | Where it goes | Examples |
|---|---|---|
| Zip (ImageFolder: one folder per class, `train/` preferred) | `MyDrive/dataset.zip` | CIFAKE (`train/REAL`, `train/FAKE`), any folder dataset |
| Parquet (HF export: image bytes + label column) | `MyDrive/dataset_parquet/*.parquet` | Hugging Face datasets, WildFake exports, the medical shards in `medical_parquet/` |

Rules:
- **Never mix two datasets in one run** - move unused data out of `dataset_parquet/` first
- Challenge benchmark subsets (COCO val2017 + DALL·E Advanced from WildFake) are **eval-only, never train on them**
- Robustness mode (`AUGMENT_TRAIN`) applies JPEG/blur/color/crop/rescale degradations during training regardless of dataset

## Step 1 - Prepare your dataset

Zip images with **one folder per class**:

```
dataset.zip
  cracked/
    img001.jpg ...
  normal/
    img003.jpg ...
```

Upload `dataset.zip` to the **root of your Google Drive** (`MyDrive`).

## Step 2 - Train on Colab

1. Open [colab.research.google.com](https://colab.research.google.com), upload `colab/siglip_finetune_colab.ipynb` (File > Upload notebook)
2. Runtime > Change runtime type > **T4 GPU**
3. Runtime > Run all
4. When finished, a score-named folder like `MyDrive/siglip2_ft_acc92p5_<date-time>/` appears in Drive (~1.2 GB), with `training_info.json` inside

Config knobs are at the top of the extraction cell (`EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `FREEZE_BACKBONE`, ...). Default trains only the classifier head (fast, works with small datasets). Set `FREEZE_BACKBONE = False` for full fine-tuning (slower, needs more data).

## Step 3 - Serve locally

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Download MyDrive/siglip_finetuned from Drive and place it at backend/models/siglip_finetuned
uvicorn main:app --reload --port 8000
```

Endpoints:
- `GET /api/health` - model/device status
- `GET /api/classes` - list of trained classes
- `POST /api/predict` - multipart `file` + optional `top_k` query param -> ranked labels/probabilities

Test it:

```powershell
python test_client.py http://127.0.0.1:8000 path\to\image.jpg
```

Interactive docs at http://127.0.0.1:8000/docs.

## Notes

- Inference runs fine on CPU; CUDA is used automatically if available.
- Colab sessions disconnect when idle (~90 min). Run training in one sitting or re-run cells as needed.
- If you hit OOM during full fine-tuning, lower `BATCH_SIZE` or keep `FREEZE_BACKBONE = True`.
- For texture-level feature maps instead of classification, consider DINOv2 backbones later.
