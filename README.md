# 🧾 DocFlow AI

[![Eval gate](https://github.com/PRASANTHREDDY7/DOCFLOW-AI/actions/workflows/eval_gate.yml/badge.svg)](https://github.com/PRASANTHREDDY7/DOCFLOW-AI/actions/workflows/eval_gate.yml)

**AI reads receipts, checks them, and sends only the doubtful ones to a human.**

![Demo](docs/demo.gif)

## The problem
Ravi (a fictional accounts clerk) types 500 receipts a day into Excel by hand.
DocFlow AI reads each receipt photo, checks the answer, and only asks Ravi when it is unsure.

## How it works

```mermaid
flowchart LR
    P[Receipt photo] --> G[FastAPI gateway]
    G --> C{Same image seen before?}
    C -- yes --> CA[Cached answer]
    C -- no --> J[Junior: Donut + LoRA]
    J --> JC{Confidence >= 0.5 and math OK?}
    JC -- yes --> OK[Accepted]
    JC -- no --> S[Senior: Qwen2.5-VL 7B]
    S --> SC{Math OK?}
    SC -- yes --> OK
    SC -- no --> H[Sent to Ravi]
    OK --> DB[(Postgres: duplicate register, cache, request log)]
    H --> DB
```

- **Junior** – Donut-base fine-tuned with LoRA on CORD-v2 (fast, about 1 s on a Mac)
- **Senior** – Qwen2.5-VL 7B running locally in Ollama (slower, used only when the junior is unsure)
- **Checks** – math check (total ÷ sum of item prices must be 0.9–1.25) and the junior's lowest token probability
- **Duplicate register** – SHA-256 fingerprint of the extracted content
- **Cache** – the same image is answered from Postgres in about 0.003 s

## Results

Field-level F1 on the 100 CORD-v2 test receipts (item names, item prices, total):

| Model | F1 | Seconds per receipt |
|---|---|---|
| A: OpenCV + Tesseract + regex | 0.147 | 0.2 |
| B: Qwen2.5-VL 7B (Ollama, local) | **0.785** | 19.7 |
| C: Donut-base + LoRA (fine-tuned) | 0.767 | **1.0** |

Model C is almost as accurate as Model B and about **20× faster**, so it is the junior and B is the senior.

**Routing on 25 requests (my own test run):**

| Route | Requests | Avg seconds |
|---|---|---|
| Junior | 13 | 1.9 |
| Senior | 7 | 15.8 |
| Cache | 4 | 0.0 |
| Human (Ravi) | **1 (4%)** | 18.7 |

Cost estimate: about **$0.52** for 25 requests vs **$12.50** if Ravi typed all of them.
> These costs are assumptions, not measured bills: junior $0.0001, senior $0.002, human $0.50 (2 minutes at $15/hour).

## CI eval gate
Every push runs `docflow/eval_gate.py` on GitHub Actions against 50 CORD test receipts:
1. Scorer check – the answer key compared with itself must score 1.0
2. Math check – at least 40 of 50 answer keys must pass (43 do)
3. Model A F1 must stay at or above 0.13 (it scores 0.152)

I tested it with a deliberately broken change (`find_total` always returning `None`). F1 dropped to 0.100 and the build failed ❌.
Only Model A runs in CI, because Donut needs the 244 MB adapter and Qwen needs a GPU.

## What went wrong (and how I fixed it)
- **Qwen failed on 17 of 100 receipts** – large photos used more than its 4,096-token context. Shrinking images to 1024 px fixed every failure and raised F1 from **0.64 to 0.785**.
- **LoRA training stopped learning** (loss stuck at 4.6). A 3-receipt overfit test showed the new tag tokens' output weights were never trained. Adding `modules_to_save=["lm_head"]` fixed it: train loss fell to 0.03.
- **Overfitting** – best validation loss was 0.183 at epoch 3. It rose to 0.215 by epoch 8, and I kept the epoch-8 adapter. Early stopping would be the next improvement.

![Training loss](results/loss_curve.png)

## Limitations
- Trained and tested only on CORD-v2 (Indonesian restaurant receipts).
- The fingerprint misses a duplicate if a model reads one digit differently.
- In Docker the junior runs on CPU (about 3 s instead of 1 s), because Docker on a Mac cannot use the GPU.
- Ravi has no screen yet to correct receipts sent to him.
- Routing numbers come from a small test run, not real traffic.

## Run it
Needs Docker Desktop and [Ollama](https://ollama.com) with `ollama pull qwen2.5vl:7b`.
The LoRA adapter (`model/donut-lora`) is not in git. Train it with `notebooks/docflow-donut-training.ipynb`.

```bash
cp .env.example .env
docker volume create docflow-data
docker compose up --build
```

Open http://localhost:8501 and upload a receipt.

## Tech stack
Python 3.12 · PyTorch · Hugging Face Transformers + PEFT (LoRA) · Ollama · Pydantic · FastAPI · PostgreSQL 17 · Streamlit · Docker Compose · GitHub Actions