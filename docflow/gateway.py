import hashlib
import io
import time

from fastapi import FastAPI, UploadFile
from PIL import Image

from docflow import db, model_b, model_c
from docflow.checks import math_check

CONFIDENCE_MIN = 0.5
COST_USD = {"junior": 0.0001, "senior": 0.002, "human": 0.50, "cache": 0.0}

app = FastAPI(title="DocFlow AI")
conn = db.connect()
db.create_tables(conn)


def route(image):
    receipt, confidence = model_c.predict_with_confidence(image)
    junior_math = math_check(receipt)
    if confidence >= CONFIDENCE_MIN and junior_math:
        return receipt, "junior", confidence, junior_math, None, None

    try:
        senior_receipt = model_b.predict(image)
    except Exception as error:
        return receipt, "human", confidence, junior_math, None, "senior unavailable: " + str(error)[:100]

    senior_math = math_check(senior_receipt)
    if senior_math:
        return senior_receipt, "senior", confidence, junior_math, senior_math, None

    return senior_receipt, "human", confidence, junior_math, senior_math, "senior answer failed math check"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
def extract(file: UploadFile):
    start = time.time()
    raw = file.file.read()
    image_hash = hashlib.sha256(raw).hexdigest()

    cached = db.get_cached(conn, image_hash)
    if cached is not None:
        seconds = round(time.time() - start, 3)
        cached["cache_hit"] = True
        cached["checks"]["duplicate"] = True
        cached["seconds"] = seconds
        db.log_request(conn, image_hash, "cache", seconds, COST_USD["cache"], True)
        return cached

    image = Image.open(io.BytesIO(raw))
    receipt, handled_by, confidence, junior_math, senior_math, note = route(image)
    duplicate, receipt_id = db.check_and_register(conn, receipt, handled_by)
    seconds = round(time.time() - start, 2)

    response = {
        "handled_by": handled_by,
        "receipt": receipt.model_dump(),
        "checks": {
            "junior_confidence": round(confidence, 3),
            "junior_math_ok": junior_math,
            "senior_math_ok": senior_math,
            "duplicate": duplicate,
        },
        "receipt_id": receipt_id,
        "note": note,
        "cache_hit": False,
        "seconds": seconds,
    }

  
    db.save_cache(conn, image_hash, response)
    db.log_request(conn, image_hash, handled_by, seconds, COST_USD[handled_by], False)
    return response