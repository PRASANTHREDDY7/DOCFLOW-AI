import io
import json
import time

import ollama
from datasets import load_dataset

from docflow.cord import to_receipt
from docflow.evaluate import average_f1
from docflow.schema import Receipt

MODEL = "qwen2.5vl:7b"

PROMPT = """Read this receipt and return JSON.
- items: every item bought. name = item name only (no quantity), quantity = how many, price = item price
- total: the final total amount exactly as printed
Copy the text exactly as printed. Do not change the number format."""
def to_bytes(image):
    image = image.copy()
    image.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()
def predict(image):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": PROMPT, "images": [to_bytes(image)]},
        ],
        format=Receipt.model_json_schema(),
        options={"temperature": 0},
    )
    return Receipt.model_validate_json(response.message.content)

if __name__ == "__main__":
    test = load_dataset("naver-clova-ix/cord-v2", split="test")

    truths = []
    predictions = []
    failed = 0

    start = time.time()
    for i in range(len(test)):
        truths.append(to_receipt(test[i]["ground_truth"]))
        try:
            predictions.append(predict(test[i]["image"]))
        except Exception:
            predictions.append(Receipt())
            failed = failed + 1
        print("done", i + 1, "/", len(test))
    seconds = time.time() - start

    f1 = average_f1(predictions, truths)
    per_receipt = seconds / len(test)

    print("Model B F1:", round(f1, 3))
    print("Seconds per receipt:", round(per_receipt, 2))
    print("Failed:", failed)

    result = {
        "model": "B: Qwen2.5-VL 7B (Ollama, local)",
        "receipts": len(test),
        "f1": f1,
        "seconds_per_receipt": per_receipt,
        "failed": failed,
    }
    with open("results/model_b.json", "w") as f:
        json.dump(result, f, indent=2)