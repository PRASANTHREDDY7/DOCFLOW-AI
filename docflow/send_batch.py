import io

import httpx
from datasets import load_dataset

API_URL = "http://127.0.0.1:8000/extract"


if __name__ == "__main__":
    test = load_dataset("naver-clova-ix/cord-v2", split="test")

    for i in range(20):
        buffer = io.BytesIO()
        test[i]["image"].convert("RGB").save(buffer, format="PNG")

        response = httpx.post(API_URL, files={"file": ("receipt.png", buffer.getvalue())}, timeout=300)
        result = response.json()
        print(i, result["handled_by"], result["seconds"], "s")