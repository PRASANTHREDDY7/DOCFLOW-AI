import json
import re
import time

import cv2
import numpy as np
import pytesseract
from datasets import load_dataset

from docflow.cord import to_receipt
from docflow.evaluate import average_f1
from docflow.schema import Item, Receipt

SKIP_WORDS = ["total", "tax", "cash", "change", "sub"]

def clean(image):
    pixels = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    black_white = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
    return black_white

def read_text(image):
    return pytesseract.image_to_string(clean(image), config="--psm 6")


def find_total(text):
    for line in text.split("\n"):
        low = line.lower()
        if "total" in low and "sub" not in low:
            numbers = re.findall(r"\d[\d,.]*", line)
            if len(numbers) > 0:
                return numbers[-1]
    return None

def find_items(text):
    items = []
    for line in text.split("\n"):
        low = line.lower()

        skip = False
        for word in SKIP_WORDS:
            if word in low:
                skip = True
        if skip:
            continue

        match = re.search(r"([A-Za-z][A-Za-z ]*[A-Za-z])\s+(\d[\d,.]*\d)", line)
        if match:
            items.append(Item(name=match.group(1), price=match.group(2)))

    return items


def predict(image):
    text = read_text(image)
    return Receipt(items=find_items(text), total=find_total(text))


if __name__ == "__main__":
    test = load_dataset("naver-clova-ix/cord-v2", split="test")

    truths = []
    for row in test:
        truths.append(to_receipt(row["ground_truth"]))

    predictions = []
    start = time.time()
    for row in test:
        predictions.append(predict(row["image"]))
    seconds = time.time() - start

    f1 = average_f1(predictions, truths)
    per_receipt = seconds / len(test)

    print("Model A F1:", round(f1, 3))
    print("Seconds per receipt:", round(per_receipt, 2))

    result = {
        "model": "A: OpenCV + Tesseract + regex",
        "receipts": len(test),
        "f1": f1,
        "seconds_per_receipt": per_receipt,
    }
    with open("results/model_a.json", "w") as f:
        json.dump(result, f, indent=2)