import json
import re
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import DonutProcessor, VisionEncoderDecoderConfig, VisionEncoderDecoderModel

from docflow.cord import to_receipt
from docflow.evaluate import average_f1
from docflow.schema import Item, Receipt

BASE = "naver-clova-ix/donut-base"
ADAPTER = "model/donut-lora"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

processor = DonutProcessor.from_pretrained(ADAPTER)

config = VisionEncoderDecoderConfig.from_pretrained(BASE)
config.encoder.image_size = [1280, 960]
config.decoder.max_length = 512

model = VisionEncoderDecoderModel.from_pretrained(BASE, config=config)
model.decoder.resize_token_embeddings(len(processor.tokenizer))
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids("<s_receipt>")

model = PeftModel.from_pretrained(model, ADAPTER)
model.to(DEVICE)
model.eval()


def tags_to_receipt(text):
    items = []
    for block in re.findall(r"<s_item>(.*?)</s_item>", text):
        name = re.search(r"<s_name>(.*?)</s_name>", block)
        price = re.search(r"<s_price>(.*?)</s_price>", block)
        if name:
            if price:
                items.append(Item(name=name.group(1).strip(), price=price.group(1).strip()))
            else:
                items.append(Item(name=name.group(1).strip()))

    total = re.search(r"<s_total>(.*?)</s_total>", text)
    if total:
        return Receipt(items=items, total=total.group(1).strip())
    return Receipt(items=items)


def predict_with_confidence(image):
    pixel_values = processor(image.convert("RGB"), return_tensors="pt").pixel_values.to(DEVICE)
    start = torch.tensor([[model.config.decoder_start_token_id]]).to(DEVICE)

    with torch.no_grad():
        output = model.generate(
            pixel_values=pixel_values,
            decoder_input_ids=start,
            max_length=512,
            output_scores=True,
            return_dict_in_generate=True,
        )

    lowest = 1.0
    for step in range(len(output.scores)):
        probs = torch.softmax(output.scores[step][0], dim=-1)
        chosen = output.sequences[0][step + 1]
        p = probs[chosen].item()
        if p < lowest:
            lowest = p

    text = processor.tokenizer.decode(output.sequences[0])
    return tags_to_receipt(text), lowest


def predict(image):
    receipt, confidence = predict_with_confidence(image)
    return receipt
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

    print("Model C F1:", round(f1, 3))
    print("Seconds per receipt:", round(per_receipt, 2))
    print("Failed:", failed)

    result = {
        "model": "C: Donut-base + LoRA (fine-tuned on CORD-v2 train)",
        "receipts": len(test),
        "f1": f1,
        "seconds_per_receipt": per_receipt,
        "failed": failed,
    }
    with open("results/model_c.json", "w") as f:
        json.dump(result, f, indent=2)