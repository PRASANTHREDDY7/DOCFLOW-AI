import json
from datasets import load_dataset
from docflow.schema import Item, Receipt
def to_receipt(text):
    answer = json.loads(text)["gt_parse"]
    menu = answer["menu"]
    if type(menu) == dict:
        menu = [menu]
    
    items = []
    for m in menu:
        items.append(Item(name=m["nm"], price=m.get("price")))

    total = answer["total"].get("total_price")

    return Receipt(items=items, total=total)


if __name__ == "__main__":
    data = load_dataset("naver-clova-ix/cord-v2", split="train")

    for i in range(5):
        receipt = to_receipt(data[i]["ground_truth"])
        print(receipt)