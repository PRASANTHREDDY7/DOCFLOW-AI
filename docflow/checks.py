import re


def to_number(text):
    if text is None:
        return None
    digits = re.sub(r"[^0-9]", "", text)
    if digits == "":
        return None
    return int(digits)


def math_check(receipt):
    total = to_number(receipt.total)
    if total is None:
        return False

    items_sum = 0
    for item in receipt.items:
        price = to_number(item.price)
        if price is None:
            return False
        items_sum = items_sum + price

    if items_sum == 0:
        return False

    ratio = total / items_sum
    return 0.9 <= ratio <= 1.25


if __name__ == "__main__":
    from datasets import load_dataset
    from docflow.cord import to_receipt
    from docflow.schema import Item, Receipt

    good = Receipt(
        items=[Item(name="Hot Tea", price="44,000"), Item(name="Ice Kopi", price="32,000")],
        total="83,600",
    )
    bad = Receipt(
        items=[Item(name="Hot Tea", price="44,000"), Item(name="Ice Kopi", price="32,000")],
        total="7,600,000",
    )
    print("good:", math_check(good))
    print("bad:", math_check(bad))

    test = load_dataset("naver-clova-ix/cord-v2", split="test")
    passed = 0
    for row in test:
        if math_check(to_receipt(row["ground_truth"])):
            passed = passed + 1
    print("Answer keys passing:", passed, "/", len(test))