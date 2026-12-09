from docflow.schema import Item, Receipt

def to_facts(receipt):
    facts = []

    for item in receipt.items:
        facts.append("name: " + item.name)
        if item.price is not None:
            facts.append("price: " + item.price)

    if receipt.total is not None:
        facts.append("total: " + receipt.total)

    return facts

def score(predicted, truth):
    pred_facts = to_facts(predicted)
    true_facts = to_facts(truth)

    remaining = list(true_facts)
    correct = 0
    for fact in pred_facts:
        if fact in remaining:
            correct += 1
            remaining.remove(fact)

    if correct == 0:
        return 0.0, 0.0, 0.0

    precision = correct / len(pred_facts)
    recall = correct / len(true_facts)
    f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1
def average_f1(predictions, truths):
    total = 0
    for i in range(len(truths)):
        precision, recall, f1 = score(predictions[i], truths[i])
        total = total + f1
    return total / len(truths)
if __name__ == "__main__":
    from datasets import load_dataset
    from docflow.cord import to_receipt

    data = load_dataset("naver-clova-ix/cord-v2", split="train")
    text = data[0]["ground_truth"]

    truth = to_receipt(text)
    print("Same answer:", score(truth, truth))

    broken = to_receipt(text)
    broken.total = "999"
    broken.items = broken.items[:-1]
    print("Broken answer:", score(broken, truth))    
    test = load_dataset("naver-clova-ix/cord-v2", split="test")

    truths = []
    for row in test:
        truths.append(to_receipt(row["ground_truth"]))

    print("Perfect model:", average_f1(truths, truths))

    empty = []
    for row in test:
        empty.append(Receipt())

    print("Empty model:", average_f1(empty, truths))
