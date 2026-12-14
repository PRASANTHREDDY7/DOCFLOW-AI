import sys

from datasets import load_dataset

from docflow.checks import math_check
from docflow.cord import to_receipt
from docflow.evaluate import average_f1
from docflow.model_a import predict

RECEIPTS = 50
MIN_F1 = 0.13         
MIN_MATH_PASS = 40     

test = load_dataset("naver-clova-ix/cord-v2", split="test", streaming=True)

truths = []
predictions = []
for row in test:
    truths.append(to_receipt(row["ground_truth"]))
    predictions.append(predict(row["image"]))
    if len(truths) == RECEIPTS:
        break

failed = False

perfect = average_f1(truths, truths)
print("Gate 1 - scorer (answer key vs itself):", perfect)
if perfect != 1.0:
    print("  FAIL: scorer is broken")
    failed = True

math_pass = 0
for receipt in truths:
    if math_check(receipt):
        math_pass = math_pass + 1
print("Gate 2 - math check on answer keys:", math_pass, "/", RECEIPTS)
if math_pass < MIN_MATH_PASS:
    print("  FAIL: math check rejects too many good receipts")
    failed = True

f1 = average_f1(predictions, truths)
print("Gate 3 - Model A F1:", round(f1, 3), "(minimum", MIN_F1, ")")
if f1 < MIN_F1:
    print("  FAIL: Model A score dropped")
    failed = True

if failed:
    sys.exit(1)
print("PASS: all gates green")