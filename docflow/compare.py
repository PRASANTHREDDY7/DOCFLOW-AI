import json

MODELS = ["model_a", "model_b", "model_c"]


if __name__ == "__main__":
    lines = []
    lines.append("| Model | F1 | Seconds per receipt | Failed |")
    lines.append("|---|---|---|---|")

    for name in MODELS:
        with open("results/" + name + ".json") as f:
            result = json.load(f)

        f1 = str(round(result["f1"], 3))
        speed = str(round(result["seconds_per_receipt"], 2))
        failed = str(result.get("failed", 0))

        lines.append("| " + result["model"] + " | " + f1 + " | " + speed + " | " + failed + " |")

    table = "\n".join(lines)
    print(table)

    with open("results/comparison.md", "w") as f:
        f.write(table + "\n")