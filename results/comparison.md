| Model | F1 | Seconds per receipt | Failed |
|---|---|---|---|
| A: OpenCV + Tesseract + regex | 0.147 | 0.2 | 0 |
| B: Qwen2.5-VL 7B (Ollama, local) | 0.785 | 19.71 | 0 |
| C: Donut-base + LoRA (fine-tuned on CORD-v2 train) | 0.767 | 1.0 | 0 |
