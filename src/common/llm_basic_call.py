import csv
import os
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "llm"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "llm"

API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")


def call_llm(prompt: str) -> str:
    if not API_KEY:
        raise RuntimeError("Missing DEEPSEEK_API_KEY")

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 0.9,
        "stream": False,
    }

    response = requests.post(
        f"{BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def save_to_csv(results: list[tuple[str, str]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "prompt", "answer"])
        for index, (prompt, answer) in enumerate(results, 1):
            writer.writerow([index, prompt, answer])


def batch_call_save_results(
    prompts: list[str],
    output_path: Path = OUTPUT_DIR / "llm_results.csv",
) -> None:
    results = []
    for prompt in prompts:
        results.append((prompt, call_llm(prompt)))
    save_to_csv(results, output_path)
