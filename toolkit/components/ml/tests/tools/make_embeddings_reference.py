#!/usr/bin/env python3
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""Regenerates the fp32 reference embeddings of the contextual embedding model.

Runs the fp32 ONNX export of the model under Python onnxruntime: each text is
cut to MAX_TOKENS by the model's own tokenizer, mean-pooled and scaled to unit
length.

Needs numpy, onnxruntime and tokenizers, and a checkout of the model with
tokenizer.json and onnx/model.onnx:

    make_embeddings_reference.py --model-dir <hub>/Xenova/all-MiniLM-L6-v2/main
    ./mach lint --fix <the reference it wrote>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_ID = "Xenova/all-MiniLM-L6-v2"

# What EmbeddingsGenerator.embedMany asks for.
MAX_TOKENS = 100

HERE = Path(__file__).resolve().parent
OUT = HERE / "../browser_models/data/embeddings_reference.json"

PARAGRAPH = (
    "Firefox is a free and open-source web browser developed by the Mozilla "
    "Foundation and its subsidiary, the Mozilla Corporation. It uses the Gecko "
    "rendering engine to display web pages, which implements current and "
    "anticipated web standards. Firefox is available for Windows, macOS and "
    "Linux, and its mobile versions are available for Android and iOS."
)

TEXTS = [
    # Page titles and descriptions, as a history index holds them.
    "How to bake sourdough bread at home - step by step recipe",
    "Easy weeknight pasta recipes with five ingredients",
    "The best hiking trails in the Swiss Alps",
    "Train timetable Paris to Lyon - SNCF Connect",
    "Python list comprehension tutorial with examples",
    "Rust ownership and borrowing explained",
    "MDN Web Docs: Array.prototype.map()",
    "Stack Overflow - How do I undo the most recent local commits in Git?",
    "Cheap flights to Tokyo in spring",
    "Weather forecast for Berlin this weekend",
    "Latest football scores and Premier League table",
    "How to change a flat bicycle tyre",
    "Symptoms of vitamin D deficiency",
    "Mortgage calculator - monthly repayments",
    "Review: the best noise cancelling headphones of the year",
    "Wikipedia - History of the Roman Empire",
    "Recette de la tarte Tatin traditionnelle",
    "Horaires des marées à Saint-Malo",
    "Die besten Wanderwege im Schwarzwald",
    "Bahnverbindungen von München nach Hamburg",
    "Receta de paella valenciana auténtica",
    "Ricetta della carbonara originale romana",
    "Receita de bacalhau à Brás",
    "Лучшие рецепты борща с фото",
    "Расписание электричек Москва — Тверь",
    "东京旅游攻略：必去景点和美食推荐",
    "如何学习Python编程入门教程",
    "東京から京都への新幹線の時刻表",
    "서울 맛집 추천 베스트 10",
    "أفضل الوجهات السياحية في المغرب",
    "दिल्ली से आगरा ट्रेन का समय",
    "Τα καλύτερα νησιά της Ελλάδας για διακοπές",
    # What a user types to find them.
    "sourdough recipe",
    "quick pasta dinner",
    "hiking in switzerland",
    "paris lyon train",
    "python list comprehension",
    "rust borrow checker",
    "javascript array map",
    "git undo last commit",
    "flights to japan",
    "berlin weather",
    "premier league results",
    "fix a bike puncture",
    "low vitamin d signs",
    "home loan payment calculator",
    "noise cancelling headphones",
    "roman empire history",
    "tarte tatin",
    "wandern schwarzwald",
    "receta paella",
    "рецепт борща",
    "东京旅游",
    "新幹線 京都",
    # Tokenizer and truncation edges.
    "a",
    "Firefox",
    "FIREFOX",
    "?!...",
    "  leading and trailing whitespace  ",
    "tabs\tand\nnewlines\r\nin the text",
    "https://www.mozilla.org/en-US/firefox/new/?utm_source=test&utm_medium=ref",
    "user@example.com wrote 3.14159 on 2024-02-29 at 23:59:59",
    "1,000,000 € ≈ $1.08M (±0.5%)",
    "emoji 🦊 🔥 and 👩\u200d💻 in a title",
    "naïve café déjà vu — “smart quotes” and em-dashes…",
    "Straße über Größe, Ærøskøbing and Łódź",
    "tabs [SEP] and [MASK] and [CLS] spelled out",
    "supercalifragilisticexpialidociousunknownwordthatisnotinthevocabulary",
    "the the the the the the the the",
    PARAGRAPH,
    # Past MAX_TOKENS.
    " ".join([PARAGRAPH] * 2),
    " ".join([PARAGRAPH] * 12),
]


def embed(session, tokenizer, text):
    ids = tokenizer.encode(text).ids
    feeds = {
        "input_ids": np.array([ids], dtype=np.int64),
        "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
        "token_type_ids": np.zeros((1, len(ids)), dtype=np.int64),
    }
    hidden = session.run(None, feeds)[0][0].astype(np.float64)
    pooled = hidden.mean(axis=0)
    pooled /= np.linalg.norm(pooled)
    return {
        "text": text,
        "tokens": len(ids),
        "embedding": [float(f"{v:.5g}") for v in pooled],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.no_padding()
    session = ort.InferenceSession(
        str(args.model_dir / "onnx" / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )

    reference = {
        "model": MODEL_ID,
        "dtype": "fp32",
        "generator": "toolkit/components/ml/tests/tools/make_embeddings_reference.py",
        "dimension": session.get_outputs()[0].shape[-1],
        "maxTokens": MAX_TOKENS,
        "examples": [embed(session, tokenizer, text) for text in TEXTS],
    }
    with open(OUT.resolve(), "w", encoding="utf-8") as f:
        json.dump(reference, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
