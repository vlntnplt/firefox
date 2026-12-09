#!/usr/bin/env python3
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""Regenerates the Mozilla/test-embedder fixture.

A tiny random BERT checkpoint is written as an f32 GGUF, together with the
PyTorch embeddings of a fixed set of texts as an independent reference: each
text is cut to MAX_TOKENS by the model's own tokenizer, mean-pooled and scaled
to unit length.

Needs torch and transformers, and a llama.cpp checkout for
convert_hf_to_gguf.py:

    make_test_embedder.py --llama-cpp ~/src/llama.cpp
    ./mach lint --fix <the reference it wrote>
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertModel

SOURCE_MODEL = "hf-internal-testing/tiny-random-bert"
SOURCE_REVISION = "main"

MAX_TOKENS = 32

HERE = Path(__file__).resolve().parent
OUT = HERE / "../browser/data/Mozilla/test-embedder/main"

TEXTS = [
    "hello world",
    "The Quick Brown Fox",
    "a",
    "",
    " ",
    "?!...",
    "où est la bibliothèque",
    "Straße über Größe",
    "привет мир",
    "مرحبا بالعالم",
    "firefox is a web browser, made by mozilla!",
    "https://www.mozilla.org/en-US/firefox/new/?utm_source=test",
    "tabs [SEP] and [MASK] tokens",
    "  spaces   and\ttabs\n",
    "日本語 text",
    "emoji 🦊 and 👩\u200d💻",
    "3.14159 and 1,000,000",
    "unknownwordthatisnotinthevocabulary",
    # Past MAX_TOKENS.
    " ".join(["firefox keeps your browsing private"] * 5),
    " ".join(["the quick brown fox jumps over the lazy dog"] * 80),
]


def convert_to_gguf(llama_cpp, checkpoint, outfile):
    sys.path.insert(0, str(llama_cpp))
    import conversion.base
    import convert_hf_to_gguf

    # The converter only knows published tokenizers by hash; WordPiece ignores
    # the pre-tokenizer name it derives from it.
    conversion.base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "bert-bge"
    argv = sys.argv
    sys.argv = [
        "convert_hf_to_gguf.py",
        str(checkpoint),
        "--outtype",
        "f32",
        "--outfile",
        str(outfile),
    ]
    try:
        convert_hf_to_gguf.main()
    finally:
        sys.argv = argv


def embed(model, tokenizer, text):
    ids = tokenizer(text, truncation=True, max_length=MAX_TOKENS)["input_ids"]
    with torch.no_grad():
        hidden = model(input_ids=torch.tensor([ids])).last_hidden_state[0]
    pooled = hidden.mean(dim=0).double()
    pooled /= pooled.norm()
    return {
        "text": text,
        "tokens": len(ids),
        "embedding": [float(f"{v:.8g}") for v in pooled.float().tolist()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-cpp", required=True, type=Path)
    args = parser.parse_args()

    out = OUT.resolve()
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(SOURCE_MODEL, revision=SOURCE_REVISION)
    model = BertModel.from_pretrained(
        SOURCE_MODEL, revision=SOURCE_REVISION, add_pooling_layer=False
    )
    model.eval()

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        convert_to_gguf(args.llama_cpp, checkpoint, out / "test-embedder.F32.gguf")
    reference = {
        "source": f"{SOURCE_MODEL}@{SOURCE_REVISION}",
        "generator": "toolkit/components/ml/tests/tools/make_test_embedder.py",
        "dimension": model.config.hidden_size,
        "maxTokens": MAX_TOKENS,
        "examples": [embed(model, tokenizer, text) for text in TEXTS],
    }
    with open(out / "test-embedder.reference.json", "w", encoding="utf-8") as f:
        json.dump(reference, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
