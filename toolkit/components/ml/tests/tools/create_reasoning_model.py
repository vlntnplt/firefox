#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.


import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "../browser/data/Mozilla/test-llama/main/reasoning.gguf"

CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think></think>' }}"
    "{%- else %}"
    "{{- '<think>' }}"
    "{%- endif %}"
    "{%- endif %}"
)

SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]

TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_BYTE = 6

EMBEDDING_LENGTH = 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf_py", type=Path, help="gguf-py of a llama.cpp checkout")
    args = parser.parse_args()
    sys.path.insert(0, str(args.gguf_py))
    import gguf

    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{byte:02X}>" for byte in range(256)]
    token_types = [TOKEN_TYPE_UNKNOWN, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL]
    token_types += [TOKEN_TYPE_BYTE] * 256
    tokens += SPECIAL_TOKENS
    token_types += [TOKEN_TYPE_CONTROL] * len(SPECIAL_TOKENS)

    def token(text):
        return tokens.index(text) if text in tokens else 3 + ord(text)

    chain = [
        ([], "a"),
        (["<think>"], "t"),
        (["t"], "</think>"),
        (["a", "b"], "</s>"),
    ]
    embeddings = np.zeros((len(tokens), EMBEDDING_LENGTH), dtype=np.float32)
    embeddings[:, 0] = 1
    output = np.zeros((len(tokens), EMBEDDING_LENGTH), dtype=np.float32)
    for state, (members, generated) in enumerate(chain):
        for member in members:
            embeddings[token(member)] = 0
            embeddings[token(member), state] = 1
        output[token(generated), state] = 30

    writer = gguf.GGUFWriter(OUTPUT, "llama")
    writer.add_name("reasoning-test")
    writer.add_context_length(512)
    writer.add_embedding_length(EMBEDDING_LENGTH)
    writer.add_block_count(1)
    writer.add_feed_forward_length(EMBEDDING_LENGTH)
    writer.add_head_count(1)
    writer.add_head_count_kv(1)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(EMBEDDING_LENGTH)
    writer.add_vocab_size(len(tokens))
    writer.add_tokenizer_model("llama")
    writer.add_tokenizer_pre("default")
    writer.add_add_space_prefix(False)
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_token_types(token_types)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)
    writer.add_chat_template(CHAT_TEMPLATE)

    ones = np.ones(EMBEDDING_LENGTH, dtype=np.float32)
    zeros = np.zeros((EMBEDDING_LENGTH, EMBEDDING_LENGTH), dtype=np.float32)
    writer.add_tensor("token_embd.weight", embeddings)
    writer.add_tensor("blk.0.attn_norm.weight", ones)
    for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        writer.add_tensor(f"blk.0.{name}.weight", zeros)
    writer.add_tensor("blk.0.ffn_norm.weight", ones)
    for name in ("ffn_gate", "ffn_up", "ffn_down"):
        writer.add_tensor(f"blk.0.{name}.weight", zeros)
    writer.add_tensor("output_norm.weight", ones)
    writer.add_tensor("output.weight", output)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
