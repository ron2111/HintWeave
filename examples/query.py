"""Encode a conversation with the published HintWeave ONNX export."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def encode(session, tokenizer, history, question):
    if not question.strip() or any("[SEP]" in turn for turn in [*history, question]):
        raise ValueError("Provide a nonempty question and omit reserved [SEP] markers.")
    prefix = "".join(turn + " [SEP] " for turn in history)
    encoding = tokenizer.encode(prefix + question)
    indices = [0, *range(max(1, len(encoding.ids) - 255), len(encoding.ids))]
    ids = np.array([[encoding.ids[i] for i in indices]], dtype=np.int64)
    inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids),
              "token_type_ids": np.zeros_like(ids)}
    states, = session.run(["last_hidden_state"], {i.name: inputs[i.name] for i in session.get_inputs()})
    mask = [encoding.special_tokens_mask[i] or encoding.offsets[i][1] > len(prefix) for i in indices]
    vector = states[0, np.asarray(mask, dtype=bool)].mean(axis=0)
    return vector / np.linalg.norm(vector)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("question")
    parser.add_argument("--history", nargs="*", default=[])
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    session = ort.InferenceSession(str(args.model / "onnx/int8/model.onnx"),
                                   providers=["CPUExecutionProvider"])
    print(json.dumps(encode(session, tokenizer, args.history, args.question).tolist()))
