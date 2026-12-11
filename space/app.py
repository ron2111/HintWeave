from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from query import encode

ROOT = Path(__file__).resolve().parent
PASSAGES = [
    "Printer paper jam: open the rear access door and gently remove the trapped sheet.",
    "Browser cache: clear stored website data from the privacy settings.",
    "Dishwasher drain blockage: clean the filter and inspect the drain hose.",
    "Printer network setup: connect the printer to Wi-Fi using the wireless setup menu.",
    "Overdue library notice: return or renew the borrowed item through your account.",
]


@lru_cache(maxsize=1)
def load():
    release = json.loads((ROOT / "release.json").read_text())
    def model_file(name):
        if os.environ.get("HINTWEAVE_MODEL_DIR"):
            return str(Path(os.environ["HINTWEAVE_MODEL_DIR"]) / name)
        return hf_hub_download(release["model_id"], name, revision=release["version"])

    base_path = os.environ.get("HINTWEAVE_PASSAGE_GRAPH") or hf_hub_download(
        release["passage_encoder"], "onnx/model.onnx", revision=release["passage_revision"])
    with open(base_path, "rb") as graph:
        if hashlib.file_digest(graph, "sha256").hexdigest() != release["demo_passage_graph_sha256"]:
            raise ValueError("Unexpected demo passage encoder digest")
    tok = Tokenizer.from_file(model_file("tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    base = ort.InferenceSession(base_path, providers=["CPUExecutionProvider"])
    passages = np.stack([encode(base, tok, [], text) for text in PASSAGES])
    query = ort.InferenceSession(model_file("onnx/int8/model.onnx"), providers=["CPUExecutionProvider"])
    return query, tok, passages


def search(history, question):
    session, tok, passages = load()
    def ranked(turns):
        scores = passages @ encode(session, tok, turns, question)
        return [[PASSAGES[i], round(float(scores[i]), 3)] for i in np.argsort(-scores)[:3]]
    return ranked([]), ranked(history.splitlines())


if __name__ == "__main__":
    gr.Interface(search, [gr.Textbox(label="Earlier turns, one per line", value="The printer has a paper jam."),
                          gr.Textbox(label="Final question", value="How do I clear it?")],
                 [gr.Dataframe(headers=["Passage", "Cosine"], label=label) for label in
                  ("Question alone", "With conversation history")], title="HintWeave").launch()
