---
license: apache-2.0
base_model: sentence-transformers/all-MiniLM-L6-v2
language: [en]
library_name: onnx
pipeline_tag: sentence-similarity
tags: [conversational-retrieval, conversational-search, query-encoder, onnx]
---
# HintWeave

**Conversational retrieval for the all-MiniLM-L6-v2 index you already have.** HintWeave encodes a conversation and its final question into one 384-dimensional query vector. Search it against your existing passage vectors: no re-indexing, no rewriting model, no GPU.

| **~10 ms** | **22.7M params** | **56.7% Recall@10** | **0** |
|:---:|:---:|:---:|:---:|
| per turn on a CPU | 91 MB, or 23 MB in int8 | on full TopiOCQA, 25.7M passages | passages to re-encode |

Version **v0.2.0** is experiment V21, seed 13. Code, examples and the interactive explainer: [github.com/ron2111/hintweave](https://github.com/ron2111/hintweave).

![Full TopiOCQA leaderboard: HintWeave V21 56.7 Recall@10 and 81.2 Recall@100, ahead of RETPO, ConvDR, LLM4CS and convANCE](https://raw.githubusercontent.com/ron2111/hintweave/v0.2.0/docs/assets/leaderboard.svg)

## Results

Full TopiOCQA, all 2,514 official development turns searched against 25.7M Wikipedia passages:

| What the query encoder reads | FP32 Recall@10 | INT8 Recall@10 | FP32 Recall@100 |
|---|---:|---:|---:|
| Final question alone | 8.00% | 8.11% | 15.04% |
| Conversation and final question | **56.68%** | **56.28%** | **81.19%** |

- Beats ConvDR (43.5), ChatGPT rewriting with LLM4CS (43.3) and a 7B rewriter with RETPO (49.6) with no language model in the loop. Published systems search their own indexes, so this is a reference, not a like-for-like comparison.
- On MTRAG, never used in training (777 tasks), Recall@10 .475 against .430 for a human-written rewrite of each question.
- Against v0.1.0 (V20), three training seeds gain 1.39 Recall@10 points on average on full TopiOCQA, with MTRAG level (+0.03).

## Usage

The ONNX exports return token states. Pool the question's tokens and normalize, as the [CPU example](https://github.com/ron2111/hintweave/blob/v0.2.0/examples/query.py) does:

```sh
hf download rohan21s/hintweave --revision v0.2.0 --local-dir hintweave-model
python examples/query.py hintweave-model "How do I clear it?" --history "The printer has a paper jam."
```

1. Join the history turns with ` [SEP] `, then append the question. Use up to 256 tokens and keep the newest text on overflow.
2. Average the hidden states of the question's tokens and the special tokens, then L2-normalize.
3. Score by dot product against passage vectors from `sentence-transformers/all-MiniLM-L6-v2`.

## Files

| File | Size | Use |
|---|---:|---|
| `model.safetensors`, `config.json` | 91 MB | PyTorch weights (BERT, 6 layers, 384 hidden) |
| `onnx/fp32/model.onnx` | 90 MB | ONNX Runtime, full precision |
| `onnx/int8/model.onnx` | 23 MB | ONNX Runtime, dynamic int8 |
| `tokenizer.json` | | MiniLM tokenizer |
| `release.json`, `SHA256SUMS` | | file digests for pinning |

## Training

The query tower starts from MiniLM-L6 and trains against frozen passage vectors with a cross-encoder teacher over hard negatives, for four epochs, on TopiOCQA and MultiDoc2Dial. The passage side is untouched. English conversational retrieval is the evaluated use case; other languages and other passage encoders need their own evaluation.

## Sources and attribution

- The query base and passage encoder are [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0.
- Training uses MultiDoc2Dial, including constructed follow-up examples, and TopiOCQA. MultiDoc2Dial lists CC BY 3.0. Underlying documents have their own terms. [MultiDoc2Dial](https://multidoc2dial.github.io/)
- TopiOCQA training uses the [original retriever training split](https://zenodo.org/records/6151011) listed as CC0 and [DPR retriever results](https://zenodo.org/records/6153434) listed as CC BY 4.0. The separate TopiOCQA dialogue distribution on Zenodo lists CC BY 4.0. The authors' GitHub and Hub distributions list CC BY-NC-SA 4.0. [Zenodo record](https://zenodo.org/records/6193037) · [Authors' repository](https://github.com/McGill-NLP/topiocqa)
- The teacher's starting checkpoint uses MS MARCO. Its data carries a research-use notice. [MS MARCO terms](https://microsoft.github.io/msmarco/Notice.html)
- MTRAG provided held-out evaluation data. [IBM MTRAG, Apache-2.0](https://github.com/IBM/mt-rag-benchmark)

The release contains query weights and runtime assets. Source passages, labels, and the training pipeline remain with their respective projects or in the research workspace.
