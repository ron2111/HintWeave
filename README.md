# HintWeave

**Conversational search for an existing MiniLM passage index.** Give the query encoder the conversation and the final question. It returns one 384-dimensional vector to search against your existing passage vectors.

[Model card and downloads](https://huggingface.co/rohan21s/hintweave) · [Evaluation report](reports/topiocqa-full-v20.json) · [Demo source](space/app.py) · [Contributing](CONTRIBUTING.md)

**v0.1.0** · V20 conversational query encoder · FP32 and INT8 ONNX · 384 dimensions

## Same question, different result

> **Earlier turn** “The printer has a paper jam.”
> **Question** “How do I clear it?”

| Input to HintWeave | First passage retrieved | Cosine |
|---|---|---:|
| “How do I clear it?” | Clear stored browser data | 0.420 |
| Earlier turn + question | Open the rear access door and remove the trapped sheet | 0.710 |

These results were measured locally with the INT8 candidate and the demo’s five original help passages.

## Full-collection evaluation

On TopiOCQA, many follow-up questions rely on an earlier turn to identify the subject. Here is what happens when the same encoder searches the same 25.7 million passages with and without that history.

| What the query encoder reads | FP32 Recall@10 | INT8 Recall@10 |
|---|---:|---:|
| Final question alone | 8.00% | 7.76% |
| Conversation and final question | **55.65%** | **55.49%** |

The evaluation covers all 2,514 official development turns. Recall@10 counts turns where the first publisher-labeled positive appears among the first ten results. Across three training seeds, the move from V17 to V20 improved full TopiOCQA Recall@10 by 1.27 percentage points on average and reduced held-out MTRAG Recall@10 by 0.35 points.

## Run on CPU

Run the library and CLI tests from a fresh clone. The examples use original fixtures and run without a model download.

```sh
git clone https://github.com/ron2111/hintweave.git
cd hintweave
cargo test --locked
cargo run --locked -- enrich examples/request.json checkpoints/weighted-recency.json
```

For learned retrieval, the [Python example](examples/query.py) runs the INT8 encoder with ONNX Runtime. The [demo](space/app.py) uses its normalized output to rank passages by dot product. Pair it with passage vectors from `sentence-transformers/all-MiniLM-L6-v2`.

To rank the demo passages with Python, run these commands in the cloned repository using Python 3.11 or newer.

```sh
python -m pip install -r space/requirements.txt
(cd space && python -c 'from app import search; print(search("The printer has a paper jam.", "How do I clear it?")[1][0])')
```

## Model details

The first public release uses V20, trained from MiniLM with seed 13. It reads up to 256 tokens, preserves the newest text on overflow, averages the question and special-token states, then normalizes the result. The training recipe uses TopiOCQA and MultiDoc2Dial with teacher scores over hard negatives. English conversational retrieval is the evaluated use case.

For a reproducible deployment, pin the release revision and choose one export. The FP32 and INT8 ONNX files implement the same query interface. The model card includes data notices and the release manifest records file hashes.
