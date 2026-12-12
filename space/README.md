---
title: HintWeave conversational search
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
models:
  - rohan21s/hintweave
  - sentence-transformers/all-MiniLM-L6-v2
short_description: Search passages with and without conversation history
license: apache-2.0
---
Compare two searches over the same five original help passages or your own collection.
The released INT8 query encoder runs locally in the browser with ONNX Runtime Web.
Custom passages use the frozen MiniLM passage encoder. See the [model card](https://huggingface.co/rohan21s/hintweave).
