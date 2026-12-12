const $ = id => document.getElementById(id);
const examples = [
  ["The printer has a paper jam.", "How do I clear it?"],
  ["My browser keeps old website data.", "How do I clear it?"],
  ["I borrowed a library book.", "How do I renew it?"],
];
$("example").onchange = event => {
  [$("history").value, $("question").value] = examples[event.target.selectedIndex];
};
const lines = text => text.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(`Could not load ${url} (HTTP ${response.status})`);
  return response.json();
}

try {
  const [ort, { Tokenizer }, release, defaults] = await Promise.all([
    import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs"),
    import("https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/dist/tokenizers.mjs"),
    json("./release.json"), json("./collection.json"),
  ]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
  const model = `https://huggingface.co/${release.model_id}/resolve/${release.version}/`;
  const base = `https://huggingface.co/${release.passage_encoder}/resolve/${release.passage_revision}/`;
  const tokenizer = new Tokenizer(await json(model + "tokenizer.json"), {});
  const sessions = new Map();
  async function session(url) {
    if (!sessions.has(url)) sessions.set(url, await ort.InferenceSession.create(url, {executionProviders:["wasm"]}));
    return sessions.get(url);
  }

  async function encode(network, history, question) {
    // The pinned BERT tokenizer wraps every string in CLS and SEP. Between turns
    // keep SEP as context, and pool only CLS, final question tokens and final SEP.
    const tail = [];
    for (const turn of history) tail.push(...tokenizer.encode(turn).ids.slice(1));
    const ids = tokenizer.encode(question).ids;
    const questionTail = ids.slice(1);
    const input = [ids[0], ...tail.concat(questionTail).slice(-255)];
    const dims = [1, input.length];
    const tensor = values => new ort.Tensor("int64", BigInt64Array.from(values, BigInt), dims);
    const feeds = {input_ids: tensor(input), attention_mask: tensor(input.map(() => 1)),
                   token_type_ids: tensor(input.map(() => 0))};
    const outputs = await network.run(Object.fromEntries(network.inputNames.map(name => [name, feeds[name]])));
    const states = outputs.last_hidden_state;
    const vector = new Float64Array(states.dims[2]);
    for (let i = 0; i < input.length; ++i) {
      if (i > 0 && i < input.length - questionTail.length) continue;
      for (let j = 0; j < vector.length; ++j) vector[j] += states.data[i * vector.length + j];
    }
    const norm = Math.hypot(...vector);
    return vector.map(value => value / norm);
  }

  $("collection").value = Object.keys(defaults).join("\n");
  $("status").textContent = "";
  $("run").disabled = false;
  $("search").onsubmit = async event => {
    event.preventDefault();
    $("run").disabled = true;
    $("alone").replaceChildren();
    $("context").replaceChildren();
    try {
      const turns = lines($("history").value);
      const question = $("question").value.trim();
      const passages = lines($("collection").value);
      if (!question || !passages.length || passages.length > 20) throw Error("Enter a question and 1–20 passages.");
      if ([...turns, question, ...passages].some(text => text.includes("[SEP]"))) throw Error("Use new lines between turns and remove reserved [SEP] markers.");
      $("status").textContent = "Loading the query encoder…";
      const query = await session(model + "onnx/int8/model.onnx");
      const vectors = [];
      for (const passage of passages) {
        if (Object.hasOwn(defaults, passage)) vectors.push(defaults[passage]);
        else {
          $("status").textContent = "Encoding custom passages with MiniLM…";
          vectors.push(await encode(await session(base + "onnx/model.onnx"), [], passage));
        }
      }
      async function rank(context, list) {
        const q = await encode(query, context, question);
        const scores = vectors.map((v, i) => ({i, score: v.reduce((sum, x, j) => sum + x * q[j], 0)}));
        for (const {i, score} of scores.sort((a,b) => b.score - a.score).slice(0,3)) {
          const item = document.createElement("li");
          item.textContent = passages[i];
          const value = document.createElement("small");
          value.textContent = `Cosine ${score.toFixed(3)}`;
          item.append(value);
          list.append(item);
        }
      }
      await rank([], $("alone"));
      await rank(turns, $("context"));
      $("status").textContent = `Searched ${passages.length} passages · higher cosine ranks first.`;
    } catch (error) {
      $("status").textContent = `Search failed: ${error.message}`;
    } finally {
      $("run").disabled = false;
    }
  };
} catch (error) {
  $("status").textContent = `Could not initialize the demo. Reload to retry. ${error.message}`;
}
