# BrowseComp-Plus retrieval

The search corpus behind `focus.environments.browsercomp_plus`: about 100K web
documents with BM25 and Qwen3-Embedding indexes. The service is the `retriever`
package from
[zipJiang/browsecomp-plus-retriever](https://github.com/zipJiang/browsecomp-plus-retriever),
pinned by commit in this repo's extras. This folder holds the FOCUS side:
`connect()` and these setup notes. The retriever's own docs cover internals and
benchmarks: [serving](https://github.com/zipJiang/browsecomp-plus-retriever/blob/main/docs/serve.md),
[data](https://github.com/zipJiang/browsecomp-plus-retriever/blob/main/docs/data.md).

## 1. Install

```bash
pip install -e '.[browsecomp]'            # BM25 via the Lucene-exported index; no JVM
# Dense (Qwen3-Embedding) instead: install torch for the node's CUDA first
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[browsecomp-dense]'
```

Rollout nodes need `focus[browsecomp]` too: the client class comes from the same
package.

## 2. Download data (once, on shared storage)

```bash
export HF_HOME=/path/with/space/.cache/huggingface
cd data && mkdir -p browsecomp && cd browsecomp
retriever download corpus                       # 1.7 GB; needed for document text
retriever download index bm25s-lucene           # 787 MB, private HF repo (needs access)
# or a dense index:
retriever download index qwen3-embedding-0.6b   # 393 MB (also 4b, 8b)
```

`bm25s-lucene` reproduces the paper's Lucene BM25 scores without a JVM. It is in a
private Hugging Face repo, so `huggingface-cli login` with an account that has
access. If you don't have access, build an index from the corpus instead with
`retriever build bm25s`. Scores will be close to Lucene's but not identical.

## 3. Serve

```bash
retriever serve -i indexes/bm25s-lucene --corpus corpus --host 0.0.0.0 --port 8000
```

`--corpus` is required. The environment fetches document text through `/documents`,
which only exists when a corpus is given. `--print-config` (on by default) prints
the resolved worker, batching and admission settings at start. Readiness is
`GET /health`.

On this cluster, start it inside an allocation (`srun --jobid=<JOBID> --overlap ...`)
or with `sbatch`, on a CPU node near the rollout nodes. A BM25 worker holds about
1 GB, and a 4-worker pool already serves thousands of queries per second, so one
server is usually enough.

## 4. Connect rollouts

```python
from focus.environments.browsercomp_plus import RetrievalArchive, make_agent
from focus.services.browsecomp import connect

async with connect("http://retriever-node:8000", max_inflight=32) as client:
    archive = RetrievalArchive(client)  # one archive per rollout
    agent = make_agent(policy, archive=archive)
    rollout = await agent.run_from(question)
    archive.save("trace.json.gz")  # optional: exact offline replay
```

- **One client per actor event loop.** `SearchClient` opens its connection pool in
  `async with`, so construct it inside each Ray actor; don't pickle a live one. The
  URL and settings are all an actor needs.
- **Budget `max_inflight`.** Keep actors × `max_inflight` at or below the server's
  `--max-inflight`, so its queue never fills and 503s don't occur in normal operation.
- **Failures.** When retries run out the client raises `RetrieverUnavailable`.
  `RetrievalArchive` records it and the environment raises "discard/requeue trace",
  so the model never sees a retrieval outage.
- **Replay without a server.** `RetrievalArchive.load(path)` serves a saved trace
  from its recorded observations; a lookup that isn't in the trace fails closed.
