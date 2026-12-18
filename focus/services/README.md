# Services

Environments that need heavy, shared infrastructure get it from a service here.
Each service is a long-running server on its own (usually CPU) node, plus a small
client that rollout processes use. Ray rollout actors on many nodes all talk to the
same few servers, so warm state (Lean's Mathlib import, a retrieval index) loads
once per server, not once per actor.

| Service | Used by | Server | Client | Install (server side) |
|---|---|---|---|---|
| [`lean`](lean/README.md) | `focus.environments.minif2f` | `python -m focus.services.lean serve` | `RemoteBackend` (core deps) | `pip install 'focus[lean]'` + elan, ripgrep |
| [`browsecomp`](browsecomp/README.md) | `focus.environments.browsercomp_plus` | `retriever serve` | `focus.services.browsecomp.connect` | `pip install 'focus[browsecomp]'` |
| [`critic`](critic/README.md) | search's critic, any training backend | `accelerate launch -m focus.services.critic serve` (GPU) | `ServedCritic` (core deps) | `pip install 'focus[critic]'` |

```bash
pip install -e '.[lean]'                # Lean HTTP server
pip install -e '.[browsecomp]'          # BM25 retriever (client and server)
pip install -e '.[browsecomp-dense]'    # Qwen3-Embedding retriever; install torch first
pip install -e '.[services]'            # lean + browsecomp
```

A rollout node needs only the core install for Lean. For BrowseComp it needs
`focus[browsecomp]`, which provides the `retriever` client.

## Layout on a cluster

```
 rollout nodes (GPU, Ray actors)                    service nodes (CPU)
 ┌──────────────────────────────┐          ┌─────────────────────────────────┐
 │ actor ─ env ─ RemoteBackend ─┼── HTTP ──┼▶ lean serve  (W warm REPLs)  ×k │
 │ actor ─ env ─ SearchClient ──┼── HTTP ──┼▶ retriever serve (index + docs) │
 └──────────────────────────────┘          └─────────────────────────────────┘
```

- **Start services first**, then hand their URLs to the rollout driver. Clients check
  `/health` on start and fail fast if nothing is ready.
- **Budget concurrency end to end.** Each client throttles itself with `max_inflight`.
  Keep the sum over all actors at or below what the servers admit, so their queues
  never fill in normal operation.
- **Run servers in the cluster's private network.** They have no authentication.

## One failure rule for every service

A service failure must never reach the model as a tool result. If it did, the policy
would see an outcome that depends on cluster load, not on its action, and learn from
that noise. So both clients split errors in two:

| Kind | Examples | What happens |
|---|---|---|
| Model-facing | Lean refused the code, Lean timed out, bad search pattern | The tool returns it to the model as feedback |
| Infrastructure | Server down, retries exhausted, worker pool dead | The client raises (`LeanError`, `RetrieverUnavailable`); the env raises; the controller drops or requeues the rollout |

Both clients retry transient errors (connection resets, 5xx, 503 with
`Retry-After`) with jittered backoff before declaring an infrastructure failure.
