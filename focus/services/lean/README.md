# Lean service

Checks Lean 4 code, verifies proofs, and searches Mathlib, for every rollout at once.
Used by `focus.environments.minif2f`.

```
 RemoteBackend ──HTTP──▶ server (FastAPI, one event loop)
 (any number of            ├── LeanPool: W `repl` processes, each with the
  Ray actors)              │   header (e.g. `import Mathlib`) already loaded
                           ├── Verifier: compile → probe type + axioms
                           └── Mathlib: ripgrep / read over Mathlib/ sources
```

A check reuses a warm REPL, so it takes about a second rather than the 30-60 s of a
cold `import Mathlib`. Each request runs on a clean copy of the header environment,
so nothing one rollout declares is visible to another.

| Piece | File | Role |
|---|---|---|
| `LeanPool` | `pool.py` | Warm REPL processes; restart on timeout, crash, too many commands or too much memory; result cache |
| `Verifier` | `verify.py` | The reward check: screen → compile → probe (`theorem`, exact type, axioms ⊆ {propext, Classical.choice, Quot.sound}) |
| `Mathlib` | `mathlib.py` | ripgrep over `Mathlib/` only (excludes `Archive/`, which holds olympiad solutions) |
| `LeanBackend` | `backend.py` | The contract environments use; `LocalBackend` runs it in-process |
| server | `server.py` | HTTP front end over a `LocalBackend` (needs `focus[lean]`) |
| `RemoteBackend` | `client.py` | The contract over HTTP: several servers, least-busy routing, retries, picklable |

## 1. Install

On **server** nodes:

```bash
pip install -e '.[lean]'                    # fastapi, uvicorn
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh -s -- -y --default-toolchain none
# ripgrep (`rg`) must be on PATH for Mathlib search
```

**Rollout** nodes need only the core install: the client uses `httpx`.

## 2. Build a project (once, on shared storage)

The server serves one built Lake project and a `repl` binary built with the **same
toolchain**. For miniF2F:

```bash
mkdir -p data && cd data
git clone https://github.com/google-deepmind/miniF2F.git minif2f
cd minif2f
# On RHEL-family nodes, Mathlib's bundled curl cannot find the CA store:
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
lake exe cache get                            # ~5 GB of prebuilt Mathlib
lake build MiniF2F.ProblemImports
cd ..
TAG=$(cut -d: -f2 minif2f/lean-toolchain)     # e.g. v4.27.0
git clone --depth 1 --branch "$TAG" https://github.com/leanprover-community/repl.git repl
(cd repl && lake build)                       # -> repl/.lake/build/bin/repl
```

If every download fails with `error:16000069:STORE routines::unregistered scheme`,
`SSL_CERT_FILE` was not set.

## 3. Run

### In-process (one process, one node)

For tests, evaluation scripts, and single-node runs:

```python
from focus.environments.minif2f import local_backend

async with local_backend(
    Path("data/minif2f"), Path("data/repl/.lake/build/bin/repl"), workers=16
) as lean:
    ...
```

### As a server (Ray rollouts across nodes)

```bash
python -m focus.services.lean serve \
    --project data/minif2f --repl data/repl/.lake/build/bin/repl \
    --header-object focus.environments.minif2f:HEADER \
    --workers 64 --host 0.0.0.0 --port 8100 \
    --stage /tmp/focus-lean
```

| Flag | Default | Meaning |
|---|---|---|
| `--header-object` / `--header-file` | `import Mathlib` | Lean every request runs on top of. Clients check its SHA-256 at start, so a server with the wrong header is rejected. |
| `--workers` | CPUs − 2 | REPL processes. Each is single-threaded and holds a few GB of private memory; Mathlib's ~5 GB of `.olean` files are memory-mapped and shared. |
| `--timeout` | 60 | Seconds per request. On timeout the worker is killed and replaced, because the REPL cannot cancel a command. |
| `--max-inflight` | 4 × workers | Requests admitted at once; the rest wait. |
| `--admission-timeout` | 30 | How long a request waits for admission before a 503 with `Retry-After`. |
| `--max-commands` / `--max-rss-mb` | 256 / 16000 | Recycle a worker after this many requests or this much memory. |
| `--stage DIR` | off | Copy the project and REPL to node-local disk first (rsync, incremental). Use it on clusters, so that N nodes don't all read Mathlib from shared storage at once. |

Startup imports the header in every worker, which takes about a minute. `/health`
returns 503 until the pool is ready, and clients wait for it.

**Sizing.** A check takes about 1 s; a model turn usually takes 10-30 s. Workers
needed ≈ rollouts in flight × checks per turn × seconds per check ÷ seconds per turn.
For example, 512 rollouts × 1 × 1 s ÷ 20 s ≈ 26 workers. Add spares: early RL
policies write slow proofs, and each timeout costs a worker restart.

**On this cluster**, run a server inside an existing allocation or as a batch job:

```bash
srun --jobid=<JOBID> --overlap --mem=0 --cpu-bind=none \
    python -m focus.services.lean serve ... --host 0.0.0.0 --port 8100
# or: sbatch a script that runs the same command
```

### Connecting rollouts

```python
from focus.environments.minif2f import remote_backend, build_world, RunConfig

lean = remote_backend(["http://cpu-a:8100", "http://cpu-b:8100"], max_inflight=32)
# Ship `lean` to Ray actors as-is: only its configuration is pickled, and each actor
# opens its own connections on first use.

# inside an actor's event loop:
async with lean:  # health + header check, then reuse
    world = build_world(problem, lean, RunConfig(policy=policy))
    rollout = await world.agent.run_from(world.prompt, workspace=world.workspace)
```

`max_inflight` is per actor. Keep actors × `max_inflight` at or below the sum of the
servers' `--max-inflight`. Requests go to the least-busy server. A server that fails
cools down for 10 s while requests go elsewhere.

### Checking statements before training

```bash
python experiments/minif2f_rollouts.py --prepare-only --lean-url http://cpu-a:8100
```

This elaborates every reference statement once. It catches a dataset parse error
before any rollout depends on it, and fills the servers' reference cache.

## Endpoints

| | Body → response |
|---|---|
| `GET /health` | `{status, header_sha256, pool, inflight}`; 503 while starting |
| `GET /metrics` | request, error and latency counters |
| `POST /check` | `{code}` → `{status: "ok", result}` or `{status: "timeout", message}` |
| `POST /verify` | `{name, statement, code}` → `{passed, reason, result}` |
| `POST /prepare` | `{theorems: [{name, statement}]}` → `{failures: {name: error}}` |
| `POST /search` | `{pattern, path?}` → `{text}` |
| `POST /read` | `{path, start?, lines?}` → `{text}` |

Errors are `{error, message}`: `refused` (422) and `search` (400) are model-facing;
`overloaded`/`not_ready` (503) and `lean`/`internal` (500) are retried by the client.

## What a pass guarantees, and what it doesn't

`verify` passes only if all of these hold:
- The code clears the screen: no `sorry`/`admit`, no `#eval`/`run_cmd`, macros,
  notation, `axiom`, `unsafe`, `debug.*` or `native_decide`.
- It compiles, and the kernel checks every declaration.
- The named theorem's elaborated type equals the reference statement's, up to
  renaming of bound variables (renaming a hypothesis states the same theorem).
- It uses only standard axioms.

That makes a fast per-rollout reward, about 1 s per proof. It is not an adversarial
proof checker. For published numbers, re-check passing proofs with
[leanprover/comparator](https://github.com/leanprover/comparator) or `lean4checker`.

The screen also isn't an OS sandbox. For long unattended RL runs, run servers as an
unprivileged user without outbound network access.

## Tests

```bash
pytest tests/services/test_lean_service.py            # HTTP layer, no Lean needed
pytest tests/environments/test_minif2f_lean.py        # real REPL; needs the build above
```
