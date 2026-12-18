# Critic service

Serves the critic's predictions to search and trains it on the targets search
produces, in one process group. Search scores through `ServedCritic`; a training loop
drives the step protocol. The Slime integration does so with
`make_rollout(..., critic=...)`. The Tinker loop does not drive it yet: its one-step
asynchrony would need the protocol to allow a step to open before the last one closes.

```
 search (any number of trees)          rank 0                     ranks 1..N-1
 ServedCritic ──HTTP──▶ FastAPI ──▶ one ordered worker ──broadcast──▶ follow()
                                     │  predict / train / save          │
                                     └──────── CriticLearner (Accelerate: FSDP2, DDP, or one GPU)
```

| Piece | File | Role |
|---|---|---|
| `ValueModel` | `learner.py` | Text backbone + zero-initialized scalar head on the last context token |
| `CriticLearner` | `learner.py` | Predict and train on token ids on every rank; shards them, keeps ranks in lockstep |
| `CriticService` | `service.py` | The step protocol; tokenizes on rank 0; one queue, one worker; merges concurrent predictions |
| server | `server.py` | HTTP front end on rank 0 (needs `focus[critic]`) |
| `ServedCritic` | `client.py` | A `focus.critic.Critic` over HTTP that drives the step protocol |
| `LearnerConfig` | `config.py` | The learner's settings and their CLI flags (no torch needed) |
| `CriticGroup`, `CriticWorker` | `ray_host.py` | The ranks as Ray actors on any placement group: whole GPUs on one or many nodes, or a share of a trainer's GPUs |

## The step protocol

A training run talks to the critic in steps, one per rollout step:

1. `begin_step(s)` opens step `s` and returns the version that scores it. It waits for
   training still queued, so step `s` is scored by the critic trained on step `s - 1`.
2. `predict(contexts)`: training is queued only when a step closes, so every
   prediction while `s` is open is scored by the same critic -- whichever client sends
   it. Once the protocol has begun, a prediction while no step is open is refused
   (`409`).
3. `end_step(s, records)` closes step `s` and queues training on its critic targets,
   returning at once. Under Slime this overlaps the actor's update. Bad records (a
   context too long, a target out of range) are refused (`400`) and leave the step
   open.

Once the critic has trained, steps must be consecutive. A run resumed at a step that
the critic's checkpoint does not precede is refused; resume the critic from the
matching `step_XXXXXX` checkpoint instead. Retried `begin_step`/`end_step` requests
are harmless. Warm-up rounds can use negative step numbers so that the first training
step is 0.

## The loss

With the default `--loss bce` the head outputs a logit and the prediction is its
sigmoid: a success probability, trained toward branch-mean returns, which must lie in
`[0, 1]`. `--loss mse` regresses the raw output on any finite target.

Each training step shuffles its records (seeded by step) into
`--optimizer-steps-per-step` minibatches. One optimizer step on minibatch `B` minimizes
exactly the mean `sum_{i in B} loss_i / |B|`, however the records are split across
micro-batches and ranks. Rank 0 tokenizes every context once, as its request arrives;
a step's training reuses the ids its predictions produced. `tests/services/test_critic_distributed.py` checks
that two ranks train exactly as one.

## 1. Install

On the **critic** node, after installing the torch build for its CUDA:

```bash
pip install -e '.[critic]'      # accelerate, fastapi, uvicorn
```

**Rollout** processes need only the core install: the client uses `httpx`.

## 2. Run

```bash
accelerate launch --config_file critic_fsdp2.yaml -m focus.services.critic serve \
    --model Qwen/Qwen3.5-4B --run-dir RUN/critic --port 8200 \
    --learning-rate 1e-6 --optimizer-steps-per-step 1 --save-interval 10
```

A single-GPU critic needs no Accelerate config: `python -m focus.services.critic
serve ...`. For FSDP2, either the Accelerate config sets `fsdp_version: 2`,
`mixed_precision: bf16`, and transformer-based auto-wrap, or `serve --fsdp
--mixed-precision bf16` does (Accelerate's other settings, such as the number of
processes, still come from `accelerate launch`). The model loads in float32, so the
optimizer keeps float32 master weights and bf16 rounding cannot swallow small
updates; the value head computes in float32 either way.

Across nodes, launch the same command on every node (`accelerate launch
--num_machines N --machine_rank i --main_process_ip <node 0> --main_process_port P
--num_processes <all GPUs> ...`); node 0's rank 0 serves HTTP.

Learner settings left unset keep `LearnerConfig`'s defaults. Context length:
`--max-length` (default 32768 tokens) refuses longer contexts with a `400`. Search
counts that as a scoring failure. `--max-tokens-per-microbatch` bounds
the padded tokens per forward pass.

## 3. Use

```python
from focus.services.critic import ServedCritic

collector = Collector(agent, critic=ServedCritic("http://critic-node:8200"), ...)
```

With Slime, `make_rollout(collector_for, critic=ServedCritic(...))` begins and ends a
critic step around every rollout step; collectors may build their own clients. Under
the FOCUS Slime driver, `SlimeCritic()` finds the critic wherever the driver placed it
(see below).

## Warm-up

Train the critic before the actor with `python -m focus.integrations.warmup
my_task:warmup --rounds K --trees N` (a `WarmUp`: the task's collector factory,
problems, a frozen actor served anywhere, and a `ServedCritic`). Its rounds are steps
`-K` to `-1`, so the trainer's step 0 follows without a gap.

## Hosting it under Slime

`python -m focus.integrations.slime train <Slime's args> --focus-critic PLACEMENT ...`
runs Slime's training loop -- synchronous, or 1-step async with `--focus-async` --
with the critic placed as asked:

| `--focus-critic` | GPUs | trains | loops |
|---|---|---|---|
| `dedicated` | its own Ray placement group: `--focus-critic-num-nodes` x `--focus-critic-num-gpus-per-node`, sharded with `--focus-critic-fsdp` | as each step closes, beside the actor | sync, 1-step async |
| `colocated` | the actor's, at 0.2 of each GPU beside the actor's 0.4 and the engines' 0.2 | in its own turn, after the actor, with engines and actor offloaded | sync |
| `external` | wherever you started `serve` (one GPU, `accelerate launch` across GPUs or nodes), at `--focus-critic-url` | as each step closes | sync, 1-step async |

Hosted critics take the learner flags with the `--focus-critic-` prefix
(`--focus-critic-model`, `--focus-critic-run-dir`, `--focus-critic-learning-rate`,
...). A colocated critic's sharded weights stay on the GPUs during rollout -- lower
`--sglang-mem-fraction-static` to make room -- and its optimizer state lives in CPU
memory between turns. The task module steps whichever critic the driver hosts with
`make_rollout(..., critic=SlimeCritic())`. The critic checkpoints with the actor,
under the same rollout id; resume both from the same step (`--focus-critic-resume
latest`).

In 1-step-async training the actor trains on rollout `r` while rollout `r + 1` is
collected; `begin_step(r + 1)` still waits for the critic's training on `r`, so the
critic is never stale -- only the actor is, by one update.

On a node shared with Ray, SGLang, and Megatron, their threads count against the
same per-user task limit as the critic's; raise the soft limit (`ulimit -Su 16384`)
before starting either, or the critic fails to start threads mid-rollout.

## Checkpoints

`--save-interval N` checkpoints every `N` trained steps to `RUN/critic/step_XXXXXX`
(Accelerate state, `meta.json`, tokenizer) and points `RUN/critic/latest` at it;
`POST /save` checkpoints on demand. Restart with `--resume latest` or
`--resume RUN/critic/step_XXXXXX`.

## Endpoints

| Method | Path | Body | Reply |
|---|---|---|---|
| POST | `/begin_step` | `{"step"}` | `{"version"}` |
| POST | `/predict` | `{"contexts"}` | `{"version", "values"}` |
| POST | `/end_step` | `{"step", "records": [{"context", "target"}]}` | `{"accepted", "duplicate"}` |
| POST | `/save` | `{"path"?}` | `{"path"}` |
| GET | `/status` | | step state, version, last training metrics, error |
| GET | `/health` | | `{"ok": true}` |

A failed training step stops the protocol: the next `begin_step` returns `500` with
the error, which `/status` also reports.
