# Fault-Tolerant Browser Training

Open a link, and your browser tab joins a training run on its own GPU through WebGPU. Training keeps converging while tabs crash, close, join late, or run slowly.

Version 1 trains a small multilayer perceptron (784 → 128 → 10) on MNIST across many tabs, coordinated by one Go server, and measures how accuracy holds up as the failure rate rises.

> **Status:** milestone 5 of 8 done, 6 and 7 in progress. Many tabs train one model together,
> any of them can die at any moment, and the chaos harness does that unattended: a coordinator per
> run, Chromium tabs that join and die on a schedule, and a run folder left behind for every point
> measured. Milestone 6's reader and charts are written and checked against the committed run
> folders; what they still need is the E1-E5 sweep itself, a few hours of one GPU. Milestone 7's
> dashboard is live and watchable now ([how](#watch-a-run)); its done line is the 60-second video,
> which is not recorded yet. Per-milestone results are below.

## How it works

- **Synchronous rounds of local SGD (stochastic gradient descent).** Each worker trains one pass over a 600-image shard and sends back a weight delta. The coordinator averages the deltas, weighted by sample count and staleness.
- **Workers are disposable.** Heartbeats every 2 s, leases with expiry, and exactly-once results per shard mean a tab can die at any moment without losing more than its own shard or corrupting the model.
- **Rounds never stall.** A round closes once every shard returns, or at its deadline once a quorum has returned. Late updates are either dropped or down-weighted (`s(τ) = 1 / (1 + τ)`), and comparing the two is one of the experiments.
- **One state loop.** Inside the coordinator, a single goroutine owns all state and processes events from a channel, so there are no locks and every change is one logged event.

The full design, with rejected alternatives and the failure matrix, is in [docs/design.md](docs/design.md).

## Milestones

Eight milestones, from the [build plan](docs/design.md#two-week-timeline). Every result below comes
from a run that can be reproduced with the command next to it.

| # | What was built | Result |
|---|---|---|
| 1 | The design doc: protocol, failure matrix, timing defaults, and the rejected alternative for every decision | [docs/design.md](docs/design.md) |
| 2 | One tab trains MNIST: the coordinator loads and shards MNIST and serves it over HTTP; the worker decodes shards, trains 784→128→10 on its GPU and evaluates | **96.73%** test accuracy after 5 epochs, tensor count flat |
| 3 | Coordinator plus many tabs: the single-goroutine state loop with rounds, leases and weighted aggregation, the WebSocket worker protocol, test-set evaluation in Go, and JSON Lines run logs | 5 workers: **96.17%** after 15 epochs, **93.75%** after 5 ([why](#what-five-workers-cost)) |
| 4 | Failures enforced, not just described: a tab that stops heartbeating is hung up on after 6 s, and a lease that outlives the round deadline plus its grace is revoked; both put the shard back in the queue | 3 tabs, each killed mid-shard: **90.90%** after one epoch against **90.44%** undisturbed, 3 shards retrained, none lost ([detail](#what-a-tab-death-costs)) |
| 5 | The chaos harness: one coordinator per run, each tab a Chromium tab in its own context, and a kill schedule that closes every live tab with probability p/6 every 10 s and opens a replacement 5 s later | 3 tabs at 100% killed per minute: 4 deaths, every one replaced, **91.07%** after one epoch on real WebGPU, all 100 shards counted ([`runs/M5-3tabs-kill100-slow34x3-seed1`](runs/M5-3tabs-kill100-slow34x3-seed1)) |

Milestone 2: `cd worker && COORDINATOR_URL=http://localhost:8080 npx vitest run src/mnist.e2e.test.ts`
Milestone 3: `cd worker && COORDINATOR_URL=http://localhost:8080 npx vitest run src/multi.e2e.test.ts`
Milestone 4: `cd worker && COORDINATOR_URL=http://localhost:8080 npx vitest run src/chaos.e2e.test.ts`
Milestone 5: `make experiment E=M5` (90 s, needs a browser with WebGPU; `make install` first)

Both reproduce on the CPU backend under Node against a live coordinator, so they stand for the
protocol, the aggregation and the hyperparameters. A real tab reports the `webgpu` backend to the
coordinator, and the dashboard shows it per worker. The run folders behind the
numbers above are committed: [`runs/m3-5x15`](runs/m3-5x15) (5 workers, 15 epochs),
[`runs/m3`](runs/m3) (5 workers, 5 epochs) and [`runs/m3-control`](runs/m3-control) (1 worker).

### What five workers cost

Five workers reach the single tab's accuracy, but they need about three times the epochs:

| Setup | Rounds per epoch | Measured |
|---|---|---|
| 1 tab, training itself (milestone 2) | — | 96.73% after 5 epochs |
| 1 worker through the coordinator | 100 | 94.79% after 2 epochs (the control run) |
| 5 workers through the coordinator | 20 | 93.75% after 5 epochs; 96.17% after 15, past 95% during epoch 10 |

A round averages one delta per worker, so five workers update the model 20 times per epoch where one
worker updates it 100 times: the same number of epochs moves the weights less far. That this is the
averaging and not a bug in the aggregation is what the one-worker control run shows — driven through
the coordinator it reproduces milestone 2's trajectory (92.90% after one epoch, 94.79% after two,
against 95.92% after three in the tab), because with one worker each round applies one shard's delta
in full, which is exactly what a single tab did on its own.

The usual answer is to scale the learning rate with the worker count. The design doc fixes the rate
at 0.05 and makes wall-clock time to 95% an experiment (E2), so this is recorded here rather than
tuned away.

Both five-worker runs also exercised the fault-tolerance paths without being asked to: one round in
each closed at its deadline on a quorum, and the stragglers' results arrived afterwards, were carried
into the next round and down-weighted by `s(τ) = 1 / (1 + τ)` rather than thrown away.

### What a tab death costs

Milestone 4's done line is that closing a tab mid-round does not stop the run. Two runs of three
tabs over one epoch, one of them with each original tab killed while it was training a shard and a
replacement opened for it ([`runs/m4-chaos`](runs/m4-chaos),
[`runs/m4-control`](runs/m4-control)):

| | Undisturbed | 3 tabs killed mid-shard |
|---|---|---|
| Test accuracy after one epoch | 90.44% | 90.90% |
| Rounds in the epoch | 34 | 34 |
| Shards counted (of 100) | 100, once each | 100, once each |
| Assignments handed out | 103 | 106 |

A death costs the shard in flight and nothing else. The epoch completed either way, which is the
measurement that matters: an epoch is every shard returned once, so the three shards the killed
tabs were holding were requeued and trained by their replacements rather than quietly skipped. The
three extra assignments are exactly that wasted work, and the accuracy difference is noise at this
scale, not a cost.

Both deaths here are closed sockets, which the coordinator sees at once. The failure a socket
cannot report is a tab that answers nothing while holding its connection open; that one is caught
by the heartbeat timeout and covered by the coordinator's own tests
(`TestQuietTabIsHungUpOn`), because a correctly working client cannot imitate a frozen one.

Still to come: the E1–E5 sweep behind the charts (6), the demo video (7), and the write-up (8).

## Repository layout

```text
coordinator/          Go: state loop, leases, aggregation, eval, checkpoints
  cmd/coordinator/    main.go, flags, HTTP endpoints
  cmd/fetch-mnist/    one-off MNIST download into data/
  internal/state/     the state loop: rounds, leases, aggregation, epochs
  internal/transport/ WebSocket worker protocol, /status, the dashboard stream
  internal/protocol/  JSON messages, binary frame encode/decode, lease IDs
  internal/model/     flat weight layout (101,770 params), init, gonum eval
  internal/data/      MNIST loading and sharding
  internal/runlog/    events.jsonl and metrics.jsonl per run
worker/               TypeScript + Vite + TensorFlow.js (WebGPU backend)
dashboard/            React + Vite + Recharts
harness/              TypeScript + Playwright chaos runs
experiments/          plot.py, run configs E1–E5
runs/                 run logs (git-ignored, except runs used in this README)
docs/                 design doc, charts
```

## Getting started

Requirements: Go 1.24+, Node 22+, Python 3.10+, and a browser with WebGPU (recent Chrome or Edge).

```bash
make install   # npm and pip dependencies
make data      # download MNIST into data/ (47 MB, once)
make test      # Go unit tests + worker tests
make demo      # build everything and start the coordinator on :8080
make experiment E=E3
make plots                   # on Windows: make plots PYTHON=python
```

Then open <http://localhost:8080> and the tab joins the run: the coordinator assigns it one shard
per round, and closing the tab costs that shard and nothing else. `?slow=` (a per-step delay, in
ms, for imitating a weak device) and `?worker=` (a label for the logs) control the tab.

### Watch a run

The dashboard is one page, served by the coordinator at <http://localhost:8080/dashboard/>: a tile
per worker, test accuracy against elapsed time with a red tick at each death, and the run's totals
for shards revoked, updates dropped and late updates kept. It reads a snapshot a second over
`WS /ws/dashboard` and never sends anything back; there are no controls, by design.

```bash
make experiment E=demo   # 10 tabs, 30% of them killed per minute
```

Open the dashboard as soon as the run prints its URL. Tabs die about every ten seconds and
a replacement opens five seconds later, so the grid keeps turning red while the line keeps rising
towards the dashed single-tab baseline. The run stops at 95% or 20 epochs, whichever comes first,
which is about twenty minutes on one GPU; Ctrl-C ends it sooner and keeps the logs.

## Experiments

| ID | Question | Setup | Epochs | Main metric |
|---|---|---|---|---|
| E1 | What is the baseline? | 1 tab, no failures | 5 | Test accuracy after 5 epochs |
| E2 | Do more tabs train faster? | 1, 5, 10, 20 tabs | up to 40, stops at 95% | Wall-clock time to 95% |
| E3 | Does training survive failures? | 10 tabs, kill rate 0–50% per minute | 20 | Accuracy per epoch against E1 |
| E4 | Drop or down-weight stale updates? | 10 tabs, 30% kill rate, both strategies | 20 | Final accuracy; wasted shards |
| E5 | What do slow workers cost? | 10 tabs, 30% slowed 3× | 20 | Time to 95%; late updates accepted |

Three seeds each, reported as a mean with the range across the seeds. Each experiment runs with
`make experiment E=E3`, which expands its config ([`experiments/configs`](experiments/configs))
into one run per tab count, kill rate, strategy and seed, and leaves a folder in `runs/` per run
holding `events.jsonl`, `metrics.jsonl` and the configuration it ran with. `make plots` turns
those folders into the charts and into [`docs/results.md`](docs/results.md), and reads nothing
else: no result goes in this README unless a run folder backs it.

### Why the epoch counts differ

The design doc's five epochs are enough for one tab and for nobody else. The milestone 3 run
folders put 95% accuracy at about 180 **rounds** whatever the pool size, and a round averages one
delta per tab, so a pool of N tabs gets only 100/N rounds out of an epoch. One tab crosses 95% in
under two epochs; five need nine ([`runs/m3-5x15`](runs/m3-5x15) crossed during epoch 10); twenty
would need about thirty-six. Left at five epochs, three of E2's four points never reach the target
that E2 exists to measure, and the chart has one real point on it.

So E2 runs up to forty epochs and stops the moment a run reaches 95%, which is its metric and the
point past which it is only spending GPU time. E3, E4 and E5 run a fixed twenty with no early
stop, because they compare runs against each other at the same epoch: a run that stopped at the
target would show a shorter curve and a lower "final" accuracy than one that kept going. E1 keeps
its five, because the accuracy after five epochs is the baseline it is there to provide.

### What the numbers mean

A run ends with the harness closing every surviving tab, which logs a departure for each. Counting
those would put deaths and waste in runs that had neither, so deaths and waste count only what
happened while the pool was still alive, up to the last round that still had workers. On the
committed milestone 4 folders that reading gives the chaos run its three killed tabs and three
wasted shards, and its control run none of either, which is what those runs did.

**Wasted shards** are the assignments that cost a tab real work and produced nothing: results the
coordinator refused when they arrived, because the tab had disconnected, the lease was gone, the
shard was already done or the sanity check caught it, plus the updates the staleness rule discarded
inside the aggregation. `python experiments/plot.py --selfcheck` asserts all of this against the
run folders in the repository, and CI runs it on every push.

## Limitations

- The coordinator is a single point of failure; a crash pauses training until a manual restart from the last checkpoint.
- No defence against malicious workers; the sanity check only catches bugs.
- No privacy guarantee; workers see the data shards they are sent.
- Tested on one machine, not across real networks.
- Proven only on a ~100K-parameter model.
