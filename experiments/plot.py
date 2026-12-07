"""Regenerate every README chart from run folders.

Reads runs/<run-id>/metrics.jsonl and events.jsonl and writes PNGs to docs/.
No result goes in the README unless a run folder backs it.

    python experiments/plot.py --runs runs --out docs
    python experiments/plot.py --selfcheck     # derivations vs. published numbers

Every number here is derived from the coordinator's own log. The harness
measures nothing, so a chart can be rebuilt from a run folder alone, years
after the run, without the browser or the GPU that produced it.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

#: The accuracy E2 times, and the line the other experiments are read against.
TARGET = 0.95


class Run:
    """One run folder: what it was configured to do, and what it logged."""

    def __init__(self, path: Path):
        self.path = path
        self.run_id = path.name
        self.rounds = read_jsonl(path / "metrics.jsonl")
        self.events = read_jsonl(path / "events.jsonl")

        # Runs before milestone 5 have no config.json; they stay readable for
        # their own numbers but belong to no experiment.
        record = {}
        config = path / "config.json"
        if config.exists():
            record = json.loads(config.read_text(encoding="utf8")).get("run", {})
        self.experiment = record.get("experiment")
        self.tabs = record.get("tabs")
        self.kill_rate = record.get("killRate")
        self.strategy = record.get("strategy")
        self.slow_fraction = record.get("slowFraction", 0)
        self.slow_factor = record.get("slowFactor", 1)
        self.seed = record.get("seed")

    def __repr__(self) -> str:
        return "Run(%s)" % self.run_id

    @property
    def pool_closed_at(self) -> datetime:
        """When the run stopped having a pool of tabs at all.

        The harness ends a run by closing every surviving tab, which logs a
        worker_left for each. Those are not failures the experiment caused, so
        no chart may count them, and the boundary cannot simply be the last
        round: the coordinator keeps closing rounds after the tabs are gone, so
        in runs/m4-control three shutdown closes land before a final round whose
        pool was already empty. The last round that still had workers is the
        moment the pool was alive, which is what the filter wants.
        """
        alive = [r for r in self.rounds if r["workers"] > 0]
        return parse_ts((alive or self.rounds)[-1]["ts"])

    def mid_run(self, kind: str) -> list[dict]:
        """Events of one kind that happened while the run still had a pool."""
        last = self.pool_closed_at
        return [e for e in self.events if e["kind"] == kind and parse_ts(e["ts"]) <= last]

    @property
    def final_accuracy(self) -> float:
        return self.rounds[-1]["accuracy"]

    @property
    def epochs_done(self) -> int:
        return self.rounds[-1]["epoch"] + 1

    @property
    def deaths(self) -> int:
        """Tabs that died mid-run, whether the chaos schedule killed them or not."""
        return len(self.mid_run("worker_left"))

    def time_to(self, target: float = TARGET) -> float | None:
        """Seconds from the run's start to the first round at or above target."""
        for row in self.rounds:
            if row["accuracy"] >= target:
                return row["elapsedSecs"]
        return None

    def epoch_to(self, target: float = TARGET) -> int | None:
        for row in self.rounds:
            if row["accuracy"] >= target:
                return row["epoch"] + 1
        return None

    @property
    def accuracy_by_epoch(self) -> list[tuple[int, float]]:
        """Accuracy once each epoch had finished, as (epochs completed, accuracy).

        The last round of an epoch carries that epoch's final accuracy, and the
        log numbers epochs from zero, so epoch 0's last round is "after one
        epoch" -- the reading that reproduces the README's 92.90%.
        """
        by_epoch = {}
        for row in self.rounds:
            by_epoch[row["epoch"] + 1] = row["accuracy"]
        return sorted(by_epoch.items())

    @property
    def wasted_shards(self) -> int:
        """Assignments that cost work and produced no accepted update.

        Two disjoint sources, so neither is counted twice: a result_rejected
        event covers every result the coordinator refused on arrival (its tab
        disconnected, its lease was gone, its shard was already done, or the
        sanity check caught it), and metrics' `stale` covers the updates the
        staleness rule discarded inside the aggregation, which log no event.
        """
        return len(self.mid_run("result_rejected")) + sum(r["stale"] for r in self.rounds)

    @property
    def late_accepted(self) -> int:
        """Updates that arrived a round late and still reached the model.

        A late update is one whose base version is behind the round closing it.
        `drop` refuses them all; `down-weight` keeps those within max-staleness
        at s(t) = 1/(1+t), so the difference between the two is E4's question.
        """
        late = [e for e in self.mid_run("result") if e.get("staleness", 0) > 0]
        return max(0, len(late) - sum(r["stale"] for r in self.rounds))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_ts(text: str) -> datetime:
    return datetime.fromisoformat(text)


def load_runs(runs_dir: Path) -> list[Run]:
    """Every run folder that logged at least one closed round."""
    runs = []
    for path in sorted(runs_dir.iterdir()):
        if not path.is_dir():
            continue
        run = Run(path)
        if run.rounds:
            runs.append(run)
    return runs


def selfcheck(runs_dir: Path) -> None:
    """Assert the derivations against numbers the README already publishes.

    These run folders are committed, so this is a real test of the reading --
    the epoch off-by-one, the shutdown filter and the waste definition -- and
    it needs no browser, no GPU and no new run.
    """
    runs = {r.run_id: r for r in load_runs(runs_dir)}

    control = runs["m3-control"]
    assert control.accuracy_by_epoch[0] == (1, 0.9290), control.accuracy_by_epoch[0]
    assert control.accuracy_by_epoch[1] == (2, 0.9479), control.accuracy_by_epoch[1]

    # No chaos in this run, so every tab it logged leaving left at shutdown.
    wide = runs["m3-5x15"]
    assert wide.deaths == 0, wide.deaths
    assert wide.epoch_to(TARGET) == 10, wide.epoch_to(TARGET)
    assert abs(wide.time_to(TARGET) - 539.0) < 1.0, wide.time_to(TARGET)

    # Milestone 4 killed three tabs mid-shard and the README calls the three
    # extra assignments the wasted work; the other three closes are shutdown.
    chaos = runs["m4-chaos"]
    assert chaos.deaths == 3, chaos.deaths
    assert chaos.wasted_shards == 3, chaos.wasted_shards
    assert abs(chaos.accuracy_by_epoch[0][1] - 0.9090) < 1e-9, chaos.accuracy_by_epoch

    # Its control killed nothing, so every close it logged was the shutdown --
    # and this is the run whose shutdown precedes a last, empty round.
    control4 = runs["m4-control"]
    assert control4.deaths == 0, control4.deaths
    assert control4.wasted_shards == 0, control4.wasted_shards

    # The harness counted this run's kills itself, in config.json, so the deaths
    # read back out of the events have an independent number to agree with.
    m5 = runs["M5-3tabs-kill100-slow34x3-seed1"]
    counted = json.loads((m5.path / "config.json").read_text(encoding="utf8"))["deaths"]
    assert m5.deaths == counted == 4, (m5.deaths, counted)

    print("selfcheck: %d run folders, derivations match the published numbers" % len(runs))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("docs"))
    p.add_argument("--selfcheck", action="store_true", help="check the derivations and exit")
    args = p.parse_args()

    if args.selfcheck:
        selfcheck(args.runs)
        return

    runs = load_runs(args.runs)
    print("plot: %d run folders in %s" % (len(runs), args.runs))


if __name__ == "__main__":
    main()
