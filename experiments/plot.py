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

#: results.md is committed, so it is written with one line ending everywhere.
NEWLINE = chr(10)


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
        self.question = record.get("question")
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


def axes(run: Run) -> tuple:
    """A run's place on its experiment's axes, which is also the reading order.

    Grouping on this rather than on the label keeps the tab counts in numeric
    order: sorted as text, 10 tabs comes before 5.
    """
    return (run.tabs, run.kill_rate, run.strategy or "", run.slow_fraction)


def arm(run: Run) -> str:
    """What distinguishes one point of an experiment from the others in it."""
    bits = ["%d tab%s" % (run.tabs, "" if run.tabs == 1 else "s"),
            "%d%% killed per minute" % round(100 * run.kill_rate)]
    if run.strategy:
        bits.append(run.strategy)
    if run.slow_fraction:
        bits.append("%d%% slowed %gx" % (round(100 * run.slow_fraction), run.slow_factor))
    return ", ".join(bits)


def group_by(runs, key) -> dict:
    """Runs grouped by key, the groups in the key's sorted order."""
    groups = {}
    for run in runs:
        groups.setdefault(key(run), []).append(run)
    return dict(sorted(groups.items()))


def stat(values: list) -> tuple | None:
    """Mean, range and count of the values that exist.

    A seed that never reached the target has no time to report. Dropping it
    silently would make a run that missed look like one that was never tried,
    so the count of seeds that got there is carried alongside the mean and the
    tables and charts both say so.
    """
    got = [v for v in values if v is not None]
    if not got:
        return None
    return (sum(got) / len(got), min(got), max(got), len(got), len(values))


def show(summary: tuple | None, unit: str = "", digits: int = 0) -> str:
    """A mean with its range over the seeds, or how many seeds got there."""
    if summary is None:
        return "not reached"
    mean, lo, hi, got, total = summary
    text = "%.*f%s" % (digits, mean, unit)
    if hi > lo:
        text += " [%.*f-%.*f]" % (digits, lo, digits, hi)
    if got < total:
        text += " (%d of %d seeds)" % (got, total)
    return text


def summarise(runs: list[Run], out: Path) -> str:
    """A markdown table per experiment, so the README can quote measurements."""
    lines = [
        "# Experiment results",
        "",
        "Generated by `experiments/plot.py` from the run folders in `runs/`.",
        "Every figure is a mean over the experiment's seeds, with the range across",
        "them in brackets where they differed.",
    ]
    for name, group in group_by([r for r in runs if r.experiment], lambda r: r.experiment).items():
        question = next((r.question for r in group if r.question), "")
        lines += [
            "",
            "## %s%s" % (name, " - %s" % question if question else ""),
            "",
            "| Setup | Seeds | Epochs | Final accuracy | Time to 95% | Epochs to 95% | Deaths | Wasted shards | Late updates accepted |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for _, arm_runs in group_by(group, axes).items():
            lines.append(
                "| %s | %d | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    arm(arm_runs[0]),
                    len(arm_runs),
                    show(stat([r.epochs_done for r in arm_runs])),
                    show(stat([100 * r.final_accuracy for r in arm_runs]), "%", 2),
                    show(stat([r.time_to() for r in arm_runs]), " s"),
                    show(stat([r.epoch_to() for r in arm_runs])),
                    show(stat([r.deaths for r in arm_runs]), "", 1),
                    show(stat([r.wasted_shards for r in arm_runs]), "", 1),
                    show(stat([r.late_accepted for r in arm_runs]), "", 1),
                )
            )
    text = NEWLINE.join(lines) + NEWLINE
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(text, encoding="utf8", newline=NEWLINE)
    return text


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

    # Two of this run's results arrived a round late and were down-weighted
    # rather than thrown away, which the README describes. Counting them from
    # the events has to agree with the metrics, where an accepted update that
    # no round returned is exactly a late one carried into the next round.
    for run in (wide, runs["m4-chaos"]):
        carried = sum(r["accepted"] for r in run.rounds) - sum(r["returned"] for r in run.rounds)
        assert run.late_accepted == carried, (run.run_id, run.late_accepted, carried)
    assert wide.late_accepted == 2, wide.late_accepted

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
    experiments = sorted({r.experiment for r in runs if r.experiment})
    print("plot: %d run folders in %s, experiments: %s" % (len(runs), args.runs, ", ".join(experiments) or "none"))
    print(summarise(runs, args.out))


if __name__ == "__main__":
    main()
