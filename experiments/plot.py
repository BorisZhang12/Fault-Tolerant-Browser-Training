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
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on a CI runner, and none wanted
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

#: The accuracy E2 times, and the line the other experiments are read against.
TARGET = 0.95

#: `make experiment E=demo` leaves a run folder like any other, but it is a
#: live demonstration rather than a measurement, so it stays out of the table.
NOT_AN_EXPERIMENT = {"demo"}

#: results.md is committed, so it is written with one line ending everywhere.
NEWLINE = chr(10)

# Chart ink. A kill rate is an ordered magnitude, not an identity, so the four
# rates share one hue and get darker as the rate rises; the two strategies in E4
# are identities and take two categorical slots. Both sets were checked with the
# palette validator rather than by eye: the ramp passes the ordinal checks, and
# the pair clears CVD and normal-vision separation all-pairs. The validator warns
# that the orange sits under 3:1 on white, so every bar carries a printed value.
SURFACE = "#ffffff"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
KILL_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
SERIES = ["#257de0", "#f47230"]
CRITICAL = "#dc3c3d"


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
    measured = [r for r in runs if r.experiment and r.experiment not in NOT_AN_EXPERIMENT]
    for name, group in group_by(measured, lambda r: r.experiment).items():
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


def frame(ax, title: str, xlabel: str, ylabel: str, subtitle: str = "") -> None:
    """The chrome every chart shares: recessive grid and axes, text in text ink."""
    ax.set_title(title + (NEWLINE + subtitle if subtitle else ""), color=INK, fontsize=11,
                 loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color(AXIS)


def save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def run_started_at(run: Run) -> datetime:
    """The run's clock zero, so an event timestamp becomes an elapsed second."""
    first = run.rounds[0]
    return parse_ts(first["ts"]) - timedelta(seconds=first["elapsedSecs"])


def chart_accuracy_vs_kill_rate(runs: list[Run], out: Path) -> Path | None:
    """Chart 1: test accuracy per epoch, one line per kill rate, E1 as baseline."""
    e3 = [r for r in runs if r.experiment == "E3"]
    if not e3:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.8))
    groups = group_by(e3, lambda r: r.kill_rate)
    ends = []
    for i, (kill, group) in enumerate(groups.items()):
        series = [dict(r.accuracy_by_epoch) for r in group]
        # Only epochs every seed reached, so no point on the line is one seed's.
        epochs = sorted(set.intersection(*[set(s) for s in series]))
        if not epochs:
            continue
        mean = [100 * sum(s[e] for s in series) / len(series) for e in epochs]
        lo = [100 * min(s[e] for s in series) for e in epochs]
        hi = [100 * max(s[e] for s in series) for e in epochs]
        color = KILL_RAMP[i % len(KILL_RAMP)]
        label = "%d%% killed per minute" % round(100 * kill)
        ax.plot(epochs, mean, lw=2, color=color, marker="o", ms=4, label=label, zorder=3)
        ax.fill_between(epochs, lo, hi, color=color, alpha=0.14, lw=0, zorder=2)
        ends.append((epochs[-1], mean[-1], label))

    # Only the outer two lines are labelled where they end. The rates converge,
    # so labelling all four stacks them on top of each other; the legend carries
    # the rest, and the ramp runs light to dark with the rate.
    for x, y, label in ({ends[0], ends[-1]} if len(ends) > 1 else set(ends)):
        ax.annotate(" " + label, (x, y), color=INK_SOFT, fontsize=8, va="center",
                    ha="left", annotation_clip=False)

    e1 = [r for r in runs if r.experiment == "E1"]
    if e1:
        base = 100 * sum(r.final_accuracy for r in e1) / len(e1)
        ax.axhline(base, ls="--", lw=1.2, color=INK, zorder=4,
                   label="E1 baseline, one tab: %.2f%%" % base)
    ax.axhline(100 * TARGET, ls=":", lw=1, color=AXIS, zorder=1)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT, loc="lower right")
    frame(ax, "Training survives tab failures",
          "epochs completed", "test accuracy (%)",
          "E3: 10 tabs, mean of 3 seeds, shaded to the seed range")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # epochs are whole
    if ends:
        # Room on the right for the two end labels, without ticking out past the
        # last epoch anyone actually ran.
        last = max(x for x, _, _ in ends)
        ax.set_xticks([t for t in ax.get_xticks() if 0 < t <= last])
        ax.set_xlim(left=0.5, right=last * 1.22)
    return save(fig, out, "accuracy-vs-kill-rate.png")


def chart_time_to_target(runs: list[Run], out: Path) -> Path | None:
    """Chart 2: wall-clock seconds to 95% accuracy against the tab count."""
    e2 = [r for r in runs if r.experiment == "E2"]
    if not e2:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xs, ys, lo, hi, missing = [], [], [], [], []
    for tabs, group in group_by(e2, lambda r: r.tabs).items():
        summary = stat([r.time_to() for r in group])
        if summary is None:
            missing.append(tabs)
            continue
        mean, low, high, got, total = summary
        xs.append(tabs)
        ys.append(mean)
        lo.append(mean - low)
        hi.append(high - mean)

    if xs:
        ax.errorbar(xs, ys, yerr=[lo, hi], color=SERIES[0], lw=2, marker="o", ms=8,
                    capsize=4, ecolor=AXIS, zorder=3)
        for x, y, up in zip(xs, ys, hi):
            ax.annotate("%d s" % round(y), (x, y + up), textcoords="offset points",
                        xytext=(0, 9), ha="center", color=INK_SOFT, fontsize=9)

    # A pool that never got to 95% is said so, in a band of its own above every
    # measurement. Drawn at the height of a real point it would read as a time
    # that was measured; left out it would read as a pool never tried.
    ceiling = max([y + up for y, up in zip(ys, hi)], default=1.0)
    ax.set_ylim(0, ceiling * 1.3)
    for tabs in missing:
        ax.plot([tabs], [ceiling * 1.16], marker="x", ms=9, color=CRITICAL, zorder=3)
        ax.annotate("never reached 95%", (tabs, ceiling * 1.16), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=CRITICAL, fontsize=8)
    ax.set_xticks(sorted(xs + missing))
    frame(ax, "What more tabs buy, and what they cost",
          "tabs in the pool", "seconds to 95% test accuracy",
          "E2: no failures, mean of 3 seeds, bars to the seed range")
    return save(fig, out, "time-to-95-vs-tabs.png")


def chart_run_with_deaths(runs: list[Run], out: Path) -> Path | None:
    """Chart 3: one run's accuracy over time, with a tick for every tab death."""
    candidates = [r for r in runs if r.experiment and r.deaths > 0]
    if not candidates:
        return None
    run = max(candidates, key=lambda r: r.deaths)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = [row["elapsedSecs"] for row in run.rounds]
    ys = [100 * row["accuracy"] for row in run.rounds]
    ax.plot(xs, ys, lw=2, color=SERIES[0], zorder=3, label="test accuracy")

    start = run_started_at(run)
    deaths = [(parse_ts(e["ts"]) - start).total_seconds() for e in run.mid_run("worker_left")]
    floor = min(ys) - 0.06 * (max(ys) - min(ys) or 1)
    for i, when in enumerate(deaths):
        ax.vlines(when, floor, floor + 0.035 * (max(ys) - floor), color=CRITICAL, lw=1.6,
                  zorder=4, label="tab died" if i == 0 else None)
    ax.set_ylim(floor, max(ys) + 0.06 * (max(ys) - floor))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT, loc="lower right")
    frame(ax, "Tabs die and the model keeps improving",
          "seconds since the run started", "test accuracy (%)",
          "%s: %d tabs, %d died mid-run" % (run.run_id, run.tabs, run.deaths))
    return save(fig, out, "accuracy-with-deaths.png")


def chart_drop_vs_down_weight(runs: list[Run], out: Path) -> Path | None:
    """Chart 4: the two late-update strategies, final accuracy beside the waste.

    Two panels rather than two y-axes on one: the measures share no scale, and a
    second axis invites reading a crossing that means nothing.
    """
    e4 = [r for r in runs if r.experiment == "E4" and r.strategy]
    if not e4:
        return None
    groups = group_by(e4, lambda r: r.strategy)
    names = list(groups)
    fig, axes_pair = plt.subplots(1, 2, figsize=(8.4, 4.2))
    panels = [
        ("final test accuracy (%)", lambda r: 100 * r.final_accuracy, "%.2f%%"),
        ("shards worked and thrown away", lambda r: r.wasted_shards, "%.0f"),
    ]
    for ax, (ylabel, read, fmt) in zip(axes_pair, panels):
        for i, name in enumerate(names):
            summary = stat([read(r) for r in groups[name]])
            mean, low, high, got, total = summary
            # A 2px gap of surface between the bars, per the mark spec.
            ax.bar(i, mean, width=0.62, color=SERIES[i % len(SERIES)], zorder=3,
                   edgecolor=SURFACE, linewidth=2,
                   yerr=[[mean - low], [high - mean]], capsize=4, ecolor=AXIS)
            ax.annotate(fmt % mean, (i, high), textcoords="offset points", xytext=(0, 9),
                        ha="center", color=INK_SOFT, fontsize=9)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        frame(ax, "", "", ylabel)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Dropping late updates against down-weighting them" + NEWLINE
                 + "E4: 10 tabs, 30% killed per minute, mean of 3 seeds",
                 color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return save(fig, out, "drop-vs-down-weight.png")


CHARTS = [
    chart_accuracy_vs_kill_rate,
    chart_time_to_target,
    chart_run_with_deaths,
    chart_drop_vs_down_weight,
]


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

    for draw in CHARTS:
        path = draw(runs, args.out)
        if path is None:
            print("plot: %s has no runs to draw from yet" % draw.__name__)
        else:
            print("plot: wrote %s" % path)


if __name__ == "__main__":
    main()
