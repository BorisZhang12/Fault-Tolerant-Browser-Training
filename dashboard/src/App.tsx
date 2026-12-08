// One page that makes the demo video: workers dying on the left, accuracy still
// climbing on the right. Read-only, one run, no controls, by design.
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from "recharts";

import { DEAD_FADE_MS, streamURL, type Tile, useStream, type View } from "./snapshot";

// The same inks, grid and series colour the README's charts use, so the live
// page and the published charts read as one thing. Green and red are the status
// pair, which never carries meaning alone: every tile prints its state too.
const SURFACE = "#ffffff";
const INK = "#191919";
const INK_SOFT = "#666666";
const GRID = "#e7e7e7";
const AXIS = "#c2c2c2";
const SERIES = "#257de0";
const GOOD = "#0aac23";
const CRITICAL = "#dc3c3d";

/**
 * The baseline the demo ends beside: one tab training MNIST by itself, which is
 * milestone 2's measurement and the README's first result row.
 *
 * shortcut: a literal, because that run predates the run folders; read it from
 * a run folder if milestone 2 is ever rerun through the coordinator.
 */
const SINGLE_TAB_ACCURACY = 96.73;

export function App() {
  const view = useStream(streamURL());
  const snap = view.snap;
  return (
    <main style={{ fontFamily: "system-ui", color: INK, background: SURFACE, padding: 24 }}>
      <h1 style={{ fontSize: 20, margin: "0 0 4px" }}>Fault-tolerant browser training</h1>
      <p style={{ color: INK_SOFT, margin: "0 0 20px", fontSize: 13 }}>
        {snap === null
          ? "waiting for the coordinator"
          : `epoch ${snap.epoch}, ${snap.doneShards} of ${snap.numShards} shards this epoch` +
            (view.closed ? " — stream closed, the run is over" : "")}
      </p>

      {snap !== null && (
        <>
          <Counters view={view} />
          <div style={{ display: "flex", gap: 24, flexWrap: "wrap", marginTop: 20 }}>
            <section style={{ flex: "1 1 300px" }}>
              <Heading>Workers</Heading>
              <Grid tiles={view.tiles} />
            </section>
            <section style={{ flex: "2 1 460px" }}>
              <Heading>Test accuracy, with a tick for each worker death</Heading>
              <Chart view={view} />
            </section>
          </div>
        </>
      )}
    </main>
  );
}

function Heading({ children }: { children: string }) {
  return <h2 style={{ fontSize: 13, fontWeight: 600, color: INK_SOFT, margin: "0 0 10px" }}>{children}</h2>;
}

/**
 * The run's accuracy first, because that is the number the video ends on,
 * against the baseline on the chart; then round, version, live workers, and the
 * three totals of wasted and rescued work.
 */
function Counters({ view }: { view: View }) {
  const snap = view.snap!;
  const live = view.tiles.filter((t) => t.diedAt === null).length;
  const stats: Array<[string, string | number]> = [
    ["test accuracy", `${(100 * snap.accuracy).toFixed(2)}%`],
    ["round", snap.round],
    ["version", snap.version],
    ["live workers", live],
    ["shards revoked", snap.revoked],
    ["updates dropped", snap.dropped],
    ["late updates kept", snap.lateAccepted],
  ];
  return (
    <div style={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
      {stats.map(([label, value]) => (
        <div key={label} style={{ background: GRID, padding: "10px 16px", minWidth: 96 }}>
          <div style={{ fontSize: 22, fontVariantNumeric: "tabular-nums" }}>{value}</div>
          <div style={{ fontSize: 11, color: INK_SOFT }}>{label}</div>
        </div>
      ))}
    </div>
  );
}

/** One tile per worker: label, backend, shard, and a state shown as word and colour. */
function Grid({ tiles }: { tiles: Tile[] }) {
  const now = Date.now();
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
      {tiles.map(({ worker, diedAt }) => {
        const dead = diedAt !== null;
        const colour = dead ? CRITICAL : worker.state === "training" ? GOOD : AXIS;
        return (
          <div
            key={worker.id}
            style={{
              // Fading out over the 10 s a dead tile is held shows how long ago
              // it died without needing a clock on every tile.
              opacity: dead ? Math.max(0.15, 1 - (now - diedAt) / DEAD_FADE_MS) : 1,
              border: `2px solid ${colour}`,
              padding: "8px 10px",
              minWidth: 104,
              fontSize: 12,
            }}
          >
            <div style={{ fontWeight: 600 }}>{worker.label}</div>
            <div style={{ color: colour }}>
              {dead ? "✕ dead" : worker.state === "training" ? "● training" : "○ idle"}
            </div>
            <div style={{ color: INK_SOFT }}>
              {worker.backend} {worker.shard === undefined ? "" : `· shard ${worker.shard}`}
            </div>
            {/* A tensor count that keeps climbing is the leak the design wants visible. */}
            <div style={{ color: INK_SOFT }}>{worker.numTensors} tensors</div>
          </div>
        );
      })}
    </div>
  );
}

/**
 * Accuracy per closed round against elapsed time, with a red tick at each death
 * and the single-tab baseline the run is chasing. One x-axis: the deaths are
 * timestamps and the rounds are stamped with the time they arrived.
 */
function Chart({ view }: { view: View }) {
  const tick = { fill: INK_SOFT, fontSize: 11 };
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={view.points} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis
          dataKey="elapsed"
          type="number"
          domain={[0, "dataMax"]}
          tickFormatter={(s: number) => `${Math.round(s)}s`}
          tick={tick}
          stroke={AXIS}
        />
        <YAxis
          domain={[0, 100]}
          tickFormatter={(v: number) => `${v}%`}
          tick={tick}
          stroke={AXIS}
          width={44}
        />
        <ReferenceLine
          y={SINGLE_TAB_ACCURACY}
          stroke={INK_SOFT}
          strokeDasharray="4 4"
          label={{ value: `1 tab alone: ${SINGLE_TAB_ACCURACY}%`, position: "insideTopRight", fill: INK_SOFT, fontSize: 11 }}
        />
        {view.deaths.map((at, i) => (
          <ReferenceLine key={i} segment={[{ x: at, y: 0 }, { x: at, y: 10 }]} stroke={CRITICAL} strokeWidth={3} />
        ))}
        <Line
          type="monotone"
          dataKey="accuracy"
          stroke={SERIES}
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
