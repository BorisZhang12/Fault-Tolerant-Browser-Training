// The dashboard's whole data layer: one WebSocket carrying the coordinator's
// snapshot about once a second, folded into the little history a page needs.
//
// The coordinator lists only live workers, so a death is a worker ID that stops
// appearing. That one diff gives both the tile that turns red and the tick on
// the chart's time axis, which is why nothing here asks the coordinator for a
// death count.
import { useEffect, useState } from "react";

/** One worker, as GET /status and WS /ws/dashboard report it. */
export interface WorkerStatus {
  id: string;
  label: string;
  backend: string;
  state: "training" | "idle";
  shard?: number;
  numTensors: number;
}

/** The coordinator's snapshot. Unknown fields are ignored, per the design. */
export interface Snapshot {
  version: number;
  round: number;
  epoch: number;
  accuracy: number;
  loss: number;
  numShards: number;
  doneShards: number;
  pending: number;
  openLeases: number;
  revoked: number;
  dropped: number;
  lateAccepted: number;
  workers: WorkerStatus[];
}

/** A dead tile stays on the page this long, so a death is not missed. */
export const DEAD_FADE_MS = 10_000;

export interface Tile {
  worker: WorkerStatus;
  /** When the coordinator stopped listing it, or null while it is alive. */
  diedAt: number | null;
}

/** One closed round: accuracy against the seconds the page has been open. */
export interface Point {
  round: number;
  elapsed: number;
  accuracy: number;
}

export interface View {
  snap: Snapshot | null;
  /** Live workers in the order they appeared, plus the recently dead in place. */
  tiles: Tile[];
  points: Point[];
  /** Elapsed seconds at which each death was noticed. */
  deaths: number[];
  startedAt: number;
  /** True once the stream ends, so a frozen page does not look like a live one. */
  closed: boolean;
}

export function emptyView(startedAt: number): View {
  return { snap: null, tiles: [], points: [], deaths: [], startedAt, closed: false };
}

/**
 * Folds one snapshot into the view. Pure, and given `now` rather than reading
 * the clock, so the fade and the death ticks are testable and consistent
 * within a single message.
 */
export function merge(view: View, snap: Snapshot, now: number): View {
  const elapsed = (now - view.startedAt) / 1000;
  const live = new Map(snap.workers.map((w) => [w.id, w]));

  const tiles: Tile[] = [];
  const deaths = [...view.deaths];
  for (const tile of view.tiles) {
    const fresh = live.get(tile.worker.id);
    if (fresh !== undefined) {
      tiles.push({ worker: fresh, diedAt: null });
      live.delete(tile.worker.id);
      continue;
    }
    if (tile.diedAt === null) {
      deaths.push(elapsed);
      tiles.push({ worker: tile.worker, diedAt: now });
    } else if (now - tile.diedAt < DEAD_FADE_MS) {
      tiles.push(tile);
    }
  }
  // Whatever is left is new: a joining tab, or a replacement for a dead one.
  for (const worker of live.values()) tiles.push({ worker, diedAt: null });

  // The stream repeats a round until the next one closes, so a point is only
  // added when the round number moves.
  const points = [...view.points];
  const last = points.at(-1);
  if (snap.round > 0 && snap.round !== last?.round) {
    points.push({ round: snap.round, elapsed, accuracy: 100 * snap.accuracy });
  }
  return { ...view, snap, tiles, points, deaths };
}

/** Subscribes to the coordinator's dashboard stream for as long as the page is open. */
export function useStream(url: string): View {
  const [view, setView] = useState(() => emptyView(Date.now()));
  useEffect(() => {
    const socket = new WebSocket(url);
    socket.onmessage = (event: MessageEvent<string>) => {
      setView((v) => merge(v, JSON.parse(event.data) as Snapshot, Date.now()));
    };
    socket.onclose = () => setView((v) => ({ ...v, closed: true }));
    return () => socket.close();
  }, [url]);
  return view;
}

/**
 * The stream's URL, from wherever the page is served: the coordinator's own
 * origin in a demo, and Vite's dev server, which proxies /ws, in development.
 */
export function streamURL(): string {
  return `${location.origin.replace(/^http/, "ws")}/ws/dashboard`;
}
