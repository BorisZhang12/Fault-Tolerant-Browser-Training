package state

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"maps"
	"slices"
	"time"

	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/model"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/protocol"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/runlog"
)

// One goroutine owns every field of Coordinator and handles events one at a
// time, in the style of an Erlang process with a mailbox. Connection goroutines
// never touch this state; they only send events. That removes locks entirely
// and makes each state change a single logged event.
//
// Tests drive Handle directly with a fake clock instead of running the loop.

// TickInterval is how often the loop wakes up on its own to close rounds that
// have reached their deadline and to hand out pending shards.
const TickInterval = time.Second

// Clock returns the current time; tests replace it.
type Clock func() time.Time

// Options configures a Coordinator.
type Options struct {
	Cfg     Config
	Weights []float32

	// Evaluate measures the model after every round. Required.
	Evaluate func(weights []float32) (model.EvalResult, error)

	// Log receives every event and round. Optional: nil discards them.
	Log *runlog.Logger

	// Now defaults to time.Now, NewLeaseID to a random ID.
	Now        Clock
	NewLeaseID func() (protocol.LeaseID, error)
}

// New builds a coordinator with every shard pending and round 0 open.
func New(o Options) (*Coordinator, error) {
	if o.Cfg.NumShards <= 0 {
		return nil, fmt.Errorf("state: %d shards, want at least 1", o.Cfg.NumShards)
	}
	if len(o.Weights) != model.NumParams {
		return nil, fmt.Errorf("state: got %d parameters, want %d", len(o.Weights), model.NumParams)
	}
	if o.Evaluate == nil {
		return nil, fmt.Errorf("state: an Evaluate function is required")
	}
	if o.Now == nil {
		o.Now = time.Now
	}
	if o.NewLeaseID == nil {
		o.NewLeaseID = protocol.NewLeaseID
	}
	c := &Coordinator{
		Weights:    o.Weights,
		Workers:    map[string]*Worker{},
		Leases:     map[string]*Lease{},
		Done:       map[int]bool{},
		Cfg:        o.Cfg,
		evaluate:   o.Evaluate,
		logger:     o.Log,
		now:        o.Now,
		newLeaseID: o.NewLeaseID,
	}
	c.Pending = c.allShards()
	c.openRound()
	return c, nil
}

func (c *Coordinator) allShards() []int {
	out := make([]int, c.Cfg.NumShards)
	for i := range out {
		out[i] = i
	}
	return out
}

// Run pumps events into Handle until ctx is cancelled, waking on its own every
// TickInterval. This is the only goroutine that touches the coordinator.
func (c *Coordinator) Run(ctx context.Context, events <-chan any) {
	ticker := time.NewTicker(TickInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case ev := <-events:
			c.Handle(ev)
		case now := <-ticker.C:
			c.Handle(EvTick{Now: now})
		}
	}
}

// Handle processes one event. It must be called from the state loop only.
func (c *Coordinator) Handle(ev any) {
	switch e := ev.(type) {
	case EvWorkerJoined:
		c.workerJoined(e)
	case EvHeartbeat:
		c.heartbeat(e)
	case EvGetWeights:
		c.sendWeights(e.WorkerID)
	case EvSnapshot:
		c.snapshot(e.Reply)
	case EvUpdate:
		c.update(e.U)
	case EvDisconnected:
		c.disconnected(e.WorkerID)
	case EvTick:
		c.tick(e.Now)
	default:
		log.Printf("state: ignoring unknown event %T", ev)
	}
}

func (c *Coordinator) workerJoined(e EvWorkerJoined) {
	w := e.W
	w.LastBeat = c.now()
	c.Workers[w.ID] = w
	c.event(runlog.Event{
		Kind: runlog.KindWorkerJoined, WorkerID: w.ID, Label: w.Label, Backend: w.Backend,
		Workers: runlog.Int(len(c.Workers)),
	})
	c.assignPending()
}

func (c *Coordinator) heartbeat(e EvHeartbeat) {
	if w, ok := c.Workers[e.WorkerID]; ok {
		// A heartbeat is the only thing that keeps a worker alive: the tick
		// drops anyone who has gone quiet for Cfg.DeadAfter.
		w.LastBeat = c.now()
		w.NumTensors = e.NumTensors
		w.Busy = e.Busy
	}
}

func (c *Coordinator) disconnected(workerID string) {
	if w, ok := c.Workers[workerID]; ok {
		c.removeWorker(w, "worker_disconnected")
	}
}

// removeWorker forgets a worker and requeues whatever it was training. Closing
// Out is also how the loop hangs up on a worker it declared dead: the writer
// goroutine ends, and the connection goes with it.
func (c *Coordinator) removeWorker(w *Worker, reason string) {
	delete(c.Workers, w.ID)
	close(w.Out)
	if w.Lease != nil {
		c.revokeLease(w.Lease, reason)
	}
	c.event(runlog.Event{
		Kind: runlog.KindWorkerLeft, WorkerID: w.ID, Label: w.Label, Reason: reason,
		Workers: runlog.Int(len(c.Workers)),
	})
	c.assignPending()
}

// revokeLease returns a shard to the pending queue and forgets the lease. A
// result that arrives for it later finds no lease and is discarded.
func (c *Coordinator) revokeLease(l *Lease, reason string) {
	delete(c.Leases, l.ID)
	if c.Round != nil && c.Round.Assigned[l.Shard] != nil && c.Round.Assigned[l.Shard].ID == l.ID {
		delete(c.Round.Assigned, l.Shard)
	}
	if w, ok := c.Workers[l.WorkerID]; ok && w.Lease != nil && w.Lease.ID == l.ID {
		w.Lease = nil
	}
	if !c.Done[l.Shard] && !c.isPending(l.Shard) {
		c.Pending = append(c.Pending, l.Shard)
	}
	c.Revoked++
	c.event(runlog.Event{
		Kind: runlog.KindResultRejected, WorkerID: l.WorkerID, LeaseID: l.ID,
		Shard: runlog.Int(l.Shard), Reason: reason,
	})
}

func (c *Coordinator) isPending(shard int) bool {
	for _, s := range c.Pending {
		if s == shard {
			return true
		}
	}
	return false
}

// update records a worker's result. A shard counts at most once per version;
// anything arriving for a closed round is buffered for the next aggregation.
func (c *Coordinator) update(u Update) {
	lease, ok := c.Leases[u.LeaseID]
	if !ok {
		// The lease was revoked, or the shard already returned and the lease
		// was cleared: either way this result is a duplicate of work the
		// coordinator has moved past.
		c.Dropped++
		c.event(runlog.Event{
			Kind: runlog.KindResultRejected, WorkerID: u.WorkerID, LeaseID: u.LeaseID,
			Shard: runlog.Int(u.Shard), Reason: "unknown_lease",
		})
		return
	}
	// Trust the lease, not the worker, for which shard this is: one worker's
	// result can then never be credited to another's shard.
	u.Shard = lease.Shard
	// The version is the worker's to report. get_weights is answered with
	// whatever version the coordinator holds, so a worker whose request crossed
	// a round close trains from a newer version than its lease names, and its
	// delta is less stale than the lease would suggest. A version the
	// coordinator never issued falls back to the lease.
	if u.BaseVersion < lease.BaseVersion || u.BaseVersion > c.Version {
		u.BaseVersion = lease.BaseVersion
	}
	delete(c.Leases, lease.ID)
	if w, ok := c.Workers[lease.WorkerID]; ok && w.Lease != nil && w.Lease.ID == lease.ID {
		w.Lease = nil
	}

	staleness := c.Version - u.BaseVersion
	c.event(runlog.Event{
		Kind: runlog.KindResult, WorkerID: u.WorkerID, LeaseID: u.LeaseID,
		Shard: runlog.Int(u.Shard), BaseVersion: runlog.Int(u.BaseVersion),
		Version: runlog.Int(c.Version), Samples: runlog.Int(u.Samples),
		Staleness: runlog.Int(staleness),
	})

	if c.Done[u.Shard] {
		return // already counted this epoch
	}
	if assigned := c.Round.Assigned[u.Shard]; assigned != nil && assigned.ID == lease.ID {
		if _, already := c.Round.Returned[u.Shard]; !already {
			c.Round.Returned[u.Shard] = u
		}
	} else {
		// Its round has closed: carry it into the next aggregation, where the
		// staleness rules decide whether it counts.
		c.LateBuf = append(c.LateBuf, u)
	}
	c.assignPending()
	c.closeRoundIfReady()
}

func (c *Coordinator) tick(now time.Time) {
	c.reapDeadWorkers(now)
	c.expireLeases(now)
	c.assignPending()
	c.closeRoundIfReady()
}

// reapDeadWorkers drops every worker that has missed Cfg.DeadAfter worth of
// heartbeats. A frozen tab can hold its socket open indefinitely, so a closed
// connection alone is not enough to notice it; only the timeout catches it. Its
// shard goes back to the pending queue, and the round it was holding up can
// close on quorum. Workers are reaped in ID order so a replayed run reaps them
// in the same order.
func (c *Coordinator) reapDeadWorkers(now time.Time) {
	for _, id := range slices.Sorted(maps.Keys(c.Workers)) {
		if w := c.Workers[id]; now.Sub(w.LastBeat) >= c.Cfg.DeadAfter {
			c.removeWorker(w, "heartbeat_timeout")
		}
	}
}

// expireLeases revokes every lease that has outlived its expiry (the round
// deadline plus Cfg.LeaseGrace) and tells its worker to stop. A lease outlives
// the round it was issued in on purpose, so a straggler's late result still
// finds it and can be down-weighted instead of thrown away; expiry is the end
// of that patience, for a tab that heartbeats but never finishes.
//
// The worker is marked unserved for the open round: it has no shard and no
// result to its name, so it is free to be given work again, and a round left
// with nothing assigned does not sit waiting for a lease nobody holds.
func (c *Coordinator) expireLeases(now time.Time) {
	for _, id := range slices.Sorted(maps.Keys(c.Leases)) {
		lease := c.Leases[id]
		if now.Before(lease.Expires) {
			continue
		}
		worker := c.Workers[lease.WorkerID]
		c.revokeLease(lease, "lease_expired")
		if c.Round != nil {
			delete(c.Round.Served, lease.WorkerID)
		}
		if worker != nil {
			// The tab finishes the pass it is in and throws the delta away;
			// the shard it was training belongs to someone else now.
			c.send(worker, protocol.Revoke{Type: protocol.TypeRevoke, LeaseID: lease.ID})
		}
	}
}

// assignPending hands a shard to every idle worker that has not already had one
// this round. Rounds are synchronous: one shard per worker per round, so the
// number of deltas a round averages is the number of workers, and a fast tab
// waits for the round to close rather than running ahead of the model. Workers
// are taken in ID order rather than map order, so a run with the same seed and
// the same events assigns the same shards and can be replayed.
func (c *Coordinator) assignPending() {
	ids := make([]string, 0, len(c.Workers))
	for id := range c.Workers {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	for _, id := range ids {
		if len(c.Pending) == 0 {
			return
		}
		w := c.Workers[id]
		if w.Lease != nil || c.Round.Served[w.ID] {
			continue
		}
		shard := c.Pending[0]
		id, err := c.newLeaseID()
		if err != nil {
			log.Printf("state: %v", err)
			return
		}
		c.Pending = c.Pending[1:]
		lease := &Lease{
			ID:          id.String(),
			WorkerID:    w.ID,
			Shard:       shard,
			BaseVersion: c.Version,
			Expires:     c.now().Add(c.Cfg.RoundDeadline + c.Cfg.LeaseGrace),
		}
		c.Leases[lease.ID] = lease
		c.Round.Assigned[shard] = lease
		c.Round.Served[w.ID] = true
		w.Lease = lease
		c.send(w, protocol.Assign{
			Type:        protocol.TypeAssign,
			LeaseID:     lease.ID,
			Shard:       shard,
			BaseVersion: lease.BaseVersion,
			ExpiresAt:   lease.Expires.UnixMilli(),
		})
		c.event(runlog.Event{
			Kind: runlog.KindAssigned, WorkerID: w.ID, LeaseID: lease.ID,
			Shard: runlog.Int(shard), BaseVersion: runlog.Int(lease.BaseVersion),
			Round: runlog.Int(c.RoundNum),
		})
	}
}

// closeRoundIfReady closes the round once every assigned shard has returned, or
// once the deadline has passed and a quorum has returned. A round with nothing
// assigned yet stays open: with no workers connected there is nothing to wait
// for and nothing to aggregate.
func (c *Coordinator) closeRoundIfReady() {
	r := c.Round
	if r == nil || len(r.Assigned) == 0 {
		return
	}
	all := len(r.Returned) >= len(r.Assigned)
	expired := !c.now().Before(r.Deadline)
	quorum := float64(len(r.Returned)) >= c.Cfg.Quorum*float64(len(r.Assigned))
	if all || (expired && quorum) {
		c.closeRound()
	}
}

// closeRound aggregates this round's results, bumps the version, evaluates and
// logs, then opens the next round.
func (c *Coordinator) closeRound() {
	r := c.Round
	started := r.Opened

	// A shard counts at most once per version. This round's own results come
	// first, because they are the freshest; a buffered result for a shard that
	// has since been reassigned and returned is the duplicate the design calls
	// for discarding.
	updates := make([]Update, 0, len(r.Returned)+len(c.LateBuf))
	seen := map[int]bool{}
	// In shard order, not map order: two runs given the same results must
	// aggregate them in the same order, down to the last bit.
	for _, shard := range slices.Sorted(maps.Keys(r.Returned)) {
		updates = append(updates, r.Returned[shard])
		seen[shard] = true
	}
	for _, u := range c.LateBuf {
		if seen[u.Shard] || c.Done[u.Shard] {
			c.Dropped++
			c.event(runlog.Event{
				Kind: runlog.KindResultRejected, WorkerID: u.WorkerID, LeaseID: u.LeaseID,
				Shard: runlog.Int(u.Shard), Reason: "duplicate_shard",
			})
			continue
		}
		seen[u.Shard] = true
		updates = append(updates, u)
	}
	c.LateBuf = nil

	kept, rejected := SanityFilter(updates, c.Cfg.NormLimit)
	c.Dropped += len(rejected)
	for _, u := range rejected {
		c.event(runlog.Event{
			Kind: runlog.KindResultRejected, WorkerID: u.WorkerID, LeaseID: u.LeaseID,
			Shard: runlog.Int(u.Shard), Reason: "sanity_check",
		})
	}
	used := Aggregate(c.Weights, c.Version, kept, c.Cfg)
	// The rest of `kept` was discarded by the staleness rule, which logs no
	// event of its own, so the counter is the only place that waste shows up.
	c.Dropped += len(updates) - len(used) - len(rejected)
	// A used update whose shard this round never returned came out of LateBuf:
	// a result that missed its own round's close and still reached the model.
	for _, u := range used {
		if _, thisRound := r.Returned[u.Shard]; !thisRound {
			c.LateAccepted++
		}
	}

	// Only shards that actually reached the model count towards the epoch;
	// everything else goes back to the pending queue.
	counted := map[int]bool{}
	samples := 0
	for _, u := range used {
		counted[u.Shard] = true
		c.Done[u.Shard] = true
		samples += u.Samples
	}
	requeue := make([]int, 0, len(r.Assigned)+len(updates))
	for shard := range r.Assigned {
		requeue = append(requeue, shard)
	}
	for _, u := range updates {
		requeue = append(requeue, u.Shard)
	}
	// Shard order again: the queue a round leaves behind decides what the next
	// round trains, so it must not depend on map iteration order.
	slices.Sort(requeue)
	for _, shard := range slices.Compact(requeue) {
		if !counted[shard] && !c.Done[shard] && !c.isPending(shard) {
			c.Pending = append(c.Pending, shard)
		}
	}
	// A late result can finish a shard that an earlier close had already put
	// back in the queue. Drop those, or the epoch would train them twice.
	c.Pending = slices.DeleteFunc(c.Pending, func(shard int) bool { return c.Done[shard] })

	if len(used) > 0 {
		c.Version++
	}
	c.RoundNum++

	evalResult, err := c.evaluate(c.Weights)
	if err != nil {
		log.Printf("state: evaluation failed: %v", err)
	}
	c.Accuracy, c.Loss = evalResult.Accuracy, evalResult.Loss

	now := c.now()
	c.round(runlog.RoundMetrics{
		TS: now, Round: c.RoundNum - 1, Version: c.Version, Epoch: c.Epoch,
		Accuracy: evalResult.Accuracy, Loss: evalResult.Loss,
		Assigned: len(r.Assigned), Returned: len(r.Returned),
		Accepted: len(used), Rejected: len(rejected),
		Stale:   len(updates) - len(used) - len(rejected),
		Samples: samples,
		Workers: len(c.Workers), DurationMs: float64(now.Sub(started).Milliseconds()),
	})
	c.event(runlog.Event{
		Kind: runlog.KindRoundClosed, Round: runlog.Int(c.RoundNum - 1),
		Version: runlog.Int(c.Version), Epoch: runlog.Int(c.Epoch),
		Samples: runlog.Int(samples), Workers: runlog.Int(len(c.Workers)),
	})

	// One epoch is every shard returned once.
	if len(c.Done) >= c.Cfg.NumShards {
		c.Epoch++
		c.Done = map[int]bool{}
		c.Pending = c.allShards()
		c.event(runlog.Event{
			Kind: runlog.KindEpochDone, Epoch: runlog.Int(c.Epoch),
			Version: runlog.Int(c.Version),
		})
	}

	c.openRound()
	c.assignPending()
}

func (c *Coordinator) openRound() {
	now := c.now()
	c.Round = &Round{
		Version:  c.Version,
		Opened:   now,
		Deadline: now.Add(c.Cfg.RoundDeadline),
		Assigned: map[int]*Lease{},
		Returned: map[int]Update{},
		Served:   map[string]bool{},
	}
}

// sendWeights answers a worker's get_weights with the current weights. The
// frame carries the version it holds, and the worker trains from that version,
// so a worker that asked while a round was closing simply starts from the newer
// model rather than from a version the coordinator no longer has.
func (c *Coordinator) sendWeights(workerID string) {
	w, ok := c.Workers[workerID]
	if !ok {
		return
	}
	frame := protocol.Encode(protocol.Frame{
		Kind:    protocol.KindWeights,
		Version: uint32(c.Version),
		Values:  c.Weights,
	})
	c.sendRaw(w, frame)
}

// send marshals a JSON control message to one worker.
func (c *Coordinator) send(w *Worker, msg any) {
	buf, err := json.Marshal(msg)
	if err != nil {
		log.Printf("state: cannot marshal %T: %v", msg, err)
		return
	}
	c.sendRaw(w, buf)
}

// sendRaw queues bytes for one worker. It never blocks: a worker whose outbound
// queue is full is not allowed to stall the state loop, which would stall every
// other worker too.
func (c *Coordinator) sendRaw(w *Worker, buf []byte) {
	select {
	case w.Out <- buf:
	default:
		log.Printf("state: worker %s outbound queue is full, dropping %d bytes", w.ID, len(buf))
	}
}

func (c *Coordinator) event(e runlog.Event) {
	if c.logger == nil {
		return
	}
	if e.TS.IsZero() {
		e.TS = c.now()
	}
	if err := c.logger.Event(e); err != nil {
		log.Printf("state: cannot log event: %v", err)
	}
}

func (c *Coordinator) round(m runlog.RoundMetrics) {
	if c.logger == nil {
		return
	}
	if err := c.logger.Round(m); err != nil {
		log.Printf("state: cannot log round: %v", err)
	}
}

// snapshot answers EvSnapshot with a copy of the loop's state. The reply is
// non-blocking: a caller that has given up waiting must not wedge the loop.
func (c *Coordinator) snapshot(reply chan Snapshot) {
	s := Snapshot{
		Version: c.Version, Round: c.RoundNum, Epoch: c.Epoch,
		Accuracy: c.Accuracy, Loss: c.Loss,
		NumShards: c.Cfg.NumShards, DoneShards: len(c.Done),
		Pending: len(c.Pending), LateBuffer: len(c.LateBuf), OpenLeases: len(c.Leases),
		Revoked: c.Revoked, Dropped: c.Dropped, LateAccepted: c.LateAccepted,
		Workers: make([]WorkerStatus, 0, len(c.Workers)),
	}
	if c.Round != nil {
		s.Assigned, s.Returned = len(c.Round.Assigned), len(c.Round.Returned)
	}
	ids := make([]string, 0, len(c.Workers))
	for id := range c.Workers {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	for _, id := range ids {
		w := c.Workers[id]
		status := WorkerStatus{
			ID: w.ID, Label: w.Label, Backend: w.Backend,
			State: "idle", NumTensors: w.NumTensors,
		}
		if w.Lease != nil {
			shard := w.Lease.Shard
			status.State, status.Shard = "training", &shard
		}
		s.Workers = append(s.Workers, status)
	}
	select {
	case reply <- s:
	default:
	}
}
