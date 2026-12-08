package state

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/model"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/protocol"
)

// fixture drives a coordinator with a fake clock and counted evaluations, so
// every test is deterministic and needs no sockets.
type fixture struct {
	t     *testing.T
	c     *Coordinator
	now   time.Time
	evals int
	seq   byte // lease IDs are sequential here, to keep failures readable
}

func newFixture(t *testing.T, cfg Config) *fixture {
	t.Helper()
	f := &fixture{t: t, now: time.Date(2026, 12, 1, 9, 0, 0, 0, time.UTC)}
	c, err := New(Options{
		Cfg:     cfg,
		Weights: make([]float32, model.NumParams),
		Evaluate: func([]float32) (model.EvalResult, error) {
			f.evals++
			return model.EvalResult{Accuracy: 0.5, Loss: 1.0, Samples: 10}, nil
		},
		Now: func() time.Time { return f.now },
		NewLeaseID: func() (protocol.LeaseID, error) {
			f.seq++
			return protocol.LeaseID{f.seq}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	f.c = c
	return f
}

func testConfig(shards int) Config {
	cfg := DefaultConfig()
	cfg.NumShards = shards
	return cfg
}

func (f *fixture) advance(d time.Duration) { f.now = f.now.Add(d) }

// advanceAlive moves the clock forward while every worker keeps heartbeating,
// which is what a live pool does: a tab's heartbeat timer runs whether or not
// it is busy training. Tests about deadlines and staleness use this, so the
// reaper does not quietly empty the pool underneath them.
func (f *fixture) advanceAlive(d time.Duration) {
	f.advance(d)
	for id := range f.c.Workers {
		f.c.Handle(EvHeartbeat{WorkerID: id})
	}
}

// join adds a worker with a roomy outbound queue and returns it.
func (f *fixture) join(id string) *Worker {
	f.t.Helper()
	w := &Worker{ID: id, Label: id, Backend: "webgpu", Out: make(chan []byte, 16)}
	f.c.Handle(EvWorkerJoined{W: w})
	return w
}

// assignment reads the next assign message queued for a worker.
func (f *fixture) assignment(w *Worker) protocol.Assign {
	f.t.Helper()
	select {
	case buf := <-w.Out:
		var a protocol.Assign
		if err := json.Unmarshal(buf, &a); err != nil {
			f.t.Fatalf("worker %s: %v", w.ID, err)
		}
		if a.Type != protocol.TypeAssign {
			f.t.Fatalf("worker %s: got message type %q, want assign", w.ID, a.Type)
		}
		return a
	default:
		f.t.Fatalf("worker %s: no assignment queued", w.ID)
		return protocol.Assign{}
	}
}

func (f *fixture) noMessage(w *Worker) {
	f.t.Helper()
	select {
	case buf := <-w.Out:
		f.t.Fatalf("worker %s: unexpected message %s", w.ID, buf)
	default:
	}
}

// report returns the result for an assignment, with every delta element set to
// value so the aggregation is easy to predict.
func (f *fixture) report(w *Worker, a protocol.Assign, samples int, value float32) {
	f.t.Helper()
	delta := make([]float32, model.NumParams)
	for i := range delta {
		delta[i] = value
	}
	f.c.Handle(EvUpdate{U: Update{
		LeaseID: a.LeaseID, WorkerID: w.ID, Shard: a.Shard,
		BaseVersion: a.BaseVersion, Samples: samples, Delta: delta,
	}})
}

// reportAt is report with an explicit base version, for the case where a worker
// trained from a newer model than its lease named.
func (f *fixture) reportAt(w *Worker, a protocol.Assign, samples int, value float32, baseVersion int) {
	f.t.Helper()
	delta := make([]float32, model.NumParams)
	for i := range delta {
		delta[i] = value
	}
	f.c.Handle(EvUpdate{U: Update{
		LeaseID: a.LeaseID, WorkerID: w.ID, Shard: a.Shard,
		BaseVersion: baseVersion, Samples: samples, Delta: delta,
	}})
}

// A worker whose get_weights crossed a round close trains from a newer version
// than its lease names, so its delta is fresher than the lease suggests.
func TestReportedVersionDecidesStaleness(t *testing.T) {
	cfg := testConfig(4)
	cfg.Quorum = 0.25
	f := newFixture(t, cfg)
	a, b, c, slow := f.join("a"), f.join("b"), f.join("c"), f.join("z-slow")
	aFirst, _, _, aSlow := f.assignment(a), f.assignment(b), f.assignment(c), f.assignment(slow)

	f.report(a, aFirst, 600, 1)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if f.c.Version != 1 {
		t.Fatalf("got version %d, want 1", f.c.Version)
	}

	// Its lease says version 0, but it trained from version 1.
	f.reportAt(slow, aSlow, 600, 4, 1)
	before := f.c.Weights[0]
	f.report(a, f.assignment(a), 600, 0)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})

	// Both updates are at staleness 0, so the average is (0 + 4) / 2 = 2,
	// rather than the 4/3 a lease-based staleness of 1 would have given.
	if got := f.c.Weights[0] - before; math.Abs(float64(got)-2) > 1e-6 {
		t.Errorf("got a change of %v, want 2", got)
	}
}

// A version the coordinator has never issued is not evidence of anything, so
// the lease decides.
func TestImpossibleReportedVersionFallsBackToTheLease(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.reportAt(w1, a1, 600, 1, 99) // claims a version from the future
	f.report(w2, a2, 600, 1)
	if f.c.Version != 1 {
		t.Fatalf("got version %d, want 1", f.c.Version)
	}
	if got := f.c.Weights[0]; math.Abs(float64(got)-1) > 1e-6 {
		t.Errorf("got weight %v, want 1: both updates should count at staleness 0", got)
	}
}

func TestNewValidatesOptions(t *testing.T) {
	ok := func([]float32) (model.EvalResult, error) { return model.EvalResult{}, nil }
	if _, err := New(Options{Cfg: testConfig(0), Weights: make([]float32, model.NumParams), Evaluate: ok}); err == nil {
		t.Error("accepted zero shards")
	}
	if _, err := New(Options{Cfg: testConfig(1), Weights: nil, Evaluate: ok}); err == nil {
		t.Error("accepted the wrong weight length")
	}
	if _, err := New(Options{Cfg: testConfig(1), Weights: make([]float32, model.NumParams)}); err == nil {
		t.Error("accepted a missing Evaluate function")
	}
}

func TestNewStartsWithEveryShardPending(t *testing.T) {
	f := newFixture(t, testConfig(4))
	if len(f.c.Pending) != 4 {
		t.Errorf("got %d pending shards, want 4", len(f.c.Pending))
	}
	if f.c.Round == nil || f.c.Round.Version != 0 {
		t.Error("round 0 should be open at version 0")
	}
	if !f.c.Round.Deadline.After(f.now) {
		t.Error("the round deadline should be in the future")
	}
}

func TestJoiningWorkerGetsAnAssignment(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	a := f.assignment(w)
	if a.Shard != 0 || a.BaseVersion != 0 {
		t.Errorf("got shard %d at version %d, want shard 0 at version 0", a.Shard, a.BaseVersion)
	}
	if a.ExpiresAt <= f.now.UnixMilli() {
		t.Error("the lease should expire in the future")
	}
	if w.Lease == nil || w.Lease.ID != a.LeaseID {
		t.Error("the worker should hold the lease it was sent")
	}
	if len(f.c.Pending) != 3 {
		t.Errorf("got %d pending shards, want 3", len(f.c.Pending))
	}
}

func TestEachWorkerGetsADifferentShard(t *testing.T) {
	f := newFixture(t, testConfig(4))
	seen := map[int]bool{}
	for _, id := range []string{"w1", "w2", "w3"} {
		a := f.assignment(f.join(id))
		if seen[a.Shard] {
			t.Fatalf("shard %d was assigned twice", a.Shard)
		}
		seen[a.Shard] = true
	}
	if len(f.c.Pending) != 1 {
		t.Errorf("got %d pending shards, want 1", len(f.c.Pending))
	}
}

func TestBusyWorkerIsNotAssignedTwice(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	f.assignment(w)
	f.c.Handle(EvTick{Now: f.now})
	f.noMessage(w)
}

func TestNoWorkToAssignLeavesWorkersIdle(t *testing.T) {
	f := newFixture(t, testConfig(1))
	first := f.join("w1")
	f.assignment(first)
	second := f.join("w2")
	f.noMessage(second)
	if second.Lease != nil {
		t.Error("a worker with no pending shard should stay idle")
	}
}

// With every assigned shard returned, the round closes at once: no waiting for
// the deadline.
func TestRoundClosesWhenEveryShardReturns(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)

	f.report(w1, a1, 600, 1)
	if f.c.Version != 0 {
		t.Error("the round should stay open until every shard returns")
	}
	f.report(w2, a2, 600, 1)

	if f.c.Version != 1 {
		t.Errorf("got version %d, want 1", f.c.Version)
	}
	if f.c.RoundNum != 1 {
		t.Errorf("got round %d, want 1", f.c.RoundNum)
	}
	if f.evals != 1 {
		t.Errorf("got %d evaluations, want 1 per closed round", f.evals)
	}
	if f.c.Accuracy != 0.5 {
		t.Errorf("got accuracy %v, want the evaluator's 0.5", f.c.Accuracy)
	}
}

// Equal deltas with equal weights must average to that delta exactly.
func TestAggregationAveragesTheReturnedDeltas(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.report(w1, a1, 600, 2)
	f.report(w2, a2, 600, 4)
	// Both at staleness 0 with equal sample counts: (2+4)/2 = 3.
	if got := f.c.Weights[0]; math.Abs(float64(got)-3) > 1e-6 {
		t.Errorf("got weight %v, want 3", got)
	}
}

// Sample count is the weight: 600 images of delta 1 and 200 of delta 5 average
// to (600*1 + 200*5) / 800 = 2.
func TestAggregationWeighsBySampleCount(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.report(w1, a1, 600, 1)
	f.report(w2, a2, 200, 5)
	if got := f.c.Weights[0]; math.Abs(float64(got)-2) > 1e-6 {
		t.Errorf("got weight %v, want 2", got)
	}
}

// At the deadline a quorum is enough, and the shard that did not return goes
// back to the pending queue rather than blocking the round.
func TestRoundClosesAtDeadlineOnQuorum(t *testing.T) {
	cfg := testConfig(2)
	cfg.Quorum = 0.5
	f := newFixture(t, cfg)
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)

	f.report(w1, a1, 600, 1)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})

	if f.c.Version != 1 {
		t.Fatalf("got version %d, want 1: half of two shards meets a 50%% quorum", f.c.Version)
	}
	if !f.c.Done[a1.Shard] {
		t.Errorf("shard %d returned, so it should count towards the epoch", a1.Shard)
	}
	if f.c.Done[a2.Shard] {
		t.Errorf("shard %d never returned, so it must not count", a2.Shard)
	}
	// w2 is still busy on its old lease, so the requeued shard waits for a free
	// worker; the round's work is not lost.
	if !f.c.isPending(a2.Shard) && f.c.Round.Assigned[a2.Shard] == nil {
		t.Errorf("shard %d should be pending or reassigned", a2.Shard)
	}
}

func TestRoundStaysOpenBelowQuorum(t *testing.T) {
	cfg := testConfig(4)
	cfg.Quorum = 0.75
	f := newFixture(t, cfg)
	workers := []*Worker{f.join("w1"), f.join("w2"), f.join("w3"), f.join("w4")}
	assigns := make([]protocol.Assign, len(workers))
	for i, w := range workers {
		assigns[i] = f.assignment(w)
	}
	f.report(workers[0], assigns[0], 600, 1)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if f.c.Version != 0 {
		t.Errorf("got version %d, want 0: one of four shards is below a 75%% quorum", f.c.Version)
	}
}

// A round with no workers connected must not close on its own: there is nothing
// to aggregate, and closing would spend a version on nothing.
func TestRoundWithNoAssignmentsNeverCloses(t *testing.T) {
	f := newFixture(t, testConfig(2))
	f.advanceAlive(time.Hour)
	f.c.Handle(EvTick{Now: f.now})
	if f.c.Version != 0 || f.c.RoundNum != 0 {
		t.Errorf("got version %d round %d, want 0 and 0", f.c.Version, f.c.RoundNum)
	}
	if f.evals != 0 {
		t.Errorf("got %d evaluations, want none", f.evals)
	}
}

func TestDuplicateResultIsCountedOnce(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.report(w1, a1, 600, 1)
	f.report(w1, a1, 600, 99) // same lease again
	if f.c.Version != 0 {
		t.Fatal("a duplicate must not close the round on its own")
	}
	f.report(w2, a2, 600, 1)
	if got := f.c.Weights[0]; math.Abs(float64(got)-1) > 1e-6 {
		t.Errorf("got weight %v, want 1: the duplicate delta of 99 must not count", got)
	}
}

func TestResultForUnknownLeaseIsDiscarded(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w := f.join("w1")
	a := f.assignment(w)
	a.LeaseID = "deadbeefdeadbeefdeadbeefdeadbeef"
	f.report(w, a, 600, 50)
	if f.c.Version != 0 {
		t.Error("a result for an unknown lease must not advance the version")
	}
	if got := f.c.Weights[0]; got != 0 {
		t.Errorf("got weight %v, want 0: the delta must not be applied", got)
	}
	if f.c.Dropped != 1 {
		t.Errorf("got %d dropped, want 1: the dashboard counts a refused result", f.c.Dropped)
	}
}

// The lease decides which shard a result belongs to, so a worker cannot claim
// another worker's shard.
func TestResultTakesItsShardFromTheLease(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	lying := a1
	lying.Shard = a2.Shard // same lease, someone else's shard
	f.report(w1, lying, 600, 1)
	if _, ok := f.c.Round.Returned[a1.Shard]; !ok {
		t.Errorf("the result should be recorded against the lease's shard %d", a1.Shard)
	}
	if _, ok := f.c.Round.Returned[a2.Shard]; ok {
		t.Errorf("shard %d has not returned and must not be marked as returned", a2.Shard)
	}
}

// Rounds are synchronous: a worker that finishes early waits for the round to
// close rather than running ahead, so a round averages one delta per worker.
func TestWorkerWaitsForTheNextRoundAfterReporting(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w1, w2 := f.join("w1"), f.join("w2")
	a1 := f.assignment(w1)
	f.assignment(w2)

	f.report(w1, a1, 600, 1)
	f.c.Handle(EvTick{Now: f.now})
	f.noMessage(w1)
	if len(f.c.Round.Assigned) != 2 {
		t.Errorf("got %d assigned shards, want 2: one per worker", len(f.c.Round.Assigned))
	}
	if len(f.c.Pending) != 2 {
		t.Errorf("got %d pending shards, want the other 2 held back", len(f.c.Pending))
	}

	// Once the round closes, the next one assigns again.
	f.advanceAlive(f.c.Cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	next := f.assignment(w1)
	if next.BaseVersion != 1 {
		t.Errorf("got base version %d, want 1: the new round trains the new model", next.BaseVersion)
	}
}

// With fewer workers than shards, a round is as wide as the worker pool: that
// is what makes more tabs train an epoch in fewer rounds.
func TestRoundIsAsWideAsTheWorkerPool(t *testing.T) {
	f := newFixture(t, testConfig(10))
	workers := []*Worker{f.join("w1"), f.join("w2"), f.join("w3")}
	for _, w := range workers {
		f.assignment(w)
	}
	if len(f.c.Round.Assigned) != 3 {
		t.Errorf("got %d assigned shards, want 3", len(f.c.Round.Assigned))
	}
	if len(f.c.Pending) != 7 {
		t.Errorf("got %d pending shards, want 7", len(f.c.Pending))
	}
}

func TestDisconnectRequeuesTheShard(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	a := f.assignment(w)
	f.c.Handle(EvDisconnected{WorkerID: w.ID})
	if len(f.c.Workers) != 0 {
		t.Error("the worker should be gone")
	}
	if !f.c.isPending(a.Shard) {
		t.Errorf("shard %d should be pending again", a.Shard)
	}
	if _, ok := f.c.Leases[a.LeaseID]; ok {
		t.Error("the lease should be revoked")
	}
	if f.c.Revoked != 1 {
		t.Errorf("got %d revoked, want 1: the dashboard counts the shard taken back", f.c.Revoked)
	}
}

// Work from a tab that disappeared is not lost: another worker picks the shard
// up and the round still closes.
func TestShardSurvivesItsWorkerLeaving(t *testing.T) {
	f := newFixture(t, testConfig(1))
	w1 := f.join("w1")
	a1 := f.assignment(w1)
	f.c.Handle(EvDisconnected{WorkerID: w1.ID})

	w2 := f.join("w2")
	a2 := f.assignment(w2)
	if a2.Shard != a1.Shard {
		t.Fatalf("got shard %d, want the requeued %d", a2.Shard, a1.Shard)
	}
	f.report(w2, a2, 600, 1)
	if f.c.Version != 1 {
		t.Errorf("got version %d, want 1", f.c.Version)
	}
}

// A result from the old lease of a worker that disconnected and came back must
// not be applied twice.
func TestResultFromRevokedLeaseIsDiscarded(t *testing.T) {
	f := newFixture(t, testConfig(1))
	w1 := f.join("w1")
	a1 := f.assignment(w1)
	f.c.Handle(EvDisconnected{WorkerID: w1.ID})

	w2 := f.join("w2")
	a2 := f.assignment(w2)
	if a2.Shard != a1.Shard {
		t.Fatalf("got shard %d, want the requeued %d", a2.Shard, a1.Shard)
	}
	f.report(w2, a2, 600, 1) // the shard returns through its new lease
	if f.c.Version != 1 {
		t.Fatalf("got version %d, want 1", f.c.Version)
	}
	f.report(w1, a1, 600, 7) // the old tab's result arrives afterwards
	if got := f.c.Weights[0]; math.Abs(float64(got)-1) > 1e-6 {
		t.Errorf("got weight %v, want 1: the revoked lease's delta of 7 must not land", got)
	}
	if f.c.Version != 1 {
		t.Errorf("got version %d, want 1: a discarded result must not close a round", f.c.Version)
	}
}

// NaN deltas never reach the model, and the shard is retried.
func TestSanityCheckRejectsNaNDeltas(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.report(w1, a1, 600, 1)
	f.report(w2, a2, 600, float32(math.NaN()))

	if math.IsNaN(float64(f.c.Weights[0])) {
		t.Fatal("a NaN delta reached the model")
	}
	if got := f.c.Weights[0]; math.Abs(float64(got)-1) > 1e-6 {
		t.Errorf("got weight %v, want 1 from the one good update", got)
	}
	if !f.c.Done[a1.Shard] {
		t.Error("the good shard should count towards the epoch")
	}
	if f.c.Done[a2.Shard] {
		t.Error("the rejected shard must not count towards the epoch")
	}
	if !f.c.isPending(a2.Shard) && f.c.Round.Assigned[a2.Shard] == nil {
		t.Error("the rejected shard should be retried")
	}
	if f.c.Dropped != 1 {
		t.Errorf("got %d dropped, want 1: the sanity check's reject is waste", f.c.Dropped)
	}
}

// An epoch is every shard returned once; then the whole set becomes pending
// again and the epoch counter moves.
func TestEpochCompletesWhenEveryShardHasReturned(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.report(w1, a1, 600, 1)
	f.report(w2, a2, 600, 1)

	if f.c.Epoch != 1 {
		t.Errorf("got epoch %d, want 1", f.c.Epoch)
	}
	if len(f.c.Done) != 0 {
		t.Error("the returned set should reset for the new epoch")
	}
	// Both workers were reassigned as the new epoch opened.
	if len(f.c.Pending)+len(f.c.Round.Assigned) != 2 {
		t.Errorf("got %d pending and %d assigned, want 2 shards in play",
			len(f.c.Pending), len(f.c.Round.Assigned))
	}
	next := f.assignment(w1)
	if next.BaseVersion != 1 {
		t.Errorf("got base version %d, want 1: the new epoch trains the new model", next.BaseVersion)
	}
}

func TestEpochNeedsEveryShard(t *testing.T) {
	f := newFixture(t, testConfig(3))
	w := f.join("w1")
	for i := 0; i < 2; i++ {
		f.report(w, f.assignment(w), 600, 1)
	}
	if f.c.Epoch != 0 {
		t.Errorf("got epoch %d, want 0: one shard is still outstanding", f.c.Epoch)
	}
	f.report(w, f.assignment(w), 600, 1)
	if f.c.Epoch != 1 {
		t.Errorf("got epoch %d, want 1", f.c.Epoch)
	}
}

// A result that arrives after its round closed is buffered and down-weighted
// rather than thrown away, under the default strategy.
//
// The round closes on a quorum of one in four, so the three shards that have
// not returned go back to the queue. Only worker "a" is idle to pick one up,
// which leaves the slow worker's shard still pending when its result finally
// arrives: the shard has not been reassigned, so there is no fresher result to
// prefer and the late one counts.
func TestLateResultIsCarriedIntoTheNextRound(t *testing.T) {
	cfg := testConfig(4)
	cfg.Quorum = 0.25
	cfg.Strategy = StrategyDownWeight
	f := newFixture(t, cfg)
	a, b, c, slow := f.join("a"), f.join("b"), f.join("c"), f.join("z-slow")
	aFirst, _, _, aSlow := f.assignment(a), f.assignment(b), f.assignment(c), f.assignment(slow)

	f.report(a, aFirst, 600, 1)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if f.c.Version != 1 {
		t.Fatalf("got version %d, want 1: one of four shards meets a 25%% quorum", f.c.Version)
	}

	// The slow worker reports a version late, so it lands in the late buffer.
	f.report(slow, aSlow, 600, 4)
	if len(f.c.LateBuf) != 1 {
		t.Fatalf("got %d buffered updates, want 1", len(f.c.LateBuf))
	}

	// Closing the next round applies it at staleness 1, so at weight 1/2:
	// (600*1*0 + 600*0.5*4) / (600 + 300) = 4/3.
	before := f.c.Weights[0]
	f.report(a, f.assignment(a), 600, 0)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if f.c.Version != 2 {
		t.Fatalf("got version %d, want 2", f.c.Version)
	}
	if got := f.c.Weights[0] - before; math.Abs(float64(got)-4.0/3) > 1e-6 {
		t.Errorf("got a change of %v, want 4/3 from the down-weighted late update", got)
	}
	if !f.c.Done[aSlow.Shard] {
		t.Error("the late shard should count towards the epoch once it is used")
	}
	if f.c.LateAccepted != 1 || f.c.Dropped != 0 {
		t.Errorf("got %d late accepted and %d dropped, want 1 and 0",
			f.c.LateAccepted, f.c.Dropped)
	}
}

// Under the drop strategy the same late result is discarded and its shard
// retried, which is the trade-off experiment E4 measures.
func TestLateResultIsDroppedUnderTheDropStrategy(t *testing.T) {
	cfg := testConfig(4)
	cfg.Quorum = 0.25
	cfg.Strategy = StrategyDrop
	f := newFixture(t, cfg)
	a, b, c, slow := f.join("a"), f.join("b"), f.join("c"), f.join("z-slow")
	aFirst, _, _, aSlow := f.assignment(a), f.assignment(b), f.assignment(c), f.assignment(slow)

	f.report(a, aFirst, 600, 1)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	f.report(slow, aSlow, 600, 4)

	before := f.c.Weights[0]
	f.report(a, f.assignment(a), 600, 0)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if got := f.c.Weights[0] - before; got != 0 {
		t.Errorf("got a change of %v, want 0: a stale update is dropped", got)
	}
	if f.c.Done[aSlow.Shard] {
		t.Error("a dropped shard must not count towards the epoch")
	}
	if !f.c.isPending(aSlow.Shard) && f.c.Round.Assigned[aSlow.Shard] == nil {
		t.Error("a dropped shard should be retried")
	}
	if f.c.LateAccepted != 0 || f.c.Dropped != 1 {
		t.Errorf("got %d late accepted and %d dropped, want 0 and 1",
			f.c.LateAccepted, f.c.Dropped)
	}
}

// Two results for one shard in a single version are a duplicate, however they
// arrive: the fresher one wins and the buffered one is discarded.
func TestBufferedResultLosesToAFreshOneForTheSameShard(t *testing.T) {
	cfg := testConfig(2)
	cfg.Quorum = 0.5
	f := newFixture(t, cfg)
	a, slow := f.join("a"), f.join("z-slow")
	aFirst, aSlow := f.assignment(a), f.assignment(slow)

	f.report(a, aFirst, 600, 1)
	f.advanceAlive(cfg.RoundDeadline + time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if f.c.Version != 1 {
		t.Fatalf("got version %d, want 1", f.c.Version)
	}

	// The slow worker's shard was requeued and handed to "a", so two results
	// for it are now in flight.
	reassigned := f.assignment(a)
	if reassigned.Shard != aSlow.Shard {
		t.Fatalf("got shard %d, want the requeued %d", reassigned.Shard, aSlow.Shard)
	}
	f.report(slow, aSlow, 600, 9) // the stale one arrives first
	f.report(a, reassigned, 600, 1)

	if f.c.Version != 2 {
		t.Fatalf("got version %d, want 2", f.c.Version)
	}
	// Only the fresh delta of 1 applies: 1 from round 0 plus 1 here.
	if got := f.c.Weights[0]; math.Abs(float64(got)-2) > 1e-6 {
		t.Errorf("got weight %v, want 2: the duplicate delta of 9 must not land", got)
	}
}

func TestGetWeightsSendsTheCurrentModel(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w := f.join("w1")
	f.assignment(w) // drain the assign message
	f.c.Handle(EvGetWeights{WorkerID: w.ID, Version: 0})

	select {
	case buf := <-w.Out:
		frame, err := protocol.Decode(buf, model.NumParams)
		if err != nil {
			t.Fatal(err)
		}
		if frame.Kind != protocol.KindWeights {
			t.Errorf("got frame kind %d, want weights", frame.Kind)
		}
		if frame.Version != 0 {
			t.Errorf("got version %d, want 0", frame.Version)
		}
		if len(frame.Values) != model.NumParams {
			t.Errorf("got %d values, want %d", len(frame.Values), model.NumParams)
		}
	default:
		t.Fatal("no weights frame was queued")
	}
}

func TestGetWeightsForAnUnknownWorkerIsIgnored(t *testing.T) {
	f := newFixture(t, testConfig(2))
	f.c.Handle(EvGetWeights{WorkerID: "nobody", Version: 0})
}

func TestHeartbeatRefreshesLiveness(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w := f.join("w1")
	joined := w.LastBeat
	f.advance(3 * time.Second)
	f.c.Handle(EvHeartbeat{WorkerID: w.ID, NumTensors: 42, Busy: true})
	if !w.LastBeat.After(joined) {
		t.Error("the heartbeat should move LastBeat forward")
	}
	if w.NumTensors != 42 || !w.Busy {
		t.Errorf("got %d tensors busy=%v, want 42 and true", w.NumTensors, w.Busy)
	}
}

func TestUnknownEventIsIgnored(t *testing.T) {
	f := newFixture(t, testConfig(2))
	f.c.Handle("not an event")
	f.c.Handle(EvHeartbeat{WorkerID: "nobody"})
}

// A full outbound queue must not wedge the loop: the worker's writer goroutine
// is gone or stuck, and every other worker has to keep going.
func TestFullOutboundQueueDoesNotBlockTheLoop(t *testing.T) {
	f := newFixture(t, testConfig(8))
	w := &Worker{ID: "slow", Label: "slow", Out: make(chan []byte)} // unbuffered, nobody reading
	done := make(chan struct{})
	go func() {
		f.c.Handle(EvWorkerJoined{W: w})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("the state loop blocked on a worker that is not reading")
	}
}

// Many rounds in sequence must not leak leases or pending shards.
func TestRepeatedRoundsStayConsistent(t *testing.T) {
	f := newFixture(t, testConfig(5))
	workers := []*Worker{f.join("w1"), f.join("w2")}
	for round := 0; round < 40; round++ {
		for _, w := range workers {
			select {
			case buf := <-w.Out:
				var a protocol.Assign
				if err := json.Unmarshal(buf, &a); err != nil {
					t.Fatal(err)
				}
				f.report(w, a, 600, 0.001)
			default:
			}
		}
		f.advanceAlive(2 * time.Second)
		f.c.Handle(EvTick{Now: f.now})
	}
	if len(f.c.Leases) > len(workers) {
		t.Errorf("got %d leases for %d workers: leases are leaking", len(f.c.Leases), len(workers))
	}
	if len(f.c.Pending) > f.c.Cfg.NumShards {
		t.Errorf("got %d pending shards, more than the %d that exist", len(f.c.Pending), f.c.Cfg.NumShards)
	}
	if f.c.Epoch < 1 {
		t.Errorf("got epoch %d, want at least 1 after 40 rounds", f.c.Epoch)
	}
	for shard := range f.c.Done {
		if shard < 0 || shard >= f.c.Cfg.NumShards {
			t.Errorf("shard %d is outside the shard range", shard)
		}
	}
}

// A tab that goes quiet is dropped after Cfg.DeadAfter even though its socket
// never closed, and its shard goes back to the queue. Closing its outbound
// channel is what hangs up the connection.
func TestQuietWorkerIsReaped(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	a := f.assignment(w)

	f.advance(f.c.Cfg.DeadAfter - time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if len(f.c.Workers) != 1 {
		t.Fatal("the worker went quiet one second ago; it is not dead yet")
	}

	f.advance(time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if len(f.c.Workers) != 0 {
		t.Error("the quiet worker should be gone")
	}
	if !f.c.isPending(a.Shard) {
		t.Errorf("shard %d should be pending again", a.Shard)
	}
	if _, ok := f.c.Leases[a.LeaseID]; ok {
		t.Error("the lease should be revoked")
	}
	if _, open := <-w.Out; open {
		t.Error("the outbound channel should be closed, which ends the connection")
	}
}

func TestHeartbeatKeepsAWorkerAlive(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	for i := 0; i < 5; i++ {
		f.advance(f.c.Cfg.DeadAfter - time.Second)
		f.c.Handle(EvHeartbeat{WorkerID: w.ID})
		f.c.Handle(EvTick{Now: f.now})
	}
	if len(f.c.Workers) != 1 {
		t.Error("a worker that keeps heartbeating must never be reaped")
	}
}

// The point of the timeout: a round does not wait for a tab that died, so the
// survivor's result closes it and training moves on.
func TestRoundClosesAfterAStragglerDies(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w1, w2 := f.join("w1"), f.join("w2")
	a1, a2 := f.assignment(w1), f.assignment(w2)
	f.report(w1, a1, 600, 1)
	if f.c.Version != 0 {
		t.Fatalf("got version %d, want 0: the round is still waiting for w2", f.c.Version)
	}

	f.advance(f.c.Cfg.DeadAfter)
	f.c.Handle(EvHeartbeat{WorkerID: w1.ID}) // w1 is alive; w2 has gone quiet
	f.c.Handle(EvTick{Now: f.now})

	if len(f.c.Workers) != 1 {
		t.Fatalf("got %d workers, want only the live one", len(f.c.Workers))
	}
	if f.c.Version != 1 {
		t.Errorf("got version %d, want 1: w1's result should have closed the round", f.c.Version)
	}
	if f.c.Done[a2.Shard] {
		t.Errorf("shard %d never returned; it must not count towards the epoch", a2.Shard)
	}
	if !f.c.isPending(a2.Shard) && f.c.Round.Assigned[a2.Shard] == nil {
		t.Errorf("shard %d should be retried", a2.Shard)
	}
}

// revocation reads the next revoke message queued for a worker.
func (f *fixture) revocation(w *Worker) protocol.Revoke {
	f.t.Helper()
	select {
	case buf := <-w.Out:
		var r protocol.Revoke
		if err := json.Unmarshal(buf, &r); err != nil {
			f.t.Fatalf("worker %s: %v", w.ID, err)
		}
		if r.Type != protocol.TypeRevoke {
			f.t.Fatalf("worker %s: got message type %q, want revoke", w.ID, r.Type)
		}
		return r
	default:
		f.t.Fatalf("worker %s: no revoke queued", w.ID)
		return protocol.Revoke{}
	}
}

// A tab that heartbeats but never finishes keeps its lease until the round
// deadline plus the grace period, then loses it and is told to stop.
func TestExpiredLeaseIsRevoked(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	a := f.assignment(w)

	f.advanceAlive(f.c.Cfg.RoundDeadline + f.c.Cfg.LeaseGrace - time.Second)
	f.c.Handle(EvTick{Now: f.now})
	if _, ok := f.c.Leases[a.LeaseID]; !ok {
		t.Fatal("the lease still has a second of grace left")
	}

	f.advanceAlive(time.Second)
	f.c.Handle(EvTick{Now: f.now})

	if _, ok := f.c.Leases[a.LeaseID]; ok {
		t.Error("a lease past its expiry should be revoked")
	}
	if len(f.c.Workers) != 1 {
		t.Error("the tab is alive and heartbeating; only its lease expired")
	}
	if got := f.revocation(w).LeaseID; got != a.LeaseID {
		t.Errorf("got revoke for lease %q, want %q", got, a.LeaseID)
	}
	if !f.c.Done[a.Shard] && !f.c.isPending(a.Shard) && f.c.Round.Assigned[a.Shard] == nil {
		t.Errorf("shard %d should be back in the queue", a.Shard)
	}
}

// A result for an expired lease is work the coordinator has moved past.
func TestResultForAnExpiredLeaseIsDiscarded(t *testing.T) {
	f := newFixture(t, testConfig(4))
	w := f.join("w1")
	a := f.assignment(w)

	f.advanceAlive(f.c.Cfg.RoundDeadline + f.c.Cfg.LeaseGrace)
	f.c.Handle(EvTick{Now: f.now})
	f.report(w, a, 600, 7)

	if f.c.Version != 0 {
		t.Errorf("got version %d, want 0: an expired lease's result must not close a round", f.c.Version)
	}
	if got := f.c.Weights[0]; got != 0 {
		t.Errorf("got weight %v, want 0: the expired lease's delta must not land", got)
	}
}

// One slow worker must not wedge the run. Nothing can reach the quorum while it
// holds the only shard, so the round stays open; when its lease expires the
// shard goes out again and the round closes on the new one.
func TestSlowWorkerDoesNotStallTheRound(t *testing.T) {
	f := newFixture(t, testConfig(2))
	w := f.join("w1")
	first := f.assignment(w)

	f.advanceAlive(f.c.Cfg.RoundDeadline + f.c.Cfg.LeaseGrace)
	f.c.Handle(EvTick{Now: f.now})
	f.revocation(w)

	second := f.assignment(w)
	if second.LeaseID == first.LeaseID {
		t.Fatal("the worker should be working under a fresh lease")
	}
	f.report(w, second, 600, 1)
	if f.c.Version != 1 {
		t.Errorf("got version %d, want 1: the round should close on the reassigned shard", f.c.Version)
	}
}
