package transport

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/model"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/protocol"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/state"
)

// harness runs a real state loop behind a real HTTP server, so these tests
// exercise the whole path a tab takes: upgrade, hello, welcome, assignment,
// weights, result.
type harness struct {
	t      *testing.T
	srv    *httptest.Server
	server *Server
	coord  *state.Coordinator
	cancel context.CancelFunc
}

func newHarness(t *testing.T, shards int) *harness {
	t.Helper()
	cfg := state.DefaultConfig()
	cfg.NumShards = shards
	cfg.HeartbeatInterval = 50 * time.Millisecond
	return newHarnessWith(t, cfg)
}

func newHarnessWith(t *testing.T, cfg state.Config) *harness {
	t.Helper()
	coord, err := state.New(state.Options{
		Cfg:     cfg,
		Weights: model.InitWeights(1),
		Evaluate: func([]float32) (model.EvalResult, error) {
			return model.EvalResult{Accuracy: 0.42, Loss: 0.5, Samples: 1}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	events := make(chan any, 64)
	go coord.Run(ctx, events)

	server := NewServer(events, cfg)
	mux := http.NewServeMux()
	mux.Handle("/ws/worker", server.WorkerHandler())
	mux.Handle("/status", server.StatusHandler())
	mux.Handle("/ws/dashboard", server.DashboardHandler())
	h := &harness{t: t, srv: httptest.NewServer(mux), server: server, coord: coord, cancel: cancel}
	t.Cleanup(func() {
		h.srv.Close()
		cancel()
	})
	return h
}

func (h *harness) wsURL() string {
	return "ws" + strings.TrimPrefix(h.srv.URL, "http") + "/ws/worker"
}

// tab is a test stand-in for a browser tab.
type tab struct {
	t    *testing.T
	conn *websocket.Conn
	ctx  context.Context
}

func (h *harness) dial() *tab {
	h.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	h.t.Cleanup(cancel)
	conn, _, err := websocket.Dial(ctx, h.wsURL(), nil)
	if err != nil {
		h.t.Fatal(err)
	}
	conn.SetReadLimit(int64(protocol.HeaderSize+4*model.NumParams) + 1024)
	h.t.Cleanup(func() { conn.CloseNow() })
	return &tab{t: h.t, conn: conn, ctx: ctx}
}

func (tb *tab) send(msg any) {
	tb.t.Helper()
	buf, err := json.Marshal(msg)
	if err != nil {
		tb.t.Fatal(err)
	}
	if err := tb.conn.Write(tb.ctx, websocket.MessageText, buf); err != nil {
		tb.t.Fatal(err)
	}
}

func (tb *tab) sendRaw(typ websocket.MessageType, buf []byte) error {
	return tb.conn.Write(tb.ctx, typ, buf)
}

// readJSON reads the next text message into v.
func (tb *tab) readJSON(v any) {
	tb.t.Helper()
	ctx, cancel := context.WithTimeout(tb.ctx, 5*time.Second)
	defer cancel()
	typ, buf, err := tb.conn.Read(ctx)
	if err != nil {
		tb.t.Fatal(err)
	}
	if typ != websocket.MessageText {
		tb.t.Fatalf("got a %v message, want text", typ)
	}
	if err := json.Unmarshal(buf, v); err != nil {
		tb.t.Fatalf("%v in %s", err, buf)
	}
}

func (tb *tab) readFrame() protocol.Frame {
	tb.t.Helper()
	ctx, cancel := context.WithTimeout(tb.ctx, 10*time.Second)
	defer cancel()
	typ, buf, err := tb.conn.Read(ctx)
	if err != nil {
		tb.t.Fatal(err)
	}
	if typ != websocket.MessageBinary {
		tb.t.Fatalf("got a %v message, want binary", typ)
	}
	frame, err := protocol.Decode(buf, model.NumParams)
	if err != nil {
		tb.t.Fatal(err)
	}
	return frame
}

// hello completes the handshake and returns the welcome.
func (tb *tab) hello(label string) protocol.Welcome {
	tb.t.Helper()
	tb.send(protocol.Hello{Type: protocol.TypeHello, Backend: "webgpu", Label: label})
	var w protocol.Welcome
	tb.readJSON(&w)
	return w
}

func (tb *tab) assignment() protocol.Assign {
	tb.t.Helper()
	var a protocol.Assign
	tb.readJSON(&a)
	if a.Type != protocol.TypeAssign {
		tb.t.Fatalf("got message type %q, want assign", a.Type)
	}
	return a
}

// eventually polls until cond holds, so tests never sleep for a fixed time.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func (h *harness) status() state.Snapshot {
	h.t.Helper()
	res, err := http.Get(h.srv.URL + "/status")
	if err != nil {
		h.t.Fatal(err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		h.t.Fatalf("got status %d, want 200", res.StatusCode)
	}
	var snap state.Snapshot
	if err := json.NewDecoder(res.Body).Decode(&snap); err != nil {
		h.t.Fatal(err)
	}
	return snap
}

// The page is fed by this stream and nothing else, so it has to keep arriving
// on its own: one snapshot per tick, with the state a tile and a counter read.
func TestDashboardStreamsSnapshots(t *testing.T) {
	h := newHarness(t, 4)
	tb := h.dial()
	tb.hello("tab-1")

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	conn, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(h.srv.URL, "http")+"/ws/dashboard", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.CloseNow()

	for i := range 2 {
		_, buf, err := conn.Read(ctx)
		if err != nil {
			t.Fatalf("snapshot %d: %v", i, err)
		}
		var snap state.Snapshot
		if err := json.Unmarshal(buf, &snap); err != nil {
			t.Fatalf("snapshot %d: %v", i, err)
		}
		if snap.NumShards != 4 {
			t.Errorf("snapshot %d: got %d shards, want 4", i, snap.NumShards)
		}
		if len(snap.Workers) != 1 || snap.Workers[0].Label != "tab-1" {
			t.Errorf("snapshot %d: got workers %+v, want the one tab", i, snap.Workers)
		}
	}
}

func TestHandshakeAndAssignment(t *testing.T) {
	h := newHarness(t, 4)
	tb := h.dial()

	welcome := tb.hello("tab-1")
	if welcome.Type != protocol.TypeWelcome {
		t.Errorf("got type %q, want welcome", welcome.Type)
	}
	if welcome.WorkerID == "" {
		t.Error("the welcome should carry a worker ID")
	}
	if welcome.HeartbeatMs != 50 {
		t.Errorf("got heartbeat %d ms, want the configured 50", welcome.HeartbeatMs)
	}
	if welcome.Config.BatchSize != 32 || welcome.Config.LearningRate != 0.05 {
		t.Errorf("got config %+v, want batch 32 at 0.05", welcome.Config)
	}

	a := tb.assignment()
	if a.Shard != 0 || a.BaseVersion != 0 || a.LeaseID == "" {
		t.Errorf("got %+v, want shard 0 at version 0 with a lease", a)
	}
	if _, err := protocol.ParseLeaseID(a.LeaseID); err != nil {
		t.Errorf("lease ID is not the hex form: %v", err)
	}
}

func TestGetWeightsReturnsAFrame(t *testing.T) {
	h := newHarness(t, 2)
	tb := h.dial()
	tb.hello("tab-1")
	a := tb.assignment()

	tb.send(protocol.GetWeights{Type: protocol.TypeGetWeights, Version: a.BaseVersion})
	frame := tb.readFrame()
	if frame.Kind != protocol.KindWeights {
		t.Errorf("got frame kind %d, want weights", frame.Kind)
	}
	if frame.Version != uint32(a.BaseVersion) {
		t.Errorf("got version %d, want %d", frame.Version, a.BaseVersion)
	}
	if len(frame.Values) != model.NumParams {
		t.Fatalf("got %d values, want %d", len(frame.Values), model.NumParams)
	}
	if !frame.LeaseID.IsZero() {
		t.Error("a weights frame should carry the zero lease ID")
	}
	// Glorot-initialised weights are not all zero.
	nonZero := false
	for _, v := range frame.Values {
		if v != 0 {
			nonZero = true
			break
		}
	}
	if !nonZero {
		t.Error("the weights frame is all zeros")
	}
}

// The full round trip: a tab reports a delta and the model moves.
func TestResultFrameReachesTheModel(t *testing.T) {
	h := newHarness(t, 1)
	tb := h.dial()
	tb.hello("tab-1")
	a := tb.assignment()

	leaseID, err := protocol.ParseLeaseID(a.LeaseID)
	if err != nil {
		t.Fatal(err)
	}
	delta := make([]float32, model.NumParams)
	for i := range delta {
		delta[i] = 0.5
	}
	if err := tb.sendRaw(websocket.MessageBinary, protocol.Encode(protocol.Frame{
		Kind:        protocol.KindResult,
		Version:     uint32(a.BaseVersion),
		LeaseID:     leaseID,
		SampleCount: 600,
		Values:      delta,
	})); err != nil {
		t.Fatal(err)
	}

	eventually(t, "the round to close", func() bool { return h.status().Version == 1 })
	snap := h.status()
	if snap.Round != 1 {
		t.Errorf("got round %d, want 1", snap.Round)
	}
	if snap.Accuracy != 0.42 {
		t.Errorf("got accuracy %v, want the evaluator's 0.42", snap.Accuracy)
	}
	// The single delta is the whole average, so every weight moved by 0.5.
	if got := tb.assignment(); got.BaseVersion != 1 {
		t.Errorf("got base version %d for the next assignment, want 1", got.BaseVersion)
	}
}

func TestHeartbeatIsForwarded(t *testing.T) {
	h := newHarness(t, 2)
	tb := h.dial()
	tb.hello("tab-1")
	tb.assignment()

	tb.send(protocol.Heartbeat{Type: protocol.TypeHeartbeat, NumTensors: 77, Busy: true})
	eventually(t, "the heartbeat to arrive", func() bool {
		for _, w := range h.status().Workers {
			if w.NumTensors == 77 {
				return true
			}
		}
		return false
	})
}

func TestStatusReportsWorkersAndShards(t *testing.T) {
	h := newHarness(t, 8)
	first, second := h.dial(), h.dial()
	first.hello("tab-1")
	second.hello("tab-2")
	a1, a2 := first.assignment(), second.assignment()
	if a1.Shard == a2.Shard {
		t.Errorf("both tabs got shard %d", a1.Shard)
	}

	eventually(t, "both workers to show up", func() bool { return len(h.status().Workers) == 2 })
	snap := h.status()
	if snap.NumShards != 8 {
		t.Errorf("got %d shards, want 8", snap.NumShards)
	}
	if snap.Assigned != 2 {
		t.Errorf("got %d assigned shards, want 2", snap.Assigned)
	}
	if snap.Pending != 6 {
		t.Errorf("got %d pending shards, want 6", snap.Pending)
	}
	for _, w := range snap.Workers {
		if w.State != "training" || w.Shard == nil {
			t.Errorf("worker %s is %q on shard %v, want training on a shard", w.Label, w.State, w.Shard)
		}
		if w.Backend != "webgpu" {
			t.Errorf("got backend %q, want webgpu", w.Backend)
		}
	}
}

// A tab that closes mid-shard must give its work back, which is the whole point
// of the project; the lease is revoked and the shard requeued.
func TestClosingATabRequeuesItsShard(t *testing.T) {
	h := newHarness(t, 1)
	tb := h.dial()
	tb.hello("tab-1")
	a := tb.assignment()

	tb.conn.CloseNow()
	eventually(t, "the worker to be dropped", func() bool { return len(h.status().Workers) == 0 })

	// A new tab picks the same shard up.
	next := h.dial()
	next.hello("tab-2")
	again := next.assignment()
	if again.Shard != a.Shard {
		t.Errorf("got shard %d, want the requeued %d", again.Shard, a.Shard)
	}
	if again.LeaseID == a.LeaseID {
		t.Error("the new assignment should carry a new lease")
	}
}

func TestCleanCloseIsHandled(t *testing.T) {
	h := newHarness(t, 2)
	tb := h.dial()
	tb.hello("tab-1")
	tb.assignment()
	if err := tb.conn.Close(websocket.StatusNormalClosure, "done"); err != nil {
		t.Fatal(err)
	}
	eventually(t, "the worker to be dropped", func() bool { return len(h.status().Workers) == 0 })
}

func TestFirstMessageMustBeHello(t *testing.T) {
	h := newHarness(t, 2)
	tb := h.dial()
	tb.send(protocol.Heartbeat{Type: protocol.TypeHeartbeat})
	// The connection is dropped and no worker ever joins.
	eventually(t, "the connection to be refused", func() bool { return len(h.status().Workers) == 0 })
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if _, _, err := tb.conn.Read(ctx); err == nil {
		t.Error("the connection should have been closed")
	}
}

func TestBinaryFirstMessageIsRefused(t *testing.T) {
	h := newHarness(t, 2)
	tb := h.dial()
	if err := tb.sendRaw(websocket.MessageBinary, []byte{1, 2, 3}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if _, _, err := tb.conn.Read(ctx); err == nil {
		t.Error("the connection should have been closed")
	}
}

// Nonsense from a tab must not take the coordinator down with it.
func TestMalformedMessagesAreSurvived(t *testing.T) {
	h := newHarness(t, 2)
	tb := h.dial()
	tb.hello("tab-1")
	a := tb.assignment()

	if err := tb.sendRaw(websocket.MessageText, []byte("not json")); err != nil {
		t.Fatal(err)
	}
	if err := tb.sendRaw(websocket.MessageBinary, []byte{9, 9, 9}); err != nil {
		t.Fatal(err)
	}
	// A frame of the right size but the wrong kind, and one with no lease.
	if err := tb.sendRaw(websocket.MessageBinary, protocol.Encode(protocol.Frame{
		Kind: protocol.KindWeights, Values: make([]float32, model.NumParams),
	})); err != nil {
		t.Fatal(err)
	}
	if err := tb.sendRaw(websocket.MessageBinary, protocol.Encode(protocol.Frame{
		Kind: protocol.KindResult, Version: uint32(a.BaseVersion),
		SampleCount: 600, Values: make([]float32, model.NumParams),
	})); err != nil {
		t.Fatal(err)
	}
	tb.send(map[string]string{"type": "something_new"}) // forward compatibility

	// The connection still works and the model has not moved.
	tb.send(protocol.Heartbeat{Type: protocol.TypeHeartbeat, NumTensors: 5, Busy: true})
	eventually(t, "the heartbeat after the junk", func() bool {
		for _, w := range h.status().Workers {
			if w.NumTensors == 5 {
				return true
			}
		}
		return false
	})
	if v := h.status().Version; v != 0 {
		t.Errorf("got version %d, want 0: none of that should have aggregated", v)
	}
}

func TestSnapshotTimesOutWhenTheLoopIsGone(t *testing.T) {
	// An unbuffered channel nobody reads stands in for a stopped loop.
	server := NewServer(make(chan any), state.DefaultConfig())
	if _, ok := server.Snapshot(context.Background(), 50*time.Millisecond); ok {
		t.Error("Snapshot should report failure when the loop does not answer")
	}
}

func TestStatusFailsLoudlyWithoutALoop(t *testing.T) {
	server := NewServer(make(chan any), state.DefaultConfig())
	rec := httptest.NewRecorder()
	server.StatusHandler()(rec, httptest.NewRequest(http.MethodGet, "/status", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Errorf("got status %d, want 503", rec.Code)
	}
}

// Five tabs training together is milestone 3's target shape, so the transport
// has to hold up with all of them reporting at once.
func TestFiveTabsCompleteAnEpoch(t *testing.T) {
	const shards = 10
	h := newHarness(t, shards)
	tabs := make([]*tab, 5)
	for i := range tabs {
		tabs[i] = h.dial()
		tabs[i].hello("tab")
	}

	delta := make([]float32, model.NumParams)
	for i := range delta {
		delta[i] = 0.01
	}
	// Each tab reports whatever it is given until the epoch is done.
	for epochDone := false; !epochDone; {
		for _, tb := range tabs {
			a := tb.assignment()
			leaseID, err := protocol.ParseLeaseID(a.LeaseID)
			if err != nil {
				t.Fatal(err)
			}
			if err := tb.sendRaw(websocket.MessageBinary, protocol.Encode(protocol.Frame{
				Kind: protocol.KindResult, Version: uint32(a.BaseVersion),
				LeaseID: leaseID, SampleCount: 600, Values: delta,
			})); err != nil {
				t.Fatal(err)
			}
		}
		snap := h.status()
		epochDone = snap.Epoch >= 1
	}
	snap := h.status()
	if snap.Epoch < 1 {
		t.Errorf("got epoch %d, want at least 1", snap.Epoch)
	}
	if len(snap.Workers) != 5 {
		t.Errorf("got %d workers, want 5", len(snap.Workers))
	}
	if snap.Version < 2 {
		t.Errorf("got version %d, want at least 2 after an epoch of %d shards", snap.Version, shards)
	}
}

// A tab that stops heartbeating is hung up on, not waited for: the coordinator
// drops it after DeadAfter, closes its connection and requeues its shard. This
// is the case a closed socket cannot cover, where a frozen tab holds its
// connection open while training nothing.
func TestQuietTabIsHungUpOn(t *testing.T) {
	cfg := state.DefaultConfig()
	cfg.NumShards = 4
	cfg.HeartbeatInterval = 50 * time.Millisecond
	cfg.DeadAfter = 100 * time.Millisecond
	h := newHarnessWith(t, cfg)

	tb := h.dial()
	tb.hello("frozen-tab")
	assigned := tb.assignment()

	// No heartbeat ever follows. Reading until the error is how the tab learns
	// the coordinator closed the connection.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	var err error
	for err == nil {
		_, _, err = tb.conn.Read(ctx)
	}
	if ctx.Err() != nil {
		t.Fatal("the coordinator never closed the connection of a tab that stopped heartbeating")
	}

	eventually(t, "the frozen tab's shard to be requeued", func() bool {
		snap := h.status()
		return len(snap.Workers) == 0 && snap.Pending == cfg.NumShards && snap.OpenLeases == 0
	})
	if h.status().DoneShards != 0 {
		t.Errorf("shard %d never returned; it must not count towards the epoch", assigned.Shard)
	}
}
