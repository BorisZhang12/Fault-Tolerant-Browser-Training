// Package transport connects browser tabs to the state loop. A connection owns
// two goroutines, a reader and a writer, and neither touches coordinator state:
// the reader turns frames into events, and the writer drains that worker's
// outbound queue. Everything they learn reaches the loop as an event.
package transport

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/coder/websocket"

	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/model"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/protocol"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/state"
)

// outboundQueue is how many messages may wait for one worker. A tab that is not
// reading gets its messages dropped rather than stalling the state loop; the
// queue only has to cover a weights frame and an assignment or two.
const outboundQueue = 8

// Server serves the worker protocol. It holds no training state: the events
// channel is its only connection to the coordinator.
type Server struct {
	events chan<- any
	cfg    state.Config

	// AcceptOptions is applied to every upgrade. The default accepts any
	// origin, because workers are opened from a local page, a harness, or a
	// file:// URL; version 1 has no authentication by design.
	AcceptOptions *websocket.AcceptOptions
}

// NewServer returns a Server that sends events to the state loop.
func NewServer(events chan<- any, cfg state.Config) *Server {
	return &Server{
		events:        events,
		cfg:           cfg,
		AcceptOptions: &websocket.AcceptOptions{InsecureSkipVerify: true},
	}
}

// WorkerHandler serves WS /ws/worker: one tab, one connection.
func (s *Server) WorkerHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, s.AcceptOptions)
		if err != nil {
			log.Printf("transport: upgrade failed: %v", err)
			return
		}
		// A weights frame is 407 KB, so the default read limit is too small for
		// a result frame coming the other way.
		conn.SetReadLimit(int64(protocol.HeaderSize+4*model.NumParams) + 1024)

		// The request context ends when the handler returns, which would kill
		// the connection; the connection's own lifetime governs instead.
		ctx, cancel := context.WithCancel(context.WithoutCancel(r.Context()))
		defer cancel()

		if err := s.serve(ctx, conn); err != nil && !isClosed(err) {
			log.Printf("transport: %v", err)
		}
		conn.CloseNow()
	}
}

// serve runs one worker's whole life: hello, welcome, then its reader loop.
func (s *Server) serve(ctx context.Context, conn *websocket.Conn) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	hello, err := readHello(ctx, conn)
	if err != nil {
		return err
	}
	id, err := newWorkerID()
	if err != nil {
		return err
	}
	worker := &state.Worker{
		ID:      id,
		Label:   hello.Label,
		Backend: hello.Backend,
		Out:     make(chan []byte, outboundQueue),
	}

	// Welcome goes out before the loop knows the worker exists, so a tab can
	// never receive an assignment before its worker ID.
	welcome, err := json.Marshal(protocol.Welcome{
		Type:        protocol.TypeWelcome,
		WorkerID:    id,
		HeartbeatMs: int(s.cfg.HeartbeatInterval.Milliseconds()),
		Config: protocol.TrainConfig{
			BatchSize:    s.cfg.BatchSize,
			LearningRate: s.cfg.LearningRate,
		},
	})
	if err != nil {
		return err
	}
	if err := conn.Write(ctx, websocket.MessageText, welcome); err != nil {
		return err
	}

	if !s.emit(ctx, state.EvWorkerJoined{W: worker}) {
		return errors.New("transport: coordinator is not accepting events")
	}

	writerDone := make(chan struct{})
	go func() {
		defer close(writerDone)
		// The state loop closes Out when it drops this worker, including when it
		// declares a quiet tab dead. Cancelling here unblocks the reader too, so
		// the loop's decision is what closes the connection.
		defer cancel()
		writeLoop(ctx, conn, worker.Out)
	}()

	readErr := s.readLoop(ctx, conn, id)

	// However this connection ended, the loop must hear about it: it revokes
	// the lease, requeues the shard, and closes the outbound channel, which is
	// what ends the writer goroutine.
	notify, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	s.emit(notify, state.EvDisconnected{WorkerID: id})
	select {
	case <-writerDone:
	case <-notify.Done():
	}
	return readErr
}

// readHello waits for the first message, which must be a hello.
func readHello(ctx context.Context, conn *websocket.Conn) (protocol.Hello, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	typ, buf, err := conn.Read(ctx)
	if err != nil {
		return protocol.Hello{}, fmt.Errorf("transport: waiting for hello: %w", err)
	}
	if typ != websocket.MessageText {
		return protocol.Hello{}, errors.New("transport: first message was binary, want hello")
	}
	var hello protocol.Hello
	if err := json.Unmarshal(buf, &hello); err != nil {
		return protocol.Hello{}, fmt.Errorf("transport: cannot read hello: %w", err)
	}
	if hello.Type != protocol.TypeHello {
		return protocol.Hello{}, fmt.Errorf("transport: first message was %q, want hello", hello.Type)
	}
	if hello.Label == "" {
		hello.Label = "tab"
	}
	return hello, nil
}

// readLoop turns everything a worker sends into events for the state loop.
func (s *Server) readLoop(ctx context.Context, conn *websocket.Conn, workerID string) error {
	for {
		typ, buf, err := conn.Read(ctx)
		if err != nil {
			return err
		}
		switch typ {
		case websocket.MessageText:
			if err := s.handleJSON(ctx, buf, workerID); err != nil {
				log.Printf("transport: worker %s: %v", workerID, err)
			}
		case websocket.MessageBinary:
			if err := s.handleFrame(ctx, buf, workerID); err != nil {
				log.Printf("transport: worker %s: %v", workerID, err)
			}
		}
	}
}

func (s *Server) handleJSON(ctx context.Context, buf []byte, workerID string) error {
	var env protocol.Envelope
	if err := json.Unmarshal(buf, &env); err != nil {
		return fmt.Errorf("cannot read message: %w", err)
	}
	switch env.Type {
	case protocol.TypeHeartbeat:
		var hb protocol.Heartbeat
		if err := json.Unmarshal(buf, &hb); err != nil {
			return fmt.Errorf("cannot read heartbeat: %w", err)
		}
		s.emit(ctx, state.EvHeartbeat{WorkerID: workerID, NumTensors: hb.NumTensors, Busy: hb.Busy})
	case protocol.TypeGetWeights:
		var req protocol.GetWeights
		if err := json.Unmarshal(buf, &req); err != nil {
			return fmt.Errorf("cannot read get_weights: %w", err)
		}
		s.emit(ctx, state.EvGetWeights{WorkerID: workerID, Version: req.Version})
	case protocol.TypeError:
		var e protocol.Error
		if err := json.Unmarshal(buf, &e); err == nil {
			log.Printf("transport: worker %s reports %s: %s", workerID, e.Code, e.Message)
		}
	default:
		// Unknown types are ignored on purpose: adding a message type must not
		// break an older peer.
	}
	return nil
}

// handleFrame reads a binary result frame: a weight delta plus the lease it
// belongs to and the sample count behind it.
func (s *Server) handleFrame(ctx context.Context, buf []byte, workerID string) error {
	frame, err := protocol.Decode(buf, model.NumParams)
	if err != nil {
		return err
	}
	if frame.Kind != protocol.KindResult {
		return fmt.Errorf("got frame kind %d, want a result", frame.Kind)
	}
	if frame.LeaseID.IsZero() {
		return errors.New("result frame carries no lease ID")
	}
	s.emit(ctx, state.EvUpdate{U: state.Update{
		LeaseID:     frame.LeaseID.String(),
		WorkerID:    workerID,
		BaseVersion: int(frame.Version),
		Samples:     int(frame.SampleCount),
		Delta:       frame.Values,
	}})
	return nil
}

// emit sends one event to the state loop, reporting whether it got through.
func (s *Server) emit(ctx context.Context, ev any) bool {
	select {
	case s.events <- ev:
		return true
	case <-ctx.Done():
		return false
	}
}

// writeLoop drains one worker's outbound queue until the loop closes it. JSON
// control messages travel as text and weight frames as binary; a message is
// JSON exactly when it starts with '{', since frames start with their kind byte.
func writeLoop(ctx context.Context, conn *websocket.Conn, out <-chan []byte) {
	for {
		select {
		case <-ctx.Done():
			return
		case buf, ok := <-out:
			if !ok {
				return
			}
			typ := websocket.MessageBinary
			if len(buf) > 0 && buf[0] == '{' {
				typ = websocket.MessageText
			}
			writeCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
			err := conn.Write(writeCtx, typ, buf)
			cancel()
			if err != nil {
				if !isClosed(err) {
					log.Printf("transport: write failed: %v", err)
				}
				return
			}
		}
	}
}

// Snapshot asks the state loop for a copy of its state, for /status and the
// dashboard. It returns false if the loop does not answer in time.
func (s *Server) Snapshot(ctx context.Context, wait time.Duration) (state.Snapshot, bool) {
	ctx, cancel := context.WithTimeout(ctx, wait)
	defer cancel()
	reply := make(chan state.Snapshot, 1)
	select {
	case s.events <- state.EvSnapshot{Reply: reply}:
	case <-ctx.Done():
		return state.Snapshot{}, false
	}
	select {
	case snap := <-reply:
		return snap, true
	case <-ctx.Done():
		return state.Snapshot{}, false
	}
}

// StatusHandler serves GET /status: the current round, version, accuracy and
// worker list as JSON. The harness and the end-to-end tests watch this.
func (s *Server) StatusHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		snap, ok := s.Snapshot(r.Context(), 5*time.Second)
		if !ok {
			http.Error(w, "coordinator did not answer", http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		if err := json.NewEncoder(w).Encode(snap); err != nil {
			log.Printf("transport: cannot write status: %v", err)
		}
	}
}

// dashboardTick is how often an open dashboard gets a fresh snapshot. The
// design asks for about once a second, which is also what decides how soon a
// tile can turn red after its tab dies.
const dashboardTick = time.Second

// DashboardHandler serves WS /ws/dashboard: the same snapshot /status returns,
// pushed once a second for as long as the page is open. It is read-only, and
// several dashboards may watch one run.
func (s *Server) DashboardHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, s.AcceptOptions)
		if err != nil {
			log.Printf("transport: dashboard upgrade failed: %v", err)
			return
		}
		defer conn.CloseNow()
		// The dashboard never sends anything, so reading is only how a closed
		// tab ends this loop, instead of it waiting out the next write.
		ctx := conn.CloseRead(r.Context())

		tick := time.NewTicker(dashboardTick)
		defer tick.Stop()
		for {
			snap, ok := s.Snapshot(ctx, 5*time.Second)
			if !ok {
				return // the loop is gone, or the page is
			}
			buf, err := json.Marshal(snap)
			if err != nil {
				log.Printf("transport: cannot marshal a snapshot: %v", err)
				return
			}
			if err := conn.Write(ctx, websocket.MessageText, buf); err != nil {
				if !isClosed(err) {
					log.Printf("transport: dashboard write: %v", err)
				}
				return
			}
			select {
			case <-tick.C:
			case <-ctx.Done():
				return
			}
		}
	}
}

func newWorkerID() (string, error) {
	var buf [8]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", fmt.Errorf("transport: cannot generate a worker ID: %w", err)
	}
	return hex.EncodeToString(buf[:]), nil
}

// isClosed reports whether an error is just the other side going away, which is
// the normal end of a tab's life and not worth logging.
func isClosed(err error) bool {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	switch websocket.CloseStatus(err) {
	case websocket.StatusNormalClosure, websocket.StatusGoingAway, websocket.StatusAbnormalClosure,
		websocket.StatusNoStatusRcvd:
		return true
	}
	return false
}
