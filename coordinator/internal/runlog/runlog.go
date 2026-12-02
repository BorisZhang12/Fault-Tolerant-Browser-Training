// Package runlog writes a run's history to two JSON Lines files,
// runs/<run-id>/events.jsonl and runs/<run-id>/metrics.jsonl.
//
// Every state change in the coordinator becomes one event line, and every
// closed round becomes one metrics line. The experiment scripts read only these
// files, so every chart in the README can be regenerated from a run folder
// without rerunning the training.
package runlog

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Event kinds. Adding a kind is backward compatible: readers filter by kind and
// ignore the ones they do not know.
const (
	KindRunStarted     = "run_started"
	KindWorkerJoined   = "worker_joined"
	KindWorkerLeft     = "worker_left"
	KindAssigned       = "assigned"
	KindResult         = "result"
	KindResultRejected = "result_rejected"
	KindRoundClosed    = "round_closed"
	KindEpochDone      = "epoch_done"
)

// Event is one line of events.jsonl. Optional numbers are pointers because 0 is
// a meaningful shard, version and round.
type Event struct {
	TS   time.Time `json:"ts"`
	Kind string    `json:"kind"`

	WorkerID string `json:"workerId,omitempty"`
	Label    string `json:"label,omitempty"`
	Backend  string `json:"backend,omitempty"`
	LeaseID  string `json:"leaseId,omitempty"`

	Shard       *int `json:"shard,omitempty"`
	Version     *int `json:"version,omitempty"`
	BaseVersion *int `json:"baseVersion,omitempty"`
	Round       *int `json:"round,omitempty"`
	Epoch       *int `json:"epoch,omitempty"`
	Samples     *int `json:"samples,omitempty"`
	Staleness   *int `json:"staleness,omitempty"`
	Workers     *int `json:"workers,omitempty"`

	Norm   *float64 `json:"norm,omitempty"`
	Reason string   `json:"reason,omitempty"`
}

// Int and Float wrap a value for Event's optional fields: runlog.Int(shard).
func Int(v int) *int           { return &v }
func Float(v float64) *float64 { return &v }

// RoundMetrics is one line of metrics.jsonl, written when a round closes.
type RoundMetrics struct {
	TS      time.Time `json:"ts"`
	Round   int       `json:"round"`
	Version int       `json:"version"` // the version this round produced
	Epoch   int       `json:"epoch"`

	Accuracy float64 `json:"accuracy"` // on the coordinator's held-out test set
	Loss     float64 `json:"loss"`

	Assigned int `json:"assigned"` // shards handed out this round
	Returned int `json:"returned"` // results that arrived before the close
	Accepted int `json:"accepted"` // results that reached the aggregation
	Rejected int `json:"rejected"` // dropped by the sanity check
	Stale    int `json:"stale"`    // dropped or down-weighted by staleness
	Samples  int `json:"samples"`  // images behind the accepted updates

	Workers     int     `json:"workers"`
	DurationMs  float64 `json:"durationMs"`  // round open to close
	ElapsedSecs float64 `json:"elapsedSecs"` // since the run started
}

// Logger appends to a run's two files. The state loop owns it, but the mutex
// keeps a line whole even if a connection goroutine ever logs directly.
type Logger struct {
	dir     string
	started time.Time

	mu      sync.Mutex
	events  *os.File
	metrics *os.File
}

// Create makes root/<runID>/ and opens its two files for appending, so
// restarting a coordinator extends a run's history instead of truncating it.
func Create(root, runID string) (*Logger, error) {
	if runID == "" {
		return nil, fmt.Errorf("runlog: run ID is empty")
	}
	dir := filepath.Join(root, runID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	events, err := openAppend(filepath.Join(dir, "events.jsonl"))
	if err != nil {
		return nil, err
	}
	metrics, err := openAppend(filepath.Join(dir, "metrics.jsonl"))
	if err != nil {
		events.Close()
		return nil, err
	}
	return &Logger{dir: dir, started: time.Now(), events: events, metrics: metrics}, nil
}

func openAppend(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
}

// Dir is the run folder, for logging it at startup.
func (l *Logger) Dir() string { return l.dir }

// Started is when this logger was created, the zero of ElapsedSecs.
func (l *Logger) Started() time.Time { return l.started }

// Event appends one event. A zero TS is filled in with the current time.
func (l *Logger) Event(e Event) error {
	if e.TS.IsZero() {
		e.TS = time.Now()
	}
	return l.write(l.events, e)
}

// Round appends one round's metrics, filling in TS and ElapsedSecs if unset.
func (l *Logger) Round(m RoundMetrics) error {
	if m.TS.IsZero() {
		m.TS = time.Now()
	}
	if m.ElapsedSecs == 0 {
		m.ElapsedSecs = m.TS.Sub(l.started).Seconds()
	}
	return l.write(l.metrics, m)
}

// write marshals one record and appends it as a single line, so a reader never
// sees half a record even while the run is in progress.
func (l *Logger) write(f *os.File, record any) error {
	line, err := json.Marshal(record)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	l.mu.Lock()
	defer l.mu.Unlock()
	_, err = f.Write(line)
	return err
}

// Close closes both files, reporting the first error.
func (l *Logger) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	err := l.events.Close()
	if err2 := l.metrics.Close(); err == nil {
		err = err2
	}
	return err
}
