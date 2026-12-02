package state

import (
	"time"

	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/model"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/protocol"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/runlog"
)

type Worker struct {
	ID       string
	Label    string
	Backend  string
	LastBeat time.Time
	Lease    *Lease      // nil when idle
	Out      chan []byte // outbound frames, drained by the connection's writer goroutine

	// Reported in each heartbeat; the dashboard shows a leak as a rising line.
	NumTensors int
	Busy       bool
}

type Lease struct {
	ID          string
	WorkerID    string
	Shard       int
	BaseVersion int
	Expires     time.Time
}

type Round struct {
	Version  int
	Opened   time.Time
	Deadline time.Time
	Assigned map[int]*Lease  // by shard
	Returned map[int]Update  // by shard; each shard counts at most once per version
	Served   map[string]bool // workers that already had a shard this round
}

type Update struct {
	LeaseID     string
	WorkerID    string
	Shard       int
	BaseVersion int
	Samples     int
	Delta       []float32
}

// Coordinator is owned by the state loop goroutine.
type Coordinator struct {
	Version  int
	RoundNum int
	Epoch    int
	Weights  []float32
	Workers  map[string]*Worker
	Leases   map[string]*Lease // by lease ID
	Pending  []int             // shard IDs waiting for a worker
	Round    *Round
	Done     map[int]bool // shards returned this epoch
	LateBuf  []Update     // late updates for the next aggregation
	Cfg      Config

	// Latest measurement on the held-out test set, for the dashboard.
	Accuracy float64
	Loss     float64

	evaluate   func(weights []float32) (model.EvalResult, error)
	logger     *runlog.Logger
	now        Clock
	newLeaseID func() (protocol.LeaseID, error)
}

// Events sent by connection goroutines to the state loop.
type (
	EvWorkerJoined struct{ W *Worker }
	EvHeartbeat    struct {
		WorkerID   string
		NumTensors int
		Busy       bool
	}
	EvGetWeights struct {
		WorkerID string
		Version  int
	}
	// EvSnapshot asks the loop for a copy of its state. HTTP handlers and the
	// dashboard cannot read the coordinator directly, so they ask for this.
	EvSnapshot struct {
		Reply chan Snapshot
	}
	EvUpdate       struct{ U Update }
	EvDisconnected struct{ WorkerID string }
	EvTick         struct{ Now time.Time }
)

// Snapshot is a read-only copy of the loop's state, for /status and the
// dashboard stream.
type Snapshot struct {
	Version  int     `json:"version"`
	Round    int     `json:"round"`
	Epoch    int     `json:"epoch"`
	Accuracy float64 `json:"accuracy"`
	Loss     float64 `json:"loss"`

	NumShards  int `json:"numShards"`
	DoneShards int `json:"doneShards"` // returned so far this epoch
	Pending    int `json:"pending"`
	Assigned   int `json:"assigned"` // shards out with a worker this round
	Returned   int `json:"returned"` // results in this round so far
	LateBuffer int `json:"lateBuffer"`
	OpenLeases int `json:"openLeases"`

	Workers []WorkerStatus `json:"workers"`
}

// WorkerStatus is one tile of the dashboard's worker grid.
type WorkerStatus struct {
	ID         string `json:"id"`
	Label      string `json:"label"`
	Backend    string `json:"backend"`
	State      string `json:"state"` // "training" or "idle"
	Shard      *int   `json:"shard,omitempty"`
	NumTensors int    `json:"numTensors"`
}
