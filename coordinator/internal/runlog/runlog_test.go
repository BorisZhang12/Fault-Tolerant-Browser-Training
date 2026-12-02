package runlog

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// readLines returns the parsed JSON lines of one file in the run folder.
func readLines(t *testing.T, dir, name string) []map[string]any {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	var out []map[string]any
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if line == "" {
			continue
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("%s: %v in line %q", name, err, line)
		}
		out = append(out, m)
	}
	return out
}

func TestCreateMakesTheRunFolder(t *testing.T) {
	root := t.TempDir()
	l, err := Create(root, "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if want := filepath.Join(root, "r1"); l.Dir() != want {
		t.Errorf("got dir %q, want %q", l.Dir(), want)
	}
	for _, name := range []string{"events.jsonl", "metrics.jsonl"} {
		if _, err := os.Stat(filepath.Join(l.Dir(), name)); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestCreateRejectsAnEmptyRunID(t *testing.T) {
	if _, err := Create(t.TempDir(), ""); err == nil {
		t.Error("accepted an empty run ID")
	}
}

func TestEventWritesOneLinePerEvent(t *testing.T) {
	l, err := Create(t.TempDir(), "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()

	if err := l.Event(Event{Kind: KindWorkerJoined, WorkerID: "w1", Label: "tab-1", Backend: "webgpu"}); err != nil {
		t.Fatal(err)
	}
	if err := l.Event(Event{Kind: KindAssigned, WorkerID: "w1", LeaseID: "l1", Shard: Int(0), BaseVersion: Int(3)}); err != nil {
		t.Fatal(err)
	}
	lines := readLines(t, l.Dir(), "events.jsonl")
	if len(lines) != 2 {
		t.Fatalf("got %d lines, want 2", len(lines))
	}
	if lines[0]["kind"] != KindWorkerJoined || lines[0]["backend"] != "webgpu" {
		t.Errorf("first line is %v", lines[0])
	}
	if lines[1]["shard"] != float64(0) || lines[1]["baseVersion"] != float64(3) {
		t.Errorf("second line is %v: shard 0 must survive, not be omitted", lines[1])
	}
	if _, ok := lines[0]["ts"]; !ok {
		t.Error("events need a timestamp")
	}
}

// Shard 0, version 0 and round 0 are all real values, so they must appear even
// though JSON omits empty fields.
func TestEventKeepsZeroValuedNumbers(t *testing.T) {
	l, err := Create(t.TempDir(), "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if err := l.Event(Event{Kind: KindResult, Shard: Int(0), Version: Int(0), Round: Int(0), Staleness: Int(0)}); err != nil {
		t.Fatal(err)
	}
	got := readLines(t, l.Dir(), "events.jsonl")[0]
	for _, field := range []string{"shard", "version", "round", "staleness"} {
		if v, ok := got[field]; !ok || v != float64(0) {
			t.Errorf("%s: got %v (present %v), want 0", field, v, ok)
		}
	}
	if _, ok := got["label"]; ok {
		t.Error("unset strings should be omitted")
	}
}

func TestEventOmitsUnsetNumbers(t *testing.T) {
	l, err := Create(t.TempDir(), "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if err := l.Event(Event{Kind: KindRunStarted}); err != nil {
		t.Fatal(err)
	}
	got := readLines(t, l.Dir(), "events.jsonl")[0]
	for _, field := range []string{"shard", "version", "round", "epoch", "norm"} {
		if _, ok := got[field]; ok {
			t.Errorf("%s should be omitted when unset", field)
		}
	}
}

func TestRoundWritesMetrics(t *testing.T) {
	l, err := Create(t.TempDir(), "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	err = l.Round(RoundMetrics{
		Round: 4, Version: 5, Epoch: 1,
		Accuracy: 0.9612, Loss: 0.13,
		Assigned: 5, Returned: 5, Accepted: 5, Samples: 3000,
		Workers: 5, DurationMs: 812.5,
	})
	if err != nil {
		t.Fatal(err)
	}
	got := readLines(t, l.Dir(), "metrics.jsonl")[0]
	if got["round"] != float64(4) || got["version"] != float64(5) || got["accuracy"] != 0.9612 {
		t.Errorf("got %v", got)
	}
	if got["elapsedSecs"] == nil {
		t.Error("elapsedSecs should be filled in from the logger's start time")
	}
	if got["rejected"] != float64(0) || got["stale"] != float64(0) {
		t.Error("counters should always be present, even at zero")
	}
}

func TestLoggerKeepsAGivenTimestamp(t *testing.T) {
	l, err := Create(t.TempDir(), "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	ts := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	if err := l.Event(Event{TS: ts, Kind: KindRoundClosed}); err != nil {
		t.Fatal(err)
	}
	if got := readLines(t, l.Dir(), "events.jsonl")[0]["ts"]; got != "2026-11-30T12:00:00Z" {
		t.Errorf("got ts %v, want the one supplied", got)
	}
}

// Restarting a coordinator must extend the run's history, not truncate it.
func TestCreateAppendsToAnExistingRun(t *testing.T) {
	root := t.TempDir()
	first, err := Create(root, "r1")
	if err != nil {
		t.Fatal(err)
	}
	if err := first.Event(Event{Kind: KindRunStarted}); err != nil {
		t.Fatal(err)
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}

	second, err := Create(root, "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer second.Close()
	if err := second.Event(Event{Kind: KindRunStarted}); err != nil {
		t.Fatal(err)
	}
	if lines := readLines(t, second.Dir(), "events.jsonl"); len(lines) != 2 {
		t.Errorf("got %d lines, want 2: a restart should append", len(lines))
	}
}

// Lines must stay whole even when several goroutines log at once.
func TestLoggerIsSafeForConcurrentWriters(t *testing.T) {
	l, err := Create(t.TempDir(), "r1")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			for j := 0; j < 25; j++ {
				if err := l.Event(Event{Kind: KindResult, WorkerID: "w", Shard: Int(i*100 + j)}); err != nil {
					t.Error(err)
					return
				}
			}
		}(i)
	}
	wg.Wait()
	if lines := readLines(t, l.Dir(), "events.jsonl"); len(lines) != 200 {
		t.Errorf("got %d lines, want 200", len(lines))
	}
}
