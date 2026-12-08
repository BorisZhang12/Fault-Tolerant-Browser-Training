// Command coordinator runs the training coordinator: a single state loop that
// owns every version, lease and round, plus HTTP and WebSocket endpoints.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net/http"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/data"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/model"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/runlog"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/state"
	"github.com/BorisZhang12/fault-tolerant-browser-training/coordinator/internal/transport"
)

// eventQueue buffers events from connection goroutines. It only has to absorb
// the bursts between two turns of the state loop, which never blocks on I/O.
const eventQueue = 256

func main() {
	cfg := state.DefaultConfig()
	addr := flag.String("addr", ":8080", "listen address")
	workerDir := flag.String("worker-dir", "worker/dist", "built worker page to serve")
	dashboardDir := flag.String("dashboard-dir", "dashboard/dist", "built dashboard page to serve")
	dataDir := flag.String("data-dir", "data/mnist", "directory holding the MNIST IDX files")
	runsDir := flag.String("runs-dir", "runs", "directory for run logs")
	runID := flag.String("run-id", "dev", "run ID; logs go to <runs-dir>/<run-id>/")
	cfg.RegisterFlags(flag.CommandLine)
	flag.Parse()

	mnist, err := data.Load(*dataDir, cfg.NumShards)
	if err != nil {
		log.Fatal(err)
	}
	evaluator, err := model.NewEvaluator(mnist.Test.Images, mnist.Test.Labels)
	if err != nil {
		log.Fatal(err)
	}
	logger, err := runlog.Create(*runsDir, *runID)
	if err != nil {
		log.Fatal(err)
	}
	defer logger.Close()

	coordinator, err := state.New(state.Options{
		Cfg:      cfg,
		Weights:  model.InitWeights(cfg.Seed),
		Evaluate: evaluator.Evaluate,
		Log:      logger,
	})
	if err != nil {
		log.Fatal(err)
	}

	log.Printf("run %s: %d parameters, strategy %s, %d shards of %d images, %d test images, logs in %s",
		*runID, model.NumParams, cfg.Strategy, len(mnist.Shards), mnist.Shards[0].Len(),
		mnist.Test.Len(), logger.Dir())
	if err := logger.Event(runlog.Event{
		Kind: runlog.KindRunStarted, Version: runlog.Int(0),
	}); err != nil {
		log.Printf("cannot log the run start: %v", err)
	}

	// Signals end the run, so a harness can stop a coordinator and keep its logs.
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	// One goroutine owns all training state; everything else only sends events.
	events := make(chan any, eventQueue)
	loopDone := make(chan struct{})
	go func() {
		defer close(loopDone)
		coordinator.Run(ctx, events)
	}()

	server := transport.NewServer(events, cfg)
	mux := http.NewServeMux()
	mux.Handle("/ws/worker", server.WorkerHandler())
	mux.Handle("/ws/dashboard", server.DashboardHandler())
	mux.Handle("/status", server.StatusHandler())
	mux.Handle("/shards/", shardHandler(mnist))
	// Vite builds the dashboard with base /dashboard/, so it is served from the
	// coordinator's own origin and its stream needs no proxy and no CORS.
	mux.Handle("/dashboard/", http.StripPrefix("/dashboard/", http.FileServer(http.Dir(*dashboardDir))))
	mux.Handle("/", http.FileServer(http.Dir(*workerDir)))

	srv := &http.Server{
		Addr:              *addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}
	go func() {
		log.Printf("listening on %s; dashboard at %s/dashboard/", *addr, publicURL(*addr))
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Printf("http server stopped: %v", err)
			stop()
		}
	}()

	<-ctx.Done()
	log.Printf("shutting down")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Printf("shutdown: %v", err)
	}
	<-loopDone
}

// publicURL turns a listen address into one that can be pasted into a browser,
// so starting a demo tells you where to watch it.
func publicURL(addr string) string {
	if strings.HasPrefix(addr, ":") {
		return "http://localhost" + addr
	}
	return "http://" + addr
}

// shardHandler serves GET /shards/{id} for a training shard, and GET
// /shards/test for the held-out test set, both in the binary shard format.
// Shards are immutable for the life of the process, so they cache forever.
func shardHandler(mnist *data.MNIST) http.Handler {
	// Encode once: 100 shards of 600 images is 47 MB, and every worker in a run
	// asks for the same bytes.
	encoded := make([][]byte, len(mnist.Shards))
	for i, s := range mnist.Shards {
		encoded[i] = data.EncodeShard(uint32(i), s)
	}
	testSet := data.EncodeShard(data.TestShardID, mnist.Test)

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		name := strings.TrimPrefix(r.URL.Path, "/shards/")
		body, err := shardBytes(name, encoded, testSet)
		if err != nil {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		if r.Method == http.MethodHead {
			return
		}
		if _, err := w.Write(body); err != nil {
			log.Printf("shard %s: %v", name, err)
		}
	})
}

var errNoSuchShard = errors.New("no such shard")

func shardBytes(name string, encoded [][]byte, testSet []byte) ([]byte, error) {
	if name == "test" {
		return testSet, nil
	}
	id, err := strconv.Atoi(name)
	if err != nil || id < 0 || id >= len(encoded) {
		return nil, errNoSuchShard
	}
	return encoded[id], nil
}
