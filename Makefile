.PHONY: demo test experiment coordinator worker dashboard harness plots install data

E ?= E3

# python3 everywhere but Windows, which installs it as `python` only:
#   make plots PYTHON=python
PYTHON ?= python3

install:
	cd worker && npm install
	cd dashboard && npm install
	cd harness && npm install
	$(PYTHON) -m pip install -r experiments/requirements.txt

# MNIST IDX files, downloaded once into data/ (git-ignored).
data:
	cd coordinator && go run ./cmd/fetch-mnist -dir ../data/mnist

# Build into bin/ rather than to a file name, so Go adds .exe on Windows: the
# harness spawns this binary, and Windows will not execute an extension-less one.
coordinator:
	cd coordinator && go build -o bin/ ./cmd/coordinator

worker:
	cd worker && npm run build

dashboard:
	cd dashboard && npm run build

# Local demo: build the browser parts, then run the coordinator, which serves them.
demo: data worker dashboard coordinator
	./coordinator/bin/coordinator -addr :8080 -run-id demo

test:
	cd coordinator && go test ./...
	cd worker && npm test --if-present

experiment: data worker dashboard coordinator
	cd harness && npm run experiment -- --config ../experiments/configs/$(E).json

# The selfcheck first: charts drawn from a misread run folder are worse
# than no charts, and it costs a second.
plots:
	$(PYTHON) experiments/plot.py --selfcheck
	$(PYTHON) experiments/plot.py --runs runs --out docs
