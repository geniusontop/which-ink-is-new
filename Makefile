PYTHON ?= python3
WORKERS ?= 2
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
export PYTHONPATH := $(CURDIR):$(PYTHONPATH)

.PHONY: check check-whiteboard test build verify regenerate

# Default target runs without any data downloads.
check: test check-whiteboard
	$(PYTHON) -m audit.mini
	$(PYTHON) -m audit.transfer_check --check
	$(PYTHON) -m audit.uji_evaluation --check
	$(PYTHON) -m audit.pendigits --check
	$(PYTHON) -m audit.recall --check
	$(PYTHON) -m audit.linkage --check
	$(PYTHON) -m audit.traversal --check
	$(PYTHON) -m audit.decision --check
	$(PYTHON) -m audit.outline --check
	$(PYTHON) -m audit.graph_time --check
	$(PYTHON) -m audit.bridge_eval --check
	$(PYTHON) -m audit.bridge_fresh --check
	$(PYTHON) -m audit.bridge_time --check
	$(PYTHON) -m audit.anchor_stress --check
	$(PYTHON) -m audit.visibility_audit --check
	$(PYTHON) -m audit.static_visibility --check
	$(PYTHON) -m audit.adaptive_familiar --check
	$(PYTHON) -m audit.adaptive_transfer --check
	$(PYTHON) -m audit.adaptive_fixed --check
	$(PYTHON) -m audit.adaptive_stress --check
	$(PYTHON) -m audit.adaptive_time --check
	$(PYTHON) -m audit.offline

# Replay the four recordings from derived ink masks and tip annotations.
check-whiteboard: build
	$(PYTHON) -m audit.board.evaluate infinity
	$(PYTHON) -m audit.board.evaluate star
	$(PYTHON) -m audit.board.evaluate triangle
	$(PYTHON) -m audit.board.evaluate eight
	$(PYTHON) -m audit.board.placements --check

test: build
	$(PYTHON) -m unittest -v test_recover test_visibility test_bridge test_camera comparison.test_niels

build: distance.so optimize.so _coverage.so

%.so: %.cpp
	$(CXX) -std=c++17 -O3 -shared -fPIC $< -o $@

_coverage.so: coverage.cpp
	$(CXX) -std=c++17 -O3 -ffp-contract=off -shared -fPIC $< -o $@

# Fetch and validate public corpora if absent. Use stored SLDvec predictions.
verify: check
	$(PYTHON) -m stress.external check
	$(PYTHON) -m stress.stats --check
	$(PYTHON) -m stress.sld_stats --check
	$(PYTHON) -m stress.replay
	$(PYTHON) -m audit.summary --check
	$(PYTHON) -m audit.sld --check
	$(PYTHON) -m audit.controls --check
	$(PYTHON) -m audit.ablate --check
	$(PYTHON) -m audit.ablate_alignment --check
	$(PYTHON) -m audit.budget --check
	$(PYTHON) -m audit.bound --check
	$(PYTHON) -m audit.certificates --check
	$(PYTHON) -m audit.scale --check
	$(PYTHON) -m audit.selective --check
	$(PYTHON) -m audit.masks --check
	$(PYTHON) -m audit.masks_risk --check
	$(PYTHON) -m audit.integrity

# Replaces scored outputs. The separate neural model is optional.
regenerate: build
	$(PYTHON) -m stress.evaluate run $(WORKERS)
	$(PYTHON) -m stress.stats
	$(PYTHON) -m stress.external run
	$(PYTHON) -m stress.sld_stats
	$(PYTHON) -m audit.sld --check
	$(PYTHON) -m audit.geometry
	$(PYTHON) -m audit.summary
	$(PYTHON) -m audit.budget
	$(PYTHON) -m audit.bound
	$(PYTHON) -m audit.certificates
	$(PYTHON) -m audit.masks
	$(PYTHON) -m audit.masks_risk
	$(PYTHON) -m audit.scale
	$(PYTHON) -m audit.selective
	$(PYTHON) -m audit.ablate
	$(PYTHON) -m audit.ablate_alignment
	$(PYTHON) -m audit.controls
	$(PYTHON) -m audit.witness
	$(PYTHON) -m audit.calibration
	$(PYTHON) -m audit.sensitivity
	$(PYTHON) -m audit.ranking
	$(PYTHON) -m audit.renderer
	$(PYTHON) -m audit.traversal
	$(PYTHON) -m audit.linkage
	$(PYTHON) -m audit.recall
	$(PYTHON) -m audit.transfer_check
	$(PYTHON) -m audit.uji_evaluation
	$(PYTHON) -m audit.pendigits
	$(PYTHON) -m audit.decision
	$(PYTHON) -m audit.outline
	$(PYTHON) -m audit.graph_time
	$(PYTHON) -m audit.bridge_eval --workers $(WORKERS)
	$(PYTHON) -m audit.bridge_fresh --workers $(WORKERS)
	$(PYTHON) -m audit.bridge_time
	$(PYTHON) -m audit.static_visibility --write
	$(PYTHON) -m audit.adaptive_familiar --workers $(WORKERS)
	$(PYTHON) -m audit.adaptive_transfer --workers $(WORKERS)
	$(PYTHON) -m audit.adaptive_fixed
	$(PYTHON) -m audit.adaptive_stress
	$(PYTHON) -m audit.mini --build
	@set -e; folder=$$(mktemp -d audit/results/anchor.XXXXXXXX); \
		$(PYTHON) -m audit.anchor_stress --workers $(WORKERS) --out "$$folder"; \
		mv "$$folder/raw.csv" "$$folder/summary.csv" "$$folder/versions.json" audit/results/anchor/; \
		rmdir "$$folder"
	@set -e; folder=$$(mktemp -d audit/results/visibility.XXXXXXXX); \
		$(PYTHON) -m audit.visibility_audit --workers $(WORKERS) --out "$$folder"; \
		mv "$$folder/raw.csv" "$$folder/summary.csv" "$$folder/versions.json" audit/results/visibility/; \
		rmdir "$$folder"
	$(PYTHON) -m audit.adaptive_time
	$(PYTHON) -m audit.integrity
	$(PYTHON) -m audit.offline

.PHONY: verify-journal
verify: verify-journal

verify-journal: build
	$(PYTHON) -m audit.witness --check
	$(PYTHON) -m audit.calibration --check
	$(PYTHON) -m audit.sensitivity --check
	$(PYTHON) -m audit.ranking --check
	$(PYTHON) -m audit.renderer --check
	$(PYTHON) -m audit.traversal --check --replay
