PYTHON ?= python3
.PHONY: check analysis smoke
check:
	"$(PYTHON)" -B analysis/reproduce.py
	"$(PYTHON)" -B scripts/run_job.py v2_tuh_dual_m_muon_w800k_r0 --dry-run
analysis: check
	mkdir -p tables figures derived
	"$(PYTHON)" -B analysis/overall.py
	"$(PYTHON)" -B analysis/trajectories.py
	"$(PYTHON)" -B analysis/alignment.py
	"$(PYTHON)" -B analysis/screening_figure.py
	"$(PYTHON)" -B analysis/pooling.py
smoke:
	"$(PYTHON)" -B scripts/demo.py
	"$(PYTHON)" -B scripts/test_mask_invariance.py
	"$(PYTHON)" -B scripts/test_filter_boundary.py
