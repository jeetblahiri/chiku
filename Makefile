PYTHON ?= python3
.PHONY: check analysis smoke
check:
	"$(PYTHON)" -B analysis/reproduce.py
	"$(PYTHON)" -B scripts/run_job.py v2_tuh_dual_m_muon_w800k_r0 --dry-run
analysis:
	"$(PYTHON)" -B analysis/run_all.py
smoke:
	"$(PYTHON)" -B scripts/demo.py
	"$(PYTHON)" -B scripts/test_mask_invariance.py
	"$(PYTHON)" -B scripts/test_filter_boundary.py
	"$(PYTHON)" -B scripts/test_branches.py
