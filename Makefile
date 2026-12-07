.PHONY: reproduce test primary finite-difference runs sampling pool figures tables figure1 clean

# Parallel processes for the simulations. Results do not depend on this number.
WORKERS ?= 12

# Everything the manuscript reports, in dependency order.
reproduce: primary finite-difference runs sampling pool figures tables figure1
	@echo
	@echo "Figures and tables are listed in README.md."

# Numerical checks of the simulation package.
test:
	uv run python test_perturbsim.py

# Primary run (seed 11): Figures 2-4 and the calibration repeats behind
# Figure 5. The second call redraws the Figure 3 system with three
# evaluations (Figure S5).
primary:
	uv run python run_simulation.py --workers $(WORKERS) \
	  --calibration-repeats 10 --output-dir results/primary
	uv run python run_simulation.py --workers $(WORKERS) \
	  --example-calibration-index 1 --output-dir results/primary_example_n3

# Primary run with finite-difference targets (Figure S3).
finite-difference:
	uv run python run_simulation.py --workers $(WORKERS) \
	  --target-mode finiteDifference --output-dir results/primary_fd

# Twenty independent end-to-end runs, with oracle and finite-difference
# targets (Figures S1 and S2, Tables S3 and S6 to S8).
runs:
	uv run python run_robustness.py --analysis core \
	  --workers $(WORKERS) --output-dir results/runs20
	uv run python run_robustness.py --analysis finite_difference \
	  --workers $(WORKERS) --output-dir results/runs20

# Stratified against uniform calibration sampling (Figure S4).
sampling:
	uv run python run_robustness.py --analysis sampling \
	  --workers $(WORKERS) --output-dir results/runs20_sampling

# Driven against idealised passive calibration (Figure S6).
pool:
	uv run python run_robustness.py --analysis calibration_pool \
	  --workers $(WORKERS) --output-dir results/runs20_pool

# Figures drawn from the saved results of the targets above.
figures:
	uv run python make_calibration_draw_figure.py results/primary results/primary/figures
	uv run python make_target_mode_figure.py results/primary_fd results/primary results/primary_fd/figures
	uv run python make_robustness_figures.py \
	  --core results/runs20/robustness_by_training_run.csv \
	  --output-dir results/runs20/figures \
	  --condition core --expect-runs 20 --analysis-seeds --baselines
	uv run python compare_sampling.py results/runs20_sampling results/runs20
	uv run python compare_calibration_pools.py results/runs20_pool results/runs20

# Paired contrasts, the state-boundary report and the LaTeX tables.
tables:
	uv run python paired_contrasts.py \
	  --primary results/primary/simulation_results.npz \
	  --output-dir results/primary/contrasts
	uv run python paired_contrasts.py \
	  --primary results/primary_fd/simulation_results.npz \
	  --output-dir results/primary_fd/contrasts
	uv run python paired_contrasts.py \
	  --primary results/primary/simulation_results.npz \
	  --robustness results/runs20/robustness_subject_level.csv --condition core \
	  --output-dir results/runs20/contrasts_core
	uv run python paired_contrasts.py --primary none \
	  --robustness results/runs20/robustness_subject_level.csv \
	  --condition finite_difference_targets \
	  --output-dir results/runs20/contrasts_fd
	uv run python compare_target_modes.py \
	  results/primary_fd/simulation_results.npz \
	  results/primary/simulation_results.npz \
	  results/primary_fd/target_mode_comparison.csv
	uv run python boundary_report.py results/primary/simulation_results.npz \
	  --output-dir results/boundary
	uv run python boundary_report.py results/primary_fd/simulation_results.npz \
	  --output-dir results/primary_fd/boundary
	uv run python make_supplement_tables.py results/runs20 \
	  --primary results/primary/simulation_results.npz

# Figure 1 is a schematic, not a simulation result. Requires pdflatex.
figure1:
	bash figure1/build_figure1.sh

clean:
	rm -rf results
