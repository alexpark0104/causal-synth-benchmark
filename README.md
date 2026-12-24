# Causal effects under synthetic data generation

Simulation study of whether Gaussian copula and CTGAN synthetic data preserve treatment effects. All data are simulated.

## Run
    python -m pip install -r requirements.txt
    python causal_synth_benchmark.py --reps 30 --out results_v3.csv
    python plot_results.py
