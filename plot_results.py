"""Plot ATE estimates by method and scenario: python plot_results.py"""
import matplotlib.pyplot as plt
import pandas as pd

res = pd.read_csv("results_v3.csv")
methods = {"real": "Real", "bootstrap": "Bootstrap", "copula": "Copula",
           "ctgan100": "CTGAN 100", "ctgan300": "CTGAN 300", "ctgan1000": "CTGAN 1000"}
scenarios = {"base": "Base", "strong_confounding": "Strong confounding",
             "rare_treatment": "Rare treatment", "linear": "Linear"}

fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
for ax, (key, title) in zip(axes.flat, scenarios.items()):
    g = res[res.scenario == key]
    ax.boxplot([g[g.method == m].ate.dropna() for m in methods], orientation="horizontal")
    ax.axvline(g.true_ate.iloc[0], color="red", linestyle="--", label="True ATE")
    ax.set_title(title)
axes[0, 0].set_yticks(range(1, len(methods) + 1), methods.values())
axes[0, 0].invert_yaxis()
axes[0, 0].legend()
for ax in axes[1]:
    ax.set_xlabel("Estimated ATE")
fig.tight_layout()
fig.savefig("ate_figure.pdf")
fig.savefig("ate_figure.png", dpi=300)