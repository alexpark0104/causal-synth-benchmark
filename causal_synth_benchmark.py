"""Do synthetic data generators preserve causal effects?
pip install "sdv<2" scikit-learn scipy pandas numpy
Quick test:  python causal_synth_benchmark.py --reps 2 --epochs 20 --out test.csv
Full run:    python causal_synth_benchmark.py --reps 30
Rerunning the same command resumes from the --out file.
"""
import argparse, os
import numpy as np, pandas as pd, torch
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer

X = ["x1", "x2", "x3", "x4"]

SCENARIOS = {  # confounding strength, treatment intercept, weight on x2 squared
    "base":               (1.0, -0.2, 0.5),
    "strong_confounding": (2.0, -0.2, 0.5),
    "rare_treatment":     (1.0, -2.2, 0.5),
    "linear":             (1.0, -0.2, 0.0),
}

def simulate(n, seed, scenario):
    """Confounded treatment with known individual effect tau."""
    strength, intercept, square = SCENARIOS[scenario]
    r = np.random.default_rng(seed)
    x1, x2, x3 = r.normal(size=(3, n))
    x4 = r.binomial(1, 0.4, n)
    p = 1 / (1 + np.exp(-(strength*(0.8*x1 - 0.5*x2 + 0.6*x4) + intercept)))
    t = r.binomial(1, p)
    tau = 2 + x1 + 0.5*x4
    y = x1 + square*x2**2 + x3 + x4 + tau*t + r.normal(size=n)
    return pd.DataFrame(dict(x1=x1, x2=x2, x3=x3, x4=x4, t=t, y=y)), tau

def forest(seed):
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=seed, n_jobs=-1)

def estimate(df, test_x, seed):
    """Returns cross-fitted AIPW ATE and T-learner CATE predictions."""
    x, t, y = df[X].to_numpy(float), df.t.to_numpy(int), df.y.to_numpy(float)
    if min(np.bincount(t, minlength=2)) < 10:
        raise ValueError("A treatment group is nearly empty")
    psi = np.zeros(len(df))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, t, df.index):
        e = LogisticRegression().fit(x[tr], t[tr]).predict_proba(x[te])[:, 1].clip(.02, .98)
        m0, m1 = [forest(seed).fit(x[tr][t[tr] == a], y[tr][t[tr] == a]).predict(x[te]) for a in (0, 1)]
        psi[te] = m1 - m0 + t[te]*(y[te]-m1)/e - (1-t[te])*(y[te]-m0)/(1-e)
    f0, f1 = [forest(seed).fit(x[t == a], y[t == a]) for a in (0, 1)]
    return psi.mean(), f1.predict(test_x) - f0.predict(test_x)

def synthesize(name, df, epochs, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    meta = Metadata.detect_from_dataframes({"d": df})
    for c in ["x4", "t"]:
        meta.update_column(c, sdtype="categorical", table_name="d")
    for c in ["x1", "x2", "x3", "y"]:
        meta.update_column(c, sdtype="numerical", table_name="d")
    model = (GaussianCopulaSynthesizer(meta) if name == "copula"
             else CTGANSynthesizer(meta, epochs=epochs))
    model.fit(df)
    return model.sample(len(df))

def holm(p):
    order = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * np.array(p)[order]).clip(max=1)
    out = np.empty(m); out[order] = adj
    return out

def report(res):
    rng = np.random.default_rng(0)
    for scen, g in res.groupby("scenario"):
        print(f"\n######## {scen}  (true ATE {g.true_ate.iloc[0]:.3f}) ########")
        print(g.groupby("method")[["ate", "ate_error", "pehe"]].agg(["mean", "std", "count"]).round(3).T)
        for metric in ["ate_error", "pehe"]:
            w = g.pivot(index="rep", columns="method", values=metric).dropna()
            others = [c for c in w if c != "bootstrap"]
            if len(w) < 2:
                continue
            print(f"\n== {metric}: each method minus bootstrap ({len(w)} complete reps) ==")
            print(f"Friedman p = {friedmanchisquare(*[w[c] for c in w]).pvalue:.2g}")
            adj = holm([wilcoxon(w[c], w.bootstrap).pvalue for c in others])
            for c, p in zip(others, adj):
                d = (w[c] - w.bootstrap).to_numpy()
                lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
                print(f"{c}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  Holm p={p:.2g}")

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--reps", type=int, default=30)
    a.add_argument("--n", type=int, default=2000)
    a.add_argument("--epochs", type=int, nargs="+", default=[100, 300, 1000])
    a.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    a.add_argument("--out", default="results_v2.csv")
    args = a.parse_args()
    rows = pd.read_csv(args.out).to_dict("records") if os.path.exists(args.out) else []
    done = {(r["scenario"], r["rep"]) for r in rows}
    for scen in args.scenarios:
        test, test_tau = simulate(10000, 999_999, scen)
        true_ate = test_tau.mean()
        for rep in range(args.reps):
            if (scen, rep) in done:
                continue
            real, _ = simulate(args.n, rep, scen)
            makers = {"real": lambda: real,
                      "bootstrap": lambda: real.sample(len(real), replace=True, random_state=rep),
                      "copula": lambda: synthesize("copula", real, 0, rep)}
            for e in args.epochs:
                makers[f"ctgan{e}"] = lambda e=e: synthesize("ctgan", real, e, rep)
            for name, make in makers.items():
                row = dict(scenario=scen, rep=rep, method=name, true_ate=true_ate)
                try:
                    ate, cate = estimate(make(), test[X].to_numpy(float), rep)
                    row.update(ate=ate, ate_error=abs(ate - true_ate),
                               pehe=np.sqrt(np.mean((cate - test_tau)**2)))
                except ValueError as err:  # report these failures in the paper
                    print(f"{scen} rep {rep} {name} failed: {err}")
                    row.update(ate=np.nan, ate_error=np.nan, pehe=np.nan)
                rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"finished {scen} rep {rep+1}/{args.reps}", flush=True)
    report(pd.DataFrame(rows))

if __name__ == "__main__":
    main()