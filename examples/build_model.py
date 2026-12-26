"""
A full QSAR workflow on a small congeneric set: descriptors, model, and the
four validation checks the OECD principles ask for.

The activities below are synthetic. They were generated from a known linear
relationship plus noise so that the validation statistics have a correct answer
to be judged against. Substitute a real pIC50 column and the workflow is
unchanged.

    python examples/build_model.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import qsar

# A 4-aminoquinoline series: the chloroquine scaffold with the side chain varied.
SERIES = [
    "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",
    "CCN(CC)CCCNc1ccnc2cc(Cl)ccc12",
    "CCN(CC)CCNc1ccnc2cc(Cl)ccc12",
    "CN(C)CCCNc1ccnc2cc(Cl)ccc12",
    "CCCN(CCC)CCCNc1ccnc2cc(Cl)ccc12",
    "OCCNc1ccnc2cc(Cl)ccc12",
    "CCN(CC)CCCNc1ccnc2cc(Br)ccc12",
    "CCN(CC)CCCNc1ccnc2cc(F)ccc12",
    "CCN(CC)CCCNc1ccnc2ccccc12",
    "CCN(CC)CCCNc1ccnc2cc(OC)ccc12",
    "CCN(CC)CCCCNc1ccnc2cc(Cl)ccc12",
    "CCN(CC)CCCCCNc1ccnc2cc(Cl)ccc12",
    "CC(C)N(C(C)C)CCCNc1ccnc2cc(Cl)ccc12",
    "NCCCNc1ccnc2cc(Cl)ccc12",
    "CCN(CC)CCCNc1ccnc2cc(Cl)cc(Cl)c12",
    "CCN(CC)CCCNc1ccnc2cc(C)ccc12",
]


def main() -> None:
    X, names = qsar.descriptor_matrix(SERIES)

    # Synthetic pIC50: driven by lipophilicity and penalised by polar surface.
    rng = np.random.default_rng(7)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    true_coef = np.array([0.10, 0.85, -0.30, -0.15, -0.45, 0.05, 0.20])
    y = 7.2 + Z @ true_coef + rng.normal(0, 0.18, len(SERIES))

    print(f"{len(SERIES)} compounds, {len(names)} descriptors\n")
    print("Descriptor ranges")
    for j, n in enumerate(names):
        print(f"  {n:<11s} {X[:, j].min():8.2f} to {X[:, j].max():8.2f}")

    model = qsar.fit(X, y, alpha=1.0)
    print("\n" + model.equation())

    rep = qsar.validation_report(X, y, alpha=1.0)
    print("\nValidation")
    print(f"  n                 {rep['n']:.0f}")
    print(f"  R2                {rep['r2']:.3f}   (want > 0.6)")
    print(f"  RMSE              {rep['rmse']:.3f}   log units")
    print(f"  Q2 (leave-one-out){rep['q2_loo']:7.3f}   (want > 0.5)")
    print(f"  R2 - Q2           {rep['r2_minus_q2']:.3f}   (want < 0.3, else overfit)")
    print(f"  max R2 on y-scrambled data {rep['y_scramble_max_r2']:.3f}"
          f"   (want well below R2)")

    ad = qsar.applicability_domain(model, X, y)
    h_star = qsar.warning_leverage(model)
    print(f"\nApplicability domain, h* = {h_star:.3f}")
    flagged = False
    for i, (h, sr) in enumerate(zip(ad["leverage"], ad["std_residual"])):
        if h > h_star or abs(sr) > 3.0:
            flagged = True
            why = "high leverage" if h > h_star else "outlier response"
            print(f"  compound {i:2d}: h={h:.3f} std.resid={sr:+.2f}  {why}")
    if not flagged:
        print("  every compound inside the domain")

    print("\nPredicting a compound outside the training chemistry")
    novel = "CCN(CC)CCCNc1ccnc2cc(Cl)ccc12.CCCCCCCCCCCC"
    Xn, _ = qsar.descriptor_matrix([novel])
    pred = model.predict(Xn)[0]
    h = qsar.leverage(model, Xn)[0]
    verdict = "inside" if h <= h_star else "OUTSIDE - do not trust"
    print(f"  predicted pIC50 {pred:.2f}, leverage {h:.3f} -> {verdict}")


if __name__ == "__main__":
    main()
