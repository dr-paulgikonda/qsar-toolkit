"""Descriptors are checked against literature values, not against themselves."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import qsar

# name, SMILES, MW, experimental logP, TPSA (PubChem)
REFERENCE = [
    ("chloroquine",  "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12",      319.87,  4.63, 28.2),
    ("amodiaquine",  "CCN(CC)Cc1cc(Nc2ccnc3cc(Cl)ccc23)ccc1O", 355.86,  4.21, 48.4),
    ("paracetamol",  "CC(=O)Nc1ccc(O)cc1",                     151.16,  0.46, 49.3),
    ("aspirin",      "CC(=O)Oc1ccccc1C(=O)O",                  180.16,  1.19, 63.6),
    ("caffeine",     "Cn1cnc2c1c(=O)n(C)c(=O)n2C",             194.19, -0.07, 58.4),
    ("ibuprofen",    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",             206.28,  3.97, 37.3),
]


def test_molecular_weight_is_exact():
    for name, smi, mw, _, _ in REFERENCE:
        got = qsar.molecular_weight(qsar.parse_smiles(smi))
        assert abs(got - mw) < 0.05, f"{name}: {got:.2f} vs {mw:.2f}"


def test_tpsa_within_three_angstrom_squared():
    for name, smi, _, _, ps in REFERENCE:
        got = qsar.tpsa(qsar.parse_smiles(smi))
        assert abs(got - ps) < 3.0, f"{name}: {got:.1f} vs {ps:.1f}"


def test_logp_mean_absolute_error_under_one_log_unit():
    errs = [abs(qsar.clogp(qsar.parse_smiles(s)) - lp)
            for _, s, _, lp, _ in REFERENCE]
    assert np.mean(errs) < 1.0, f"MAE {np.mean(errs):.2f}"


def test_hbd_hba_counts():
    mol = qsar.parse_smiles("CC(=O)Nc1ccc(O)cc1")      # paracetamol
    assert qsar.hbd(mol) == 2
    assert qsar.hba(mol) == 3


def test_q2_is_lower_than_r2_on_noisy_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(24, 7))
    y = X @ np.array([1.0, -0.5, 0.0, 0.3, 0.0, 0.0, 0.2]) + rng.normal(0, 0.4, 24)
    assert qsar.q2_loo(X, y) < qsar.r2(y, qsar.fit(X, y).predict(X))


def test_y_randomisation_rejects_noise():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 7))
    y = rng.normal(size=20)                     # no relationship at all
    out = qsar.y_randomisation(X, y, n_runs=40)
    assert not out["passes"]


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
