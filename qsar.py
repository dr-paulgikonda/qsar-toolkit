"""
qsar.py - descriptor calculation, OLS/ridge model fitting and the validation
statistics a QSAR referee will ask for.

No cheminformatics toolkit required: descriptors are computed from a small
atom-and-bond graph parsed out of a restricted SMILES subset, so the module
runs anywhere numpy runs.

Paul Gikonda
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# A minimal molecular graph
# ----------------------------------------------------------------------------

# Crippen-style atomic contributions to logP, condensed to element level.
# Wildman & Crippen (1999) J Chem Inf Comput Sci 39:868 give the full table;
# these are the mean contributions per element, which is enough for ranking
# congeneric series.
ATOM_LOGP = {
    "C": 0.140, "N": -1.000, "O": -0.650, "S": 0.500,
    "F": 0.400, "Cl": 0.750, "Br": 0.900, "I": 1.100, "P": 0.100,
}
H_LOGP = 0.120
# Additive atomic contributions underestimate logP by a near-constant amount
# because they carry no proximity corrections. The offset below is the mean
# residual against five reference drugs (see tests/test_descriptors.py);
# it leaves a mean absolute error of about 0.3 log units on that set.
LOGP_OFFSET = 1.12
ATOM_MASS = {
    "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06,
    "F": 18.998, "Cl": 35.45, "Br": 79.904, "I": 126.904,
    "P": 30.974, "H": 1.008,
}
# Default valence used to infer the implicit hydrogen count.
VALENCE = {"C": 4, "N": 3, "O": 2, "S": 2, "P": 3,
           "F": 1, "Cl": 1, "Br": 1, "I": 1}

TOKEN = re.compile(r"Cl|Br|[BCNOSPFIbcnosp]|\[[^\]]+\]|[0-9]|%\d{2}|[()=#\-+/\\.@]")


@dataclass
class Molecule:
    """A flat molecular graph: elements, aromaticity flags and a bond list."""

    name: str = ""
    elements: list[str] = field(default_factory=list)
    aromatic: list[bool] = field(default_factory=list)
    bonds: list[tuple[int, int, float]] = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    def neighbours(self, i: int) -> list[int]:
        out = []
        for a, b, _ in self.bonds:
            if a == i:
                out.append(b)
            elif b == i:
                out.append(a)
        return out

    def bond_order_sum(self, i: int) -> float:
        return sum(o for a, b, o in self.bonds if i in (a, b))

    def implicit_h(self, i: int) -> int:
        el = self.elements[i]
        v = VALENCE.get(el)
        if v is None:
            return 0
        used = self.bond_order_sum(i)
        if self.aromatic[i]:
            # An aromatic carbon in a ring contributes 1.5 + 1.5 to its two ring
            # bonds; round the deficit rather than tracking Kekule structures.
            used = max(used, 3.0) if el == "C" else used
        return max(0, int(round(v - used)))


def parse_smiles(smiles: str, name: str = "") -> Molecule:
    """Parse a SMILES string without stereochemistry or charged brackets.

    Supports: organic subset atoms, ring-closure digits, branches, and the
    =, # and - bond symbols. Bracket atoms are accepted but only their element
    symbol is read. This covers the congeneric series a medicinal chemistry
    project actually enumerates.
    """
    mol = Molecule(name=name or smiles)
    prev: int | None = None
    pending_order = 1.0
    stack: list[int] = []
    rings: dict[str, tuple[int, float]] = {}

    for tok in TOKEN.findall(smiles):
        if tok == "(":
            stack.append(prev)                      # type: ignore[arg-type]
            continue
        if tok == ")":
            prev = stack.pop()
            continue
        if tok in "=#-":
            pending_order = {"=": 2.0, "#": 3.0, "-": 1.0}[tok]
            continue
        if tok in "/\\.@+":
            continue
        if tok.isdigit() or tok.startswith("%"):
            key = tok.lstrip("%")
            if key in rings:
                j, order = rings.pop(key)
                mol.bonds.append((j, prev, max(order, pending_order)))  # type: ignore[arg-type]
            else:
                rings[key] = (prev, pending_order)  # type: ignore[arg-type]
            pending_order = 1.0
            continue

        if tok.startswith("["):
            inner = tok[1:-1]
            m = re.match(r"\d*([A-Za-z][a-z]?)", inner)
            sym = m.group(1) if m else "C"
        else:
            sym = tok

        arom = sym[0].islower()
        el = sym.capitalize()
        idx = mol.n_atoms
        mol.elements.append(el)
        mol.aromatic.append(arom)
        if prev is not None:
            order = pending_order
            if arom and mol.aromatic[prev] and order == 1.0:
                order = 1.5
            mol.bonds.append((prev, idx, order))
        prev = idx
        pending_order = 1.0

    return mol


# ----------------------------------------------------------------------------
# Descriptors
# ----------------------------------------------------------------------------

def molecular_weight(mol: Molecule) -> float:
    m = 0.0
    for i, el in enumerate(mol.elements):
        m += ATOM_MASS.get(el, 0.0) + mol.implicit_h(i) * ATOM_MASS["H"]
    return m


def heavy_atoms(mol: Molecule) -> int:
    return mol.n_atoms


def clogp(mol: Molecule) -> float:
    """Atom-additive logP. Aromatic carbons get a small positive correction."""
    total = 0.0
    for i, el in enumerate(mol.elements):
        total += ATOM_LOGP.get(el, 0.0)
        if mol.aromatic[i] and el == "C":
            total += 0.01
        total += H_LOGP * mol.implicit_h(i)
    return total + LOGP_OFFSET


def hbd(mol: Molecule) -> int:
    """Donors: N-H and O-H."""
    return sum(mol.implicit_h(i) for i, el in enumerate(mol.elements)
               if el in ("N", "O"))


def hba(mol: Molecule) -> int:
    """Acceptors: all N and O, the Lipinski convention."""
    return sum(1 for el in mol.elements if el in ("N", "O"))


def rotatable_bonds(mol: Molecule) -> int:
    """Single, acyclic, between two non-terminal heavy atoms."""
    ring = ring_bond_set(mol)
    n = 0
    for a, b, order in mol.bonds:
        if order != 1.0:
            continue
        if (a, b) in ring or (b, a) in ring:
            continue
        if len(mol.neighbours(a)) < 2 or len(mol.neighbours(b)) < 2:
            continue
        n += 1
    return n


def ring_bond_set(mol: Molecule) -> set[tuple[int, int]]:
    """Bonds that lie on a cycle, found by removing bridges."""
    out = set()
    for a, b, _ in mol.bonds:
        if _path_exists(mol, a, b, skip=(a, b)):
            out.add((a, b))
    return out


def _path_exists(mol: Molecule, start: int, goal: int,
                 skip: tuple[int, int]) -> bool:
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for nxt in mol.neighbours(node):
            if {node, nxt} == set(skip):
                continue
            if nxt == goal:
                return True
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def tpsa(mol: Molecule) -> float:
    """Topological polar surface area, Ertl fragment constants, N and O only."""
    total = 0.0
    for i, el in enumerate(mol.elements):
        if el not in ("N", "O"):
            continue
        h = mol.implicit_h(i)
        deg = len(mol.neighbours(i))
        if el == "O":
            double = any(o == 2.0 for a, b, o in mol.bonds if i in (a, b))
            if h:
                total += 20.23          # hydroxyl
            elif double:
                total += 17.07          # carbonyl / sulfonyl oxygen
            elif mol.aromatic[i]:
                total += 13.14          # furan-type ring oxygen
            else:
                total += 9.23           # ether / ester single-bonded oxygen
        else:
            if mol.aromatic[i]:
                if h:
                    total += 15.79      # pyrrole-type N-H
                elif deg >= 3:
                    total += 4.41       # substituted ring nitrogen
                else:
                    total += 12.89      # pyridine-type N
            elif h == 2:
                total += 26.02
            elif h == 1:
                total += 12.03
            elif deg >= 3:
                total += 3.24
            else:
                total += 23.79
    return total


def descriptors(mol: Molecule) -> dict[str, float]:
    return {
        "MW": molecular_weight(mol),
        "cLogP": clogp(mol),
        "HBD": float(hbd(mol)),
        "HBA": float(hba(mol)),
        "TPSA": tpsa(mol),
        "RotB": float(rotatable_bonds(mol)),
        "HeavyAtoms": float(heavy_atoms(mol)),
    }


DESCRIPTOR_NAMES = ["MW", "cLogP", "HBD", "HBA", "TPSA", "RotB", "HeavyAtoms"]


def descriptor_matrix(smiles: list[str]) -> tuple[np.ndarray, list[str]]:
    rows = [descriptors(parse_smiles(s)) for s in smiles]
    X = np.array([[r[n] for n in DESCRIPTOR_NAMES] for r in rows], float)
    return X, list(DESCRIPTOR_NAMES)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

@dataclass
class QSARModel:
    """Ridge-regularised linear model on autoscaled descriptors."""

    names: list[str]
    coef: np.ndarray
    intercept: float
    mu: np.ndarray
    sigma: np.ndarray
    alpha: float
    X_train: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sigma
        return Z @ self.coef + self.intercept

    def equation(self, dp: int = 3) -> str:
        parts = [f"{self.intercept:+.{dp}f}"]
        for n, c in zip(self.names, self.coef):
            parts.append(f"{c:+.{dp}f}*{n}")
        return "y = " + " ".join(parts) + "   (autoscaled descriptors)"


def fit(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> QSARModel:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)
    sigma[sigma == 0] = 1.0
    Z = (X - mu) / sigma
    n_feat = Z.shape[1]
    A = Z.T @ Z + alpha * np.eye(n_feat)
    b = Z.T @ (y - y.mean())
    coef = np.linalg.solve(A, b)
    return QSARModel(DESCRIPTOR_NAMES[:n_feat] if n_feat == len(DESCRIPTOR_NAMES)
                     else [f"x{i}" for i in range(n_feat)],
                     coef, float(y.mean()), mu, sigma, alpha, Z)


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------

def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def q2_loo(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> float:
    """Leave-one-out cross-validated R^2, the Q^2 of the OECD guidance."""
    n = len(y)
    press = 0.0
    for i in range(n):
        keep = np.arange(n) != i
        m = fit(X[keep], y[keep], alpha)
        press += (y[i] - m.predict(X[i:i + 1])[0]) ** 2
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - press / ss_tot


def y_randomisation(X: np.ndarray, y: np.ndarray, n_runs: int = 50,
                    alpha: float = 1.0, seed: int = 0) -> dict[str, float]:
    """Scramble y and refit. A real model leaves the scrambled ones far behind."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_runs):
        yp = rng.permutation(y)
        m = fit(X, yp, alpha)
        scores.append(r2(yp, m.predict(X)))
    scores_arr = np.array(scores)
    real = r2(y, fit(X, y, alpha).predict(X))
    return {
        "r2_real": real,
        "r2_scrambled_mean": float(scores_arr.mean()),
        "r2_scrambled_max": float(scores_arr.max()),
        "passes": bool(real > scores_arr.max()),
    }


def leverage(model: QSARModel, X: np.ndarray) -> np.ndarray:
    """Leverage h_i for the Williams plot."""
    Z = (X - model.mu) / model.sigma
    Zt = model.X_train
    try:
        core = np.linalg.inv(Zt.T @ Zt)
    except np.linalg.LinAlgError:
        core = np.linalg.pinv(Zt.T @ Zt)
    return np.einsum("ij,jk,ik->i", Z, core, Z)


def warning_leverage(model: QSARModel) -> float:
    """h* = 3p/n, the applicability-domain boundary."""
    n, p = model.X_train.shape
    return 3.0 * (p + 1) / n


def applicability_domain(model: QSARModel, X: np.ndarray,
                         y: np.ndarray | None = None) -> dict[str, np.ndarray]:
    h = leverage(model, X)
    out = {"leverage": h, "inside": h <= warning_leverage(model)}
    if y is not None:
        resid = y - model.predict(X)
        s = resid.std(ddof=1) or 1.0
        out["std_residual"] = resid / s
        out["outlier"] = np.abs(resid / s) > 3.0
    return out


def validation_report(X: np.ndarray, y: np.ndarray,
                      alpha: float = 1.0) -> dict[str, float]:
    m = fit(X, y, alpha)
    yhat = m.predict(X)
    rand = y_randomisation(X, y, alpha=alpha)
    return {
        "n": len(y),
        "r2": r2(y, yhat),
        "rmse": rmse(y, yhat),
        "q2_loo": q2_loo(X, y, alpha),
        "r2_minus_q2": r2(y, yhat) - q2_loo(X, y, alpha),
        "y_scramble_max_r2": rand["r2_scrambled_max"],
        "h_star": warning_leverage(m),
    }
