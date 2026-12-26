# qsar-toolkit

Descriptors, a regularised linear model, and the validation statistics a QSAR
referee will actually ask for.

Most QSAR code reports an R² and stops. An R² alone says nothing about whether
a model will survive contact with a compound it has not seen, which is the only
question that matters when the model is being used to decide what to make next.
This toolkit computes the four checks the OECD principles call for — internal
fit, cross-validation, response randomisation, and a defined applicability
domain — and refuses to let the last one be optional.

## Install

```
git clone https://github.com/dr-paulgikonda/qsar-toolkit
cd qsar-toolkit
pip install numpy
```

numpy is the only dependency. No cheminformatics toolkit is required: the
descriptors are computed from a molecular graph parsed out of a restricted
SMILES subset, so the module runs in a plain Python environment.

## Use

```python
import qsar

smiles = ["CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12", ...]
X, names = qsar.descriptor_matrix(smiles)
model = qsar.fit(X, y, alpha=1.0)

print(model.equation())
print(qsar.validation_report(X, y))
```

Run the worked example:

```
python examples/build_model.py
```

It builds a model on a 16-member 4-aminoquinoline series, prints the four
validation statistics with the threshold each has to clear, and then asks the
model to predict a compound well outside the training chemistry — which it
correctly refuses, flagging a leverage of 8.2 against an h\* of 1.5.

## Descriptors

| Descriptor | Meaning |
|---|---|
| `MW` | Molecular weight from the parsed graph, implicit hydrogens included |
| `cLogP` | Atom-additive partition coefficient |
| `HBD` | Hydrogen-bond donors: N–H and O–H |
| `HBA` | Hydrogen-bond acceptors: all N and O, the Lipinski convention |
| `TPSA` | Topological polar surface area, Ertl fragment constants |
| `RotB` | Rotatable bonds: single, acyclic, between two non-terminal heavy atoms |
| `HeavyAtoms` | Non-hydrogen atom count |

### How accurate are they

Checked against PubChem values for six reference drugs in
`tests/test_descriptors.py`:

| | agreement |
|---|---|
| Molecular weight | exact to 0.05 Da |
| TPSA | within 3 Å² |
| cLogP | mean absolute error under 1 log unit |

Molecular weight and TPSA are computed, not estimated, so they are correct.
cLogP is an additive approximation carrying no proximity corrections; it
underestimates by a near-constant amount, which is absorbed into a documented
offset. **Use it to rank a congeneric series, not to quote an absolute logP.**
Where an absolute value matters, measure it — shake-flask or a validated HPLC
retention correlation.

## Validation

`validation_report()` returns every number together, because they are only
meaningful together:

| Statistic | What it catches | Threshold |
|---|---|---|
| R² | Nothing on its own | > 0.6 |
| Q² (leave-one-out) | A model that has memorised its training set | > 0.5 |
| R² − Q² | Overfitting, when both look acceptable alone | < 0.3 |
| Max R² on scrambled y | Chance correlation from too many descriptors | well below R² |

A high R² with a Q² near zero is a model that has fitted noise. A high R² that
a y-randomised model can match is a model that has fitted nothing at all.

## Applicability domain

A prediction for a compound outside the training chemistry is not a weak
prediction, it is not a prediction. `applicability_domain()` returns the
leverage of each compound against the warning leverage h\* = 3(p+1)/n, and the
standardised residual, which together give the Williams plot. Points past h\*
are structurally unlike the training set; points past ±3σ are responses the
model cannot explain.

```python
ad = qsar.applicability_domain(model, X_new)
ad["inside"]        # boolean per compound
ad["leverage"]      # h_i
```

## Tests

```
python tests/test_descriptors.py
```

The descriptor tests assert against literature values rather than against the
code's own output, so they fail if the chemistry is wrong rather than merely if
the behaviour changes.

## Scope and limits

- SMILES parsing covers the organic subset, ring closures, branches and bond
  symbols. Stereochemistry and formal charges are read but not used.
- The model is ridge-regularised ordinary least squares. For a wide descriptor
  block relative to compound count, PLS would be the better estimator.
- Aromaticity is taken from lower-case SMILES atoms rather than perceived from
  the graph.

## Licence

MIT.
