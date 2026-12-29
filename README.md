# QEGK Vision

**[Project page & video](https://chengadi.science/projects/qegk-vision/)** · **[Interactive demo](https://chengadi.science/projects/qegk-vision/#lab)** · [Results & scope](https://chengadi.science/projects/qegk-vision/#results)

**When should a classifier ignore a rotation?** On synthetic L and T shapes, averaging over the eight rotations and reflections of a square helped both an RBF kernel and a fidelity kernel. On pairs of horizontal and vertical bars, it erased the distinction the classifier needed.

[Study design and paired intervals](docs/controlled.md) · [Run the study](scripts/run_controlled.py) · [Predictions](outputs/controlled/predictions.csv) · [Summary](outputs/controlled/summary.csv)

![Four kernels on shape and orientation](outputs/controlled/figure.svg)

| Test accuracy | RBF | RBF + D4 | Fidelity | Fidelity + D4 |
| --- | ---: | ---: | ---: | ---: |
| Shape | 79.38% | 99.06% | 80.94% | 99.06% |
| Orientation | 83.28% | 50.00% | 82.97% | 50.00% |

These are eight independent synthetic splits per task, with 40 held-out sources per split. Both pooled classifiers got **317 of 320** shapes right. For orientation, each test source appears twice with opposite labels. An invariant classifier gives both views the same prediction and must score exactly 50% on these pairs.

## Reproduce the table on a CPU

Use Python 3.12 in the repository root. No device, account or dataset download is needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-control.txt
python scripts/run_controlled.py --check
python -m unittest tests.test_controlled
```

The script writes to `run/` and replaces the previous run there. Use `--out run2` to keep both runs. The `--check` flag verifies all six files against the [published results](outputs/controlled). It reports eigenvalue roundoff and counts tied orientation pairs that flipped together. See the [comparison rules](docs/controlled.md#reproduction) for the tolerances. The raw predictions stay in `run/predictions.csv`.

## What the comparison measures

The four conditions share training data, fitted preprocessing, validation grids and test examples. D4 pooling averages the kernel over both inputs' orbits. The fidelity comes from four data-dependent Ry rotations followed by the same CX chain on every state. For any two states, that final unitary cancels in the overlap. The resulting kernel can be evaluated directly on a CPU. These experiments show the effect of the symmetry assumption, with no evidence for a quantum speedup or a benefit from the fixed entangler.

[Circuit audit and interactive results](https://chengadi.science/qegk-vision/) · [Legacy illustrations](#illustrations)

## Preprocessing correction

The [original runner](https://github.com/chen-Quantum/qegk-vision/blob/86bdf2fde161be33dec73b2cf3c6a19c3e2dc901/src/experiments.py#L81-L129) fit a scaler separately on each test batch and on each group orbit. On a seeded 8/4 split, encoding each test image by itself returned all zeros. The largest change versus encoding the four together was about 3.14 radians. This was dependence on the other inputs in a batch. Test labels were not used to fit the scaler.

The classifier, anomaly detector and group paths now fit on training images once. Held-out values are clipped to the training range. A constant projected dimension maps to zero. For inference, keep the fitted object:

```python
from src.features import AngleTransform

encoder = AngleTransform.fit(train_images, n_qubits=4, seed=0)
encoder.save("encoder.npz")
angles = AngleTransform.load("encoder.npz").transform(test_images)
```

[Regression tests](tests/test_preprocessing.py) check singletons, permutations, added outliers, kernel rows, serialization and fidelity against Qiskit. On the same fixture, both angle and kernel differences fell below 1e-12.

## Qiskit suite and historical outputs

To check the circuits and rerun the broader exploratory suite, install the full dependencies in a separate Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_all_experiments.py
```

[Corrected per-seed values](outputs/experiments_train_only/all_metrics.csv) cover 20 experiments and five seeds. The full run used NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and Qiskit 2.6.3. The `--quick` flag changes sample sizes and seeds and overwrites that local run. The broader suite uses raw-pixel classical baselines, may repeat binary patches between splits, and explores multiple methods. Its best-method differences are descriptive. Use the four-condition study above to isolate symmetry.

The old `outputs/experiments`, `outputs/public_readme` and `outputs/release_media` are historical material from before the fix. Their metrics should not be used as current results. The original depth sweep also failed to pass the requested depth into the circuit. The corrected sweep constructs different circuits whose fixed final gates leave fidelity unchanged.

## Separate audit of circuit structure

The fixed CX chain (including the fixed refresh rotations) does not change the
**ideal fidelity kernel**. With the same preprocessing, the states are
$W_d\lvert\psi(x)\rangle$ where $W_d$ is independent of $x$. In the overlap,
$W_d^\dagger W_d = I$. The fidelity is exactly
$\prod_i\cos^2((\theta_i(x)-\theta_i(y))/2)$, including each term in the double
D4 orbit average. The individual post-CX states may still be entangled.
The legacy classification runner also did not pass through the depth setting.
This audit supersedes the legacy nominal depth ablation for conclusions about CX.

On 12 seeded synthetic L/T splits, training uses 24 canonical examples and
testing uses 96 independently generated, randomly rotated/reflected examples
per seed (noise SD 0.22). Preprocessing is fit on training examples only.
Every arm uses identical data, deterministic preprocessing and SVM settings.

| Kernel | No averaging | D4 averaging |
| --- | ---: | ---: |
| Exact separable fidelity (also fixed CX) | 58.1% | 83.9% |
| RBF on the same angles | 57.9% | 76.4% |
| Local phase only (matched RZZ control) | 57.5% | 77.7% |
| Input-dependent RZZ ring | 56.6% | 78.5% |

D4 averaging changes accuracy by **+25.9 pp** for the separable baseline
(paired seed bootstrap 95% interval: +15.9 to +35.2 pp). With the same D4
averaging, adding RZZ to the matched local phase control changes it by
**+0.8 pp** (-0.8 to +2.4 pp). This small experiment does not establish an
RZZ benefit. These are synthetic simulator results, not hardware results or
a test of advantage over broadly tuned classical methods.

The audit checks depths 0, 1 and 2 against Qiskit on 48 six-qubit angle vectors
(2,304 overlap entries each, maximum discrepancy 1.8 × 10⁻¹⁵), then checks the
vectorized input-dependent ring against the original Qiskit circuit.

```bash
python -m scripts.run_symmetry_audit
pytest -q tests/test_symmetry_audit.py
```

[Per-seed results, settings and numerical checks](outputs/symmetry_audit.json) ·
[Audit source](scripts/run_symmetry_audit.py)


This audit uses a different task distribution, circuit width, split count and regularization protocol from the shape and orientation control above. Its intervals resample seeds. Compare methods within each study.

## Core idea

- Each input is mapped to a normalized feature state via a parameterized encoding.
- Two inputs are compared by a **fidelity kernel**, the squared overlap of their states.
- To build in symmetry, the kernel is **averaged over a finite group** $G$ of input
  transformations (for example the eight rotations and reflections of a square).
- The resulting kernel feeds a standard kernel SVM (classification) or a
  nearest-neighbour anomaly score, and is compared against classical kernels.

## Mathematical sketch

Encode an input $x$ into a unit feature state and compare two inputs by their
squared overlap (a fidelity kernel):

```math
|\phi(x)\rangle = U(x)\,|0\rangle,
\qquad
k(x,y) = \bigl|\langle \phi(x)\,|\,\phi(y)\rangle\bigr|^{2}.
```

Make the kernel invariant to a finite symmetry group $G$ by averaging over the
group orbit of both inputs:

```math
k_{G}(x,y) \;=\; \frac{1}{|G|^{2}} \sum_{g,h \in G}
\bigl|\langle \phi(g\!\cdot\! x)\,|\,\phi(h\!\cdot\! y)\rangle\bigr|^{2}.
```

By construction $k_G$ is two-sided $G$-invariant, i.e. $k_G(g\!\cdot\! x,\,y)=k_G(x,y)$
for every $g \in G$.

## Illustrations

![D4 examples](outputs/public_readme/gallery.png)

[Original project overview](outputs/public_readme/hero.png) · [Historical results plot before the preprocessing fix](outputs/public_readme/selected_result.png)

## Run the interactive preview

Compare shape and orientation predictions in the [browser demo](https://chengadi.science/projects/qegk-vision/#lab).
To run the same controls locally, start `python3 -m http.server 8000 --bind 127.0.0.1` in the repository root and open [the local preview](http://127.0.0.1:8000/demo/).
The [interactive module](demo/lab.js) runs in your browser.
