# QEGK: Entangled Group-Equivariant Quantum Kernels

A simulator-based research prototype for **symmetry-aware image kernels**. Small
image patches are encoded into quantum-inspired feature states, compared with a
fidelity-style kernel, and that kernel is averaged over a finite symmetry group
(rotations / reflections) so the similarity score is invariant to those
transformations. The audit below uses matched classical and circuit controls on a low-data symmetry task.

<p align="center">
  <img src="outputs/public_readme/hero.png" width="760">
</p>

> Simulator-based research prototype. No quantum-advantage claim.

## Reproducible audit: symmetry versus circuit structure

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
**+0.8 pp** (−0.8 to +2.4 pp). This small experiment does not establish an
RZZ benefit. These are synthetic simulator results, not hardware results or
a test of advantage over broadly tuned classical methods.

The audit checks depths 0, 1 and 2 against Qiskit on 48 six-qubit angle vectors
(2,304 overlap entries each; maximum discrepancy 1.8 × 10⁻¹⁵), then checks the
vectorized input-dependent ring against the original Qiskit circuit.

```bash
python -m scripts.run_symmetry_audit
pytest -q tests/test_symmetry_audit.py
```

[Per-seed results, settings and numerical checks](outputs/symmetry_audit.json) ·
[Audit source](scripts/run_symmetry_audit.py)


## Core idea

- Each input is mapped to a normalized feature state via a parameterized encoding.
- Two inputs are compared by a **fidelity kernel** — the squared overlap of their states.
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

## Legacy exploratory visuals and results

<p align="center">
  <img src="outputs/public_readme/selected_result.png" width="520">
</p>

*Legacy exploratory results. Preprocessing and group averaging were not matched across all arms; use the audit above for that comparison.*

<p align="center">
  <img src="outputs/public_readme/gallery.png" width="760">
</p>

*Selected qualitative example inputs and their transformations.*

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_all_experiments.py --quick
pytest -q
```

## Results status

- Exploratory, simulator-based, small scale.
- Legacy exploratory comparisons are not evidence for a gain from entanglement.
- The new audit controls the symmetry prior and preprocessing, and uses a small, synthetic dataset.
- No quantum advantage is claimed. No state-of-the-art claim is made.

## Limitations

- Statevector simulator only, few qubits — classically tractable by design.
- Synthetic / small datasets chosen to probe symmetry and low-data regimes, not
  for external validity.
- No hardware noise model; finite-shot estimation would degrade the kernel.
- Classical kernel methods are the only baselines; deep models are out of scope.
