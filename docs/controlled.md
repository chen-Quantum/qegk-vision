# Does the label survive a rotation?

This CPU study compares two kernels on exactly the same inputs. For each kernel,
we measure what changes when it treats all rotations and reflections of a
square as equivalent. It is separate from the historical 20-experiment suite.

## Protocol

The design below was fixed locally before computing the results. It is a
synthetic control study with no external preregistration.

- **Shape.** Distinguish an L from a T. Both have eleven bright pixels in an
  8 by 8 grid. Add independent Gaussian noise (standard deviation 0.12), clip
  pixels to [0, 1], and take one uniformly random D4 view per source. Each
  partition contains equal numbers of both classes. D4 preserves the label.
- **Orientation.** Draw a horizontal bar of size 2 by 6, add the same type of
  noise, and pair it with an exact quarter turn of the noisy image. Label the
  original 0 and the rotated view 1. D4 must erase this distinction. The two
  views together count as one source.
- **Splits.** Generate independent datasets for eight seeds (0 through 7),
  with separate random streams for tasks, images, partitioning and projection.
  Per seed and task, allocate 32 sources to training, 16 to validation and
  40 to testing before forming any pairs or orbits. Retain every view of a
  source in its assigned partition. For shape, 0 means L and 1 means T.
- **Features.** Fit a single four-angle transform per seed and task on the
  training observations only. Reuse its standardization, projection and angle
  bounds on all views. Clip extrapolated angles to [0, pi].
- **Kernels.** Compare RBF (gamma = 1/4) and exact fidelity, each with the
  identity alone and with the mean over all 64 ordered pairs of D4 views.
  Check each training Gram matrix for symmetry and minimum eigenvalue at
  tolerance 1e-9. Check invariance under every D4 action in the test suite.
- **Selection.** Each condition fits three precomputed-kernel SVMs on training
  data, with C in {0.1, 1, 10}. Select the highest validation accuracy, breaking
  ties toward smaller C. Keep the selected fit without retraining.
- **Primary outcome.** Average accuracy over views within each held-out
  source, then over sources and seeds. Report paired D4 minus plain accuracy
  within each kernel. Also report fidelity minus RBF with and without pooling.
  Positive differences favor the first member of the contrast.
- **Uncertainty.** Use 5,000 percentile bootstrap replicates (seed 20261215
  for shape, 20261216 for orientation). Within each split resample test
  sources with replacement, stratified by class for shape, preserving both
  orientation views and all four predictions together. The central 95%
  intervals condition on the fitted models and their validation choices.
  They exclude training and model selection uncertainty. Intervals are
  descriptive with no multiple-comparison correction.

## Why the fidelity is computable on a CPU

For this repository's `entangled_cx` circuit, the same unitary $V$ follows
the data-dependent layer in every state. Thus $V^\dagger V = I$. Applying
$R_y(a)$ to $|0\rangle$ gives amplitudes $\cos(a/2)$ and $\sin(a/2)$.
The one-qubit overlap for angles $a,b$ is
$\cos(a/2)\cos(b/2)+\sin(a/2)\sin(b/2)=\cos((a-b)/2)$.
Tensor products multiply the overlaps. Squaring gives

```math
k_F(x,y)=\prod_{j=1}^{4}\cos^2\!\left(\frac{x_j-y_j}{2}\right),
\qquad k_R(x,y)=\exp\!\left(-\tfrac14\|x-y\|_2^2\right).
```

Here $x,y$ denote angle vectors. The fixed CX gates cannot change this
fidelity. Other encodings with data-dependent gates after the CX layer can
have different kernels.

Double averaging gives the inner product of two mean feature vectors, so
the averaged Gram matrix is positive semidefinite. A rotation or reflection
permutes the views inside either mean. We sort the eight vectors before
summing to make their order deterministic even for a numerically tied SVM.
On the orientation task each pair must then receive the same prediction.
Exactly one of the two labels is correct, so the invariant classifier must
score 50% on **every** split.

## Reproduction

From the repository root, with Python 3.12 and NumPy, SciPy, scikit-learn
and Matplotlib installed, run

```bash
python -m unittest tests.test_controlled
python scripts/run_controlled.py --out rerun --check
```

This example writes to `rerun/`. Without `--out`, the script uses `run/` in
the repository root. It refuses to overwrite the [published results](../outputs/controlled)
or write through linked output files. Use a fresh directory to keep a previous run.
The CSV files record source partitions (`splits`), per-view held-out labels
and predictions (`predictions`), validation scores, selected C and minimum
training eigenvalues (`folds`), and aggregate accuracies (`summary`) and
paired differences (`contrasts`) as fractions. Multiply differences by 100
to obtain percentage points. Identify sources by (task, seed, source).

Use the versions in `requirements-control.txt` for `--check`. The check
compares the splits, summary, contrasts and SVG byte for byte. All fields
in the fold and prediction tables must agree in order, with two exceptions
for numerical variation across CPU libraries.

- Minimum training eigenvalues can differ by at most 1e-12 in absolute
  value. The original 1e-9 PSD check still applies to each training matrix.
- A pooled orientation prediction may flip only if both views of the same
  source flip together for that method and both absolute SVM decision
  values are at most 1e-12. The new labels must agree with the signs of
  those values (zero selects 1). Each pair must still score exactly 50%.
  All shape and unpooled predictions must match exactly.

These are checks on reproduction. They do not change model selection,
the original decision rule or any saved predictions. A source contributes
two flips to the reported count if both pooled methods flip on it.

## Observed results

![Accuracy and uncertainty for each task](../outputs/controlled/figure.svg)

Each pooled kernel classified 317 of 320 shape sources correctly. They made
the same three errors. On orientation, each pooled kernel classified 320 of
640 views correctly. They sometimes predicted different labels for the same
pair, yet each got one view right and one wrong.

| Task | RBF, D4 minus plain | Fidelity, D4 minus plain |
| --- | ---: | ---: |
| Shape | +19.69 [+15.63, +24.06] | +18.13 [+14.38, +22.19] |
| Orientation | -33.28 [-35.94, -30.63] | -32.97 [-35.47, -30.31] |

Values are percentage points with paired 95% intervals. See
[all contrasts](../outputs/controlled/contrasts.csv) and
[split diagnostics](../outputs/controlled/folds.csv). The smallest observed
training eigenvalue was approximately $-6.5\times10^{-15}$, within tolerance.

The gain on shape is consistent with using a valid symmetry prior. The
classical baseline obtains the same pooled accuracy. The orientation task
deliberately breaks the prior and illustrates its cost. Both tasks reuse
fixed templates with fresh noise. They cannot establish generalization to
new templates, real images, hardware performance or a quantum advantage.
The numerical run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
scikit-learn 1.8.0 and Matplotlib 3.10.8. Floating-point details can affect
predicted labels in tied cases across platforms.
