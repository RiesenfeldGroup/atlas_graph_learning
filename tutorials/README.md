# Atlas tutorials

Three worked notebooks for the `Atlas` data structure from *Atlas-based Manifold
Representations for Interpretable Riemannian Machine Learning* (AISTATS 2026).
They are teaching material, not experiments: nothing here produces a figure in
the paper, and nothing in the paper depends on anything here.

They are meant to be read in order. The first shows what the chart machinery
does on a manifold where every answer can be checked against ground truth; the
second shows the same machinery when the manifold is known only through a
sample and the charts have to be estimated. The third returns to a known
manifold one level up, where charts are built by *composing* the atlas of
notebook 1 with a second atlas on a fiber.

| | notebook | manifold | charts | runtime |
|---|---|---|---|---|
| 1 | [`01_grassmann_atlas.ipynb`](01_grassmann_atlas.ipynb) | Grassmannian $\mathbf{Gr}_{n,k}$ | the canonical Ehresmann atlas, in closed form | ~5 min |
| 2 | [`02_learned_atlas_from_point_clouds.ipynb`](02_learned_atlas_from_point_clouds.ipynb) | Stanford bunny; hematopoiesis scRNA-seq | learned from the point cloud | ~18 min |
| 3 | [`03_stiefel_atlas.ipynb`](03_stiefel_atlas.ipynb) | Stiefel $\mathbf{St}(n,k)$, and the sphere and $O(n)$ as its two edges | Ehresmann base $\times$ Cayley fiber, in closed form | ~7 min |

All three carry their executed outputs, so they can be read without running
anything.

> **Notebook 3 imports `atlas_stiefel.py`, which is currently untracked in git.**
> That module is not part of the paper's experiment set and nothing else in the
> repository imports it. If `tutorials/` is committed without it, notebook 3
> will not run for anyone else.

## Running them

```bash
virtualenv .venv
.venv/bin/pip install -r ../requirements.txt
cd tutorials
../.venv/bin/python -m jupyter lab
```

Run from this directory. The repository's modules import each other flat, so
the repository root has to be on `sys.path`; importing `atlas_tutorial_utils`
puts it there, which is why that import comes first in both notebooks.

Notebook 2 additionally needs `anndata` and `dynamo-release` for Part B, both
of which are in `requirements.txt`.

## Data

| what | where it comes from | size |
|---|---|---|
| Stanford bunny | downloaded on first run from the Stanford 3D Scanning Repository into `../data/bunny.tar.gz`, then cached | 4.9 MB |
| hematopoiesis | `../data/hematopoiesis.h5ad`, already in the repository; equivalently `dyn.sample_data.hematopoiesis()` | 100 MB |

Both notebooks work at the low-thousands of points, deliberately. `fasterpam`
needs a dense $n \times n$ distance matrix and `AtlasGeneral.construct_dense_graph`
is an $O(n^2)$ Python loop over mesh points, so a few thousand sample points is
the comfortable ceiling on a workstation. The notebooks say so where it matters.

## What is in `atlas_tutorial_utils.py`

- **`learn_atlas`** — the paper's Atlas-Learn procedure as a function. It exists
  in the repository only as cells 8/10/12 of
  `naive_randomized_atlas_on_klein.ipynb`, duplicated in
  `naive_dynamo_atlas.ipynb`; this is the same loop, unchanged in substance.
  Notebook 2 prints the loop before calling it, so nothing is hidden.
- **`knn_geodesic_matrix`** — the reference metric that atlas geodesics get
  compared against. Raises rather than returning infinities if the kNN graph is
  disconnected.
- **`metric_distortion`** — the measurement the main README prescribes for
  choosing the number of charts.
- **`load_bunny` / `download_bunny`** — the dataset, with a plain-ASCII PLY
  reader so there is no mesh-library dependency.
- Two small plotting helpers.

Notebook 3 does not use this module — it imports `atlas_stiefel.py` from the
repository root directly, since the Stiefel atlas is closed-form and needs no
learning step.

## Tests

The notebooks are backed by tests in `../tests/`, which run with the rest of the
suite (260 total):

| file | tests | covers |
|---|---|---|
| `test_grassmann_transition.py` | 28 | Ehresmann transitions, written from the definition |
| `test_model_aic.py` | 8 | `get_model_aic`, including its scale non-invariance |
| `test_stiefel_atlas.py` | 134 | the bundle atlas, cocycles, monodromy, the sphere and $O(n)$ edges, the Cayley retraction |

## Things the notebooks found

Building these turned up four defects, several measurements, and two usage
traps worth recording. Each is stated in the notebook where it comes up, and
`../CORRECTIONS.md` carries the full write-ups.

**Fixed in the code.**

1. `GrassmannAtlasGraph.transition_map` and `get_neighbor` never preserved the
   subspace, and raised `LinAlgError` on roughly half of all inputs. Both were
   dead code — nothing in the repository called either — so no published number
   moves. `tests/test_grassmann_transition.py`, 28 tests.
2. `AtlasGeneral.get_model_aic` could not be called at all: it reads
   `self.max_logprobs`, which nothing in the class ever assigned.
   `get_ind_to_chart` now caches it. `tests/test_model_aic.py`, 8 tests.
3. `grassmann_experiments_data.py` ran the full three-configuration experiment
   at module scope, so importing it for a helper silently reran everything and
   overwrote `grassmann_data/`. Now behind `if __name__ == "__main__"`.

**Documented, not fixed.**

4. `AtlasGeneral.get_model_aic` is not scale invariant, so its ranking of chart
   counts depends on the units of the data. On the bunny at 6/16/36 charts it
   prefers the fewest charts in metres and the most in millimetres.
   `chart_to_fun` returns a squared residual in the data's own length units,
   not a normalized log-density. Warned about on the method and in the main
   README.

**Measurements.**

5. The mesh graph's `eps/delta` ratio, not the atlas, sets most of the
   systematic "atlas geodesics read short" effect. At the default ratio of 10
   the bunny's distances come out ~10% short (median ratio 0.896); at 2 they
   are essentially unbiased (0.986). Correlation stays in 0.983-0.992 across
   that entire range, so it cannot detect the problem — the median ratio is the
   diagnostic. Section A5b of notebook 2.
   `carlsson_dist_experiment_naive.py` runs at the default ratio, so whether
   the paper's ~0.83 Klein factor is partly the same artifact is an open
   question — one rerun would settle it.
6. `find_chart` on the Grassmannian is greedy and agrees with the true nearest
   chart centre 88% of the time on $\mathbf{Gr}_{6,2}$ and 69% on
   $\mathbf{Gr}_{8,3}$. This is not a defect — it is cheap and "a good chart"
   is all the algorithms need — but it is why the paper's estimators re-chart
   ad hoc rather than relying on the Ehresmann charts. Section 3 of notebook 1.
7. `normalize=True` on the streaming Stiefel optimizers replaces the decaying
   `lr / (t + t0)` schedule with `tau = lr / ||G||`, a fixed angular step. The
   estimator then does not converge — it equilibrates at an accuracy floor
   growing like $\sqrt{\texttt{lr}}$, measured log-log slope **0.499**.
   `end_to_end_timing()` passes this flag, which is why the committed
   `end_to_end_timing.csv` shows subspace distances of ~0.9998 (total
   non-convergence) while its docstring claims the opposite. Timing columns
   unaffected; accuracy columns should not be quoted. Section 8 of notebook 3.
8. The canonical Stiefel atlas enumerates $2^{k-1}k!$ fiber centers at
   construction: 322,560 at $k=7$ taking 13 s and 126 MB, 5.2M at $k=8$. Usable
   to about $k=7$, so the canonical atlas cannot chart an orthogonality-
   constrained neural-network layer. The ad hoc charts have no table and no
   ceiling, and are what the optimizers use. Section 3 of notebook 3.
9. The base trigger `|A| >= 1` is a conservative margin, not a cliff: along a
   smooth path the ad hoc coordinates round-trip at ~3e-15 well past it.
   Section 6 of notebook 3.

12. The paper's asymptotic claim for the Grassmann Fréchet-mean estimators is
    that `MANOPT-RET` grows quadratically in $k$ at fixed $n$ while the atlas
    grows linearly. Measured at $n=1000$ over $k \in \{25,50,100,200\}$, the
    atlas exponent is **0.98** — linear, as claimed — but `MANOPT-RET` fits at
    **1.35**, not 2.0. Its local exponent climbs across the sweep (1.23, 1.33,
    1.51), consistent with a $c_1 nk + c_2 nk^2$ cost whose quadratic term has
    not yet taken over at $k/n = 0.2$. The direction of the claim reproduces;
    the magnitude does not at reachable sizes. Those exponents are from one
    workstation and will move with the BLAS build and the machine load, which
    is why section 6b's prose quotes no timings or speedup factors and asks the
    reader to read the slopes off their own run instead. Section 6b of
    notebook 1, which is optional only because it is slow.
13. Timing these estimators needs the **minimum** per-iteration time, not the
    mean or median. On a loaded workstation a median made the atlas appear to
    get *faster* from $k=100$ to $k=150$, which is impossible. This repository
    already records `oja_retraction_timing_min.csv` alongside the mean; prefer
    the min file. Section 6b of notebook 1.

14. A chart on the bunny is a **collar, not a disk**. At 24 charts, chart 4's
    cell wraps the base of both ears at once: deleting it splits the 1889-point
    sample into three pieces (1605, 93, 82), the two fragments being exactly
    the ear-tip cells of charts 12 and 0. On the full-resolution mesh the
    region has $b_0=1$, $\chi=-1$, so $b_1=2$ — homotopy equivalent to a figure
    eight, fitted with a quadratic graph over a plane. It carries the worst
    residual in the atlas (11.0% of cell diameter against 0.6% for the best),
    and the two ear-tip domains enclose the opposite face of their own ear (39
    and 119 full-mesh vertices at >3x geodesic/ambient ratio). The cause is
    chart radius against local feature size: 27.7 mm median radius against
    2-4 mm at the ears, about 11x over. **Neither remedy works** — geodesic
    k-medoids takes fold-crossing domains 4 -> 2 but non-disk cells 2 -> 3 with
    one cell disconnected; going 24 -> 48 -> 96 charts moves non-disk 2, 5, 2
    and fold-crossing 4, 3, 5 while only the residual improves (3.9% -> 1.8%).
    Sections A2b and A6b of notebook 2. The collar test itself is ten lines and
    needs no ground truth, which is the transferable part.
15. **The bunny never satisfies the Niyogi-Smale-Weinberger condition**, at any
    decimation. Reach bounds on the full mesh: 1.71 mm from curvature
    (1st-pct 1/kappa_max, stable across fit scales k=12-48) and 2.88 mm from
    the geodesically verified bottleneck, so tau <= 1.71 mm and the condition
    asks eps < sqrt(3/5) tau = 1.32 mm. Measured eps against a dense surface
    proxy: **5.05 mm at res3, 2.56 at res2, 2.22 undecimated** — short by 3.8x,
    1.9x and 1.7x. Decimating to 1889 points is not what broke it; the scan was
    already 1.7x short of its own sharpest features. Walking the density up on
    one ear at full resolution clears the collar early (between 200 and 400
    points, well above the bound, so the bound is sufficient and not necessary)
    and drops the residual from ~12% to ~1.5%, but the fold-crossing domains
    survive at every density available, because that failure is set by chart
    radius rather than by eps and radius is floored by needing enough points
    per chart for a stable quadratic. Section A6b of notebook 2, optional.
16. The **decimated bunny meshes are not manifolds**. `bun_zipper_res3.ply` has
    83 duplicate faces and 103 edges shared by three or four triangles, giving
    Euler characteristic -6; res2 is similar. The undecimated `bun_zipper.ply`
    is clean: dropping its 1113 unused vertices leaves chi = -3, genus 0 with
    the scanner's five holes. Harmless to the atlas, which only ever sees
    vertex coordinates, but any mesh-based check has to use the full mesh --
    which is why A2b's own test is built on the sample's kNN graph instead.

17. **The five-iteration Cayley retraction of Li et al. (2020) is not exact,
    and the residual accumulates.** `Cayley_loop` runs five fixed-point steps
    toward $(I - \tfrac{t}{2}W)Y = (I + \tfrac{t}{2}W)X$; the atlas chart map on
    $\mathbf{St}(n,n) = O(n)$ solves the same system once. At $n=190$ and
    exactly Li's own step cap $\alpha = 1/\lVert W \rVert_1$ the truncation
    lands at $\lVert Y^\top Y - I \rVert \approx 1.5\times10^{-8}$ against
    $\sim\!10^{-14}$ for the solve, and it degrades like a fifth power above
    the cap ($4\times10^{-6}$ at $2\times$, $5\times10^{-3}$ at $5\times$,
    divergent by $10\times$). Over 600 optimizer steps at $n=96$ the residual
    climbs from $\sim\!10^{-6}$ to $\sim\!10^{-4}$ while the exact solve holds
    $10^{-13}$. Li's shipped `SGDG.step` re-orthonormalizes on a 1-in-101 random
    branch (`stiefel_optimizer.py:91-93`), unexplained in the paper; against
    that curve it reads as a drift patch, and it works as one — the trace is a
    sawtooth and the patched run stays two orders of magnitude tighter. That
    `qr_retraction` is the sign-fixed variant, multiplying $Q$ by
    $\mathrm{sign}(\mathrm{diag}(R))$, so unlike the bare `qr` of trap 10 it
    cannot flip a coset: 0 flips in 200 draws against 99. Note the
    cap is safer than its worst case: $\lVert W \rVert_2 \le \lVert W \rVert_1$
    bounds the contraction factor by $1/2$, but $\lVert W \rVert_1$ runs about
    $6\times$ $\lVert W \rVert_2$ at $n=190$, so the realized factor is $0.08$.
    Section 9 of notebook 3.
18. **What that drift costs is a few percent, not a training failure**, which is
    not what the source notes for the experiment expected. The drift is
    one-sided — every singular value of the truncated iterate sits above one, so
    it compounds rather than cancelling — but the end-of-training matrix has
    $\sigma \in [1.0000094, 1.0000136]$, giving $\sigma_{\max}^T$ of about
    **1.011 at $T=784$** (pixel-MNIST) and **1.056 at $T=4000$** (the copying
    task), with the QR branch cutting both by more than an order of magnitude.
    So the factual half of the claim in `siamop26/methods_and_experiments.md`
    holds ($10^{-13}$ vs $10^{-4}$, accumulating) and the implied consequence
    does not: no accuracy difference should be expected from it. The defensible
    claim is the narrow one — one solve instead of five matmuls, no periodic
    correction, an exact constraint instead of an approximate one. The harness
    for the accuracy comparison exists (`siamop26/expRNN/atlas_optimizer.py`,
    three arms sharing an initialization) and has never been run; Thread A was
    cut from the SIAM OP26 talk. Section 10 of notebook 3.

**Usage traps (not defects).**

10. `np.linalg.qr` is not a retraction. It fixes no sign convention, so
    re-orthonormalizing an iterate with `qr(X + step)[0]` can flip the $O(k)$
    coset — 33–38 flips per 300 steps in $\mathbf{St}(20,4)$. Ad hoc charts have
    no branch bit by design, so they silently misread such frames. Use a real
    retraction such as `oja_cayley_woodbury`, which cannot flip orientation.
    Section 6 of notebook 3.
11. `base_cocycle` is only defined on a chart **overlap** — it relates two
    coordinate representations of one point. Given two different points it
    returns the matrix of principal-angle cosines, which is not orthogonal.
    Section 5 of notebook 3.

## Regenerating

The notebooks carry their outputs. To re-execute in place:

```bash
cd tutorials
../.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=5400 01_grassmann_atlas.ipynb
```

Everything is seeded, so the numbers reproduce — except wall-clock timings,
which are the x-axis of the runtime figure in notebook 1 and are a property of
the machine.
