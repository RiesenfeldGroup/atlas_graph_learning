# Corrections

Mathematical errors found in the code after the AISTATS 2026 submission, with
their status. Each entry records what was wrong, what the corrected form is,
whether it changes anything the paper asserts, and what still has to happen.

**Two of the three require a correction to be submitted.** They are listed
first. Nothing in this file is a hyperparameter question; for those see
`HYPERPARAMETERS.md`.

---

## 1. `yao_utils.construct_boundary_fun` — cross term was doubled

**Status: fixed in code 2026-08-13. Correction to the paper to be submitted.**

The boundary function decides Klein-chart membership: `boundary_fun(xi) >= 0`
is the condition that hands the principal flow to a different chart
(`yao_utils.py:667`, `:757`, `:892`, `:1167`). It is meant to be the signed
ball test on the chart map that `xi_chart_to_ambient` implements,

    phi(tau) = center + L tau + M h_mat.T [1, quad(tau)],
    b(tau)   = ||phi(tau) - center||^2 - rad^2.

With `L`, `M` orthonormal and mutually orthogonal, and `nu = h_vec + H.T
quad(tau)` the normal coordinates, that expands to

    ||tau||^2 + quad.T (H H.T) quad + 2 quad . (H h_vec) + ||h_vec||^2 - rad^2.

The code bound `Hth2 = 2 * (H h_vec)` and then added `2 * np.dot(Hth2,
tau_quad)`, doubling a term that was already doubled: coefficient 4 where the
expansion gives 2. The other three terms were correct, which is what fixes the
intended expression beyond argument.

**Smallest demonstration.** One tangent and one normal coordinate, `h_vec =
[1]`, `H = [[1]]`, `rad = 1.2`, `L = e_1`, `M = e_2` — the curve `t -> (t, 1 +
t^2)`:

    truth(t) = t^2 + (1 + t^2)^2 - 1.44 = t^4 + 3 t^2 - 0.44
    coded(t) = t^4 + t^2 + 4 t^2 - 0.44 = t^4 + 5 t^2 - 0.44

The positive root moves from `t = 0.374329` to `t = 0.294115`. At `t = 1/3` the
point is genuinely inside the ball (`-0.094`) and the old code reported it
outside (`+0.128`), triggering a chart switch that should not happen. The sign
of the error follows `(H h_vec) . quad`, so on a real fit the boundary moves
outward in some directions and inward in others rather than uniformly
shrinking. At the Klein shape (d = 2, ambient R^9) the discrepancy is O(1): the
worst of 20 random chart/point pairs was 7.2.

The corrected form is the sphere special case (`A = I`, `b = 0`, `c = -rad^2`)
of the general ellipsoid expansion in `atlas_general.construct_boundary_fun`,
and the two implementations now agree numerically.

**What it affects.** Every chart-membership decision in the Klein/RPB pipeline,
hence the reported principal-boundary trajectories. `AtlasGeneral` has its own
boundary function and is unaffected, so nothing in the dynamo, HMP, or
transition-rule results moves.

**The magnitude on the real fits.** Measured 2026-08-13, on the 64 fitted
charts, at the `delta = 0.1` mesh resolution `construct_mesh_graph` actually
uses:

| | corrected | as published |
|---|---|---|
| mesh points inside a chart domain | 26904 | 28660 |
| of 36864 grid points swept | 73.0% | 77.7% |

The domains lose **6.1%** of their points. Every one of the 1756 points that
changes status was inside its chart under the old coefficient and is outside it
now — no chart gains a point anywhere — so on these fits the error was a
uniform over-inclusion, not the two-way distortion the sign argument above
allows in general. That is because the fitted intercepts are small
(`max ||h_vec|| = 0.32` against `rad = 1.2`), which also makes the effect far
milder than the O(1) discrepancy random charts produce. The count 26904 is
confirmed independently: it is the mesh size `klein_atlas.__init__` reports when
it builds `G_brute`.

**The RPB rerun.** Done 2026-08-13: 2000 iterations, 8h05m (271.9s of it
building the atlas), written to `data/stored_paths/`. The paths are well behaved
— everything finite, `max |xi| = 1.179` against `rad = 1.2`, so the flows stayed
inside the corrected domains — and they make 15 chart transitions between them
(7 positive, 3 negative, 5 boundary), which is to say the corrected boundary
function is what decided them. Qualitatively the claim survives: the positive
flow tracks the convex band at `phi ~ 0`, the negative flow the concave band at
`phi ~ pi`, and the principal boundary runs midway between the two on both
sides, at `phi ~ 4.6` and `phi ~ 1.6`.

**What still has to happen.** Figure 3 has to be redrawn from those paths in
`klein_graphic_aistats.ipynb`, which needs a LaTeX installation this machine
does not have (`rpb_rerun_polar.png` at the repo root is a LaTeX-free stand-in,
enough to check the result but not the published figure). And if the correction
is to state how far the *trajectories* moved, not just the domains, the same
2000 iterations have to be run once more against the old coefficient for a
side-by-side; that has not been done.

**The earlier "blocked on missing data" note was wrong.** `data/klein_synthetic`
is not missing in a way that matters: `generate_klein_data.py` regenerates the
point cloud from seed 600 in about two seconds, and the archived copy in
`data/klein` agrees with the regenerated one to 1.8e-15. The 64 chart fits come
from the computational cells of `generate_8x8_charts.ipynb`. Both were rerun on
2026-08-13.

**Tests.** `tests/test_boundary_fun.py` (15 tests). 12 of the 15 fail against
the old coefficient; the 3 that pass are deliberate controls, cases where
`h_vec` or the cross term vanishes.

---

## 2. `yao_utils.naive_approximate_dist` — three defects

**Status: fixed in code 2026-08-13. Correction to the derivation to be
submitted; see below for why the built supplement may not need one.**

Fixed together on 2026-08-13:

1. **Completion of the square.** The radicand is `c^2 (t^2 + 2at + b)`, which
   completes to `(t + a)^2 + b - a^2`. The code used `b - a`. Relative error up
   to 109%, and some inputs produced `nan` from a negative radicand.
2. **The degenerate branch was dead code.** Guarded on `mu_01 - mu_00 != 0`,
   but `c_sqr` and `mu_01 - mu_00` vanish together, so it always fell through
   to `return 0.0`. The correct value is `sqrt(lam + mu_00)`. With `K = 0` —
   the dynamo configuration, where the supplement sets all quadratic
   coefficients to zero — every distance was reported as 0.
3. **The branch cutoff used an absolute tolerance.** `np.isclose(0, c_sqr)`
   compares against `atol=1e-8`, but `c_sqr` carries the units of the
   radicand. At Klein-chart scales it fired at `c_sqr ~ 1e-11` and returned the
   constant approximation where the closed form was good to 13 digits. Now
   `c_sqr <= eps * (lam + mu_00)`, which is where the two branches are measured
   to be equally accurate.

**Provenance.** (1) came from the derivation itself, in
`AtlasGraph---AISTATS2026/for-repo/path-lengths.tex`, not from a transcription
slip — the code matched that derivation exactly. This is why the tests check
against numerical quadrature of the defining integral rather than against any
algebraic expression.

**What the paper asserts.** The built supplement states only the integral, has
no closed form in it, and its pointer to one is commented out. So the fix moves
the code *toward* the published definition, and the correction needed is to the
unpublished derivation rather than to a published claim — worth confirming
against the submitted PDF before deciding whether anything must be filed.

**What it affects.** Klein/RPB numbers via `evaluate_pos/neg_flow_spectrum` ->
`logarithm_through_graph`, i.e. `carlsson_rpb_experiment.ipynb` — the same rerun
entry 1 needs, and it is not blocked either. `atlas_general` never calls it.

**Tests.** `tests/test_naive_approximate_dist.py` (28 tests), against
`scipy.integrate.quad` of the defining integral. 27 of the 28 fail against the
old implementation.

---

## 3. `atlas_general.construct_boundary_fun` — constant term of the fit

**Status: fixed, on branch `fix/boundary-fun-constant-term`. No correction
expected.**

The composition was taken about `x_0` rather than about the shifted origin
`x_0 + M h_mat[0]`. The quadratic is fit by least squares and so carries an
intercept, which displaces the whole chart image. Correcting it was a large
end-to-end improvement, and it is what exposed the separate implicit assumption
that a chart's origin is interior to its own domain — see the note at the top
of `HYPERPARAMETERS.md`.

**Effect on the reported distortion, measured 2026-08-13.** The Klein
metric-preservation experiment (`carlsson_dist_experiment_naive.py`, the same
`random_klein` atlas, seed 493, the same 100 pairs) was rerun against the
archived submission numbers. The reference distances are bit-identical, so the
comparison is clean; the atlas distance changed on all 100 pairs.

| atlas/reference | submitted | corrected |
|---|---|---|
| median | 0.8274 | 0.8278 |
| min | 0.2554 | 0.4416 |
| max | 1.7727 | 1.0249 |
| correlation | 0.9040 | 0.9522 |

The change is favourable and it is in the tails, not the centre: the median is
unmoved to three decimals, while the worst under- and over-estimates both pull
in sharply and no pair now overshoots the reference by more than 2.5%. The
systematic factor of about 0.83 — the atlas reads geodesics as shorter than the
kNN reference — is untouched by the fix and is a separate question. Since the
published claim is that the atlas preserves the metric, the corrected numbers
support it more strongly than the submitted ones, which is why no correction is
expected here.

Recorded for completeness because it is the same function name as entry 1 in a
different class, which is a standing source of confusion.

---

## 4. `atlas_grassmann.transition_map` / `get_neighbor` — never preserved the subspace

**Status: fixed in code 2026-08-17. No correction expected; both were dead
code.**

Found while writing `tutorials/01_grassmann_atlas.ipynb`, which is the first
thing in this repository to call either function.

A transition renames a point's coordinates without moving the point, so
`grass_dist` between the before and after spanning matrices must be zero. It
never was. Two independent faults:

1. **`transition_map` selected the target chart's rows from the wrong block.**
   `row_rest = [j if j != start_ind else stop_ind for j in range(k)]`.
   `stop_ind` indexes the *conjugate* tuple, so in the blockwise layout its row
   is `k + stop_ind`; used bare it picks a second row out of the identity
   block. Whenever `stop_ind` collided with a surviving `j` the selection was
   rank-deficient and `np.linalg.inv` raised.
2. **`get_neighbor` returned unsorted chart tuples.** It substituted the
   incoming ambient index in place, preserving positional order.
   `conjugate_tuples` and `blockwise_inds` both build their answer by sweeping
   `range(n)` ascending, so an unsorted chart tuple indexes a different chart
   than it names. `find_chart` sorts, which is what made the mismatch
   invisible.

**Magnitude.** Over 700 (chart, transition) pairs on Gr(5,2), Gr(6,2), Gr(6,3)
and Gr(7,3): `LinAlgError` on 320, and on the remaining 380 the worst
`grass_dist` was 2.08 against pi/2 = 1.571 for an unrelated subspace. The
corrected form agrees with an independent reference route — out to the ambient
spanner and back in through `ingest_spanning_matrix` — to 1e-10 on every pair.

**What it affects: nothing.** Neither function had a caller. `PseudoGiFEE_atlas`
changes charts by rebuilding the ambient spanner and re-ingesting it, and the
paper's mechanism is ad hoc re-charting via `QA_from_A`, not Ehresmann-to-
Ehresmann transitions. The Grassmann figure is unaffected.

**A byproduct worth keeping.** The corrected form makes the singular case
meaningful rather than accidental: `M_{c'}` is the identity with one row
replaced by `A[stop_ind]`, up to a row permutation, so its determinant is
`± A[stop_ind, start_ind]`. A vanishing pivot is the geometric statement that
the subspace is outside the target chart's domain, and the function now raises
with that message instead of returning a large meaningless number.

**Tests.** `tests/test_grassmann_transition.py` (28 tests). 11 of the 28 fail
against the old implementation.

---

## 5. `atlas_general.get_model_aic` — could not be called, and is not scale invariant

**Status: the crash fixed in code 2026-08-17; the scale dependence documented,
not fixed. No correction expected — no published number uses this function.**

Two separate problems, found while writing section A6 of
`tutorials/02_learned_atlas_from_point_clouds.ipynb`.

**It raised on every call.** `get_model_aic` reads `self.max_logprobs`. Nothing
in the class ever assigned that attribute — `get_ind_to_chart` computed exactly
the required quantity and threw it away, returning only the argmax. So the
method the README offers as an alternative model-selection criterion had never
run. `get_ind_to_chart` now caches it, and `get_model_aic` calls it if the
cache is cold.

**It is not scale invariant, and that flips its answer.** `chart_to_fun`
returns `-(squared normal residual)`, which carries units of length squared. It
is not a normalized log-density: there is no variance and no
`log(2 pi sigma^2)` term to make it dimensionless. Rescaling the sample
rescales the likelihood term by the square of the factor while
`get_num_params_aic()` does not move.

Measured on the Stanford bunny, 1889 vertices, d = 2 in R^3:

| charts | AIC in metres | AIC in millimetres |
|---|---|---|
| 6 | 84.1 | 116260 |
| 16 | 224.0 | 20257 |
| 36 | 504.0 | 6954 |

In metres the residuals are ~1e-3 m, so the likelihood term is negligible and
AIC just counts parameters — it prefers the *fewest* charts. On the identical
point cloud in millimetres it prefers the *most*. Same manifold, same fits,
opposite conclusion.

This is documented rather than fixed because fixing it means deciding what the
noise model is, which is a modelling question and not a transcription slip. The
method and the README now carry the warning, and `tests/test_model_aic.py` pins
the scale dependence so it is not mistaken for a capability.

---

## Not a code defect: `eps / delta` sets most of the geodesic-shortening bias

**Status: measured 2026-08-17 on the bunny, not on the Klein bottle. Open
question for the paper.**

`construct_dense_graph(delta, eps)` defaults to `eps = 10 * delta`. `eps` is
the longest edge the mesh graph will add, so at that ratio the graph grows
edges leaping between mesh points on opposite sides of a fold, and shortest
paths take those short-cuts.

On the bunny (1889 vertices, 24 charts, `delta = 0.004`, 60 pairs against an
8-NN reference — section A5b of
`tutorials/02_learned_atlas_from_point_clouds.ipynb`, which is where these
numbers are reproducible):

| eps / delta | edges | correlation | median atlas/reference |
|---|---|---|---|
| 10 | 782267 | 0.9891 | 0.8961 |
| 5 | 177456 | 0.9915 | 0.9325 |
| 3 | 60024 | 0.9914 | 0.9581 |
| 2 | 22380 | 0.9828 | 0.9855 |

The systematic shortening is therefore mostly a property of the mesh graph, not
of the atlas.

**The asymmetry is the useful part.** The bias moves from 10% short to
essentially unbiased across the sweep, while correlation stays between 0.983
and 0.992 throughout. So correlation is not sensitive enough to detect that the
mesh is short-cutting — an atlas judged on correlation alone looks equally good
at every setting here while its distances are 10% wrong at one end. Correlation
does have a shallow optimum around `3-5 * delta`, falling off at large
`eps` (short-cuts scramble the ordering) and at small `eps` (sparse graph,
staircasing paths). Verified stable across chart counts 10 and 24 and two
k-medoids seeds.

**Why this matters here.** `carlsson_dist_experiment_naive.py:25` calls
`ka.construct_dense_graph()` with the defaults, so the Klein metric-
preservation experiment runs at `eps = 10 * delta` — the regime that costs 11%
on the bunny. Entry 3 above reports a systematic factor of about 0.83 on Klein
and calls it "a separate question". This is a candidate answer to that
question, and one rerun of that script at a tighter ratio would settle it. It
has not been done.

`HYPERPARAMETERS.md` already lists the `delta`/`eps` relationship as
undocumented and notes that `eps = 10 * delta` "looks like it encodes" the
connectivity requirement without anything saying so. That entry can now be
closed with a number.

---

## Also fixed: `grassmann_experiments_data.py` ran on import

**Status: guarded 2026-08-17. Not a correctness issue; a hazard.**

The module ran `generate_data` for all three configurations at module scope, so
`import grassmann_experiments_data` — which the tutorial notebook does, for
`GiFEE_experiment` — silently reran the entire battery and overwrote every file
in `grassmann_data/`. Now behind `if __name__ == "__main__"`; running the
script directly is unchanged.

Checked while fixing it: rerunning `generate_data` reproduces all 15 of its
scientific arrays bit-identically (iterates, distances, chart logs, samples).
Only the 8 wall-clock timing arrays differ, and those are the x-axis of the
published figure and are properties of the machine.

---

## Also covered: `atlas_stiefel.py` was untracked, unreferenced and untested

**Status: tests added 2026-08-17. No code change to the module.**

`atlas_stiefel.py` (960 lines, dated 2026-06-01) implements the
Ehresmann–Cayley bundle atlas on `St(n, k)`. It is **untracked in git**, nothing
in the repository imports it, it is absent from the README, and the two design
documents its module docstring cites — `stiefel_atlas_feasibility.md` and
`grassmann_stiefel_so_notes.md` — are not present. That is the same profile as
entry 4, which turned out to be broken.

This one is not. Its `__main__` self-test passes, and
`tests/test_stiefel_atlas.py` (134 tests) now pins the contract from the
definitions: round-trip identity, orthonormality, the bundle cocycle, branch
monodromy, ad hoc recentering, and the `k = 1` / `k = n` edges where the
manifold degenerates to the sphere `S^{n-1}` and the orthogonal group `O(n)`.
The suite is 260 tests total. `tutorials/03_stiefel_atlas.ipynb` is the module's
only entry point.

Two things found while writing that notebook:

1. **`normalize=True` replaces the step schedule, and the shipped timing CSV
   records non-convergence.** `StreamingPCA*` accept `normalize`, which swaps
   `tau = lr / (t + t0)` for `tau = lr / ||G||` — a fixed angular step that
   never decays. The iterate then equilibrates at an accuracy set by `lr` rather
   than converging. Measured at n=256, k=5, b=1, T=4000, the final
   `subspace_dist` is U-shaped in `lr`: 0.849 at lr=0.003 (transient unfinished),
   0.086 at 0.01, 0.137 at 0.03, 0.258 at 0.1, 0.437 at 0.3, 0.743 at 1.0.
   `end_to_end_timing()` passes `normalize=True`, and the committed
   `end_to_end_timing.csv` reports `coord_dist` and `qr_dist` of ~0.9998 at
   every n — the sine of the largest principal angle, so the run recovered
   nothing — while the function docstring says all three "reach the same
   subspace". Its timing columns are still valid (fixed step count, so
   wall-clock does not depend on convergence); its accuracy columns should not
   be quoted. The CSV's `denseQa_s` column is empty even at n=256, below the
   `dense_max_n=1024` default, so it was produced with arguments that are not
   recorded anywhere.
2. **The base trigger has a wide margin.** `base_needs_transition` fires at
   `|A| >= 1`, but driving a frame along a smooth path `exp(tW) X_0` the ad hoc
   coordinates round-trip at ~3e-15 out to `max|A| = 2.0` before the chart
   becomes singular. The threshold is conservative, which is the right way for
   a safety trigger to be wrong.

---

## Not a code defect: `np.linalg.qr` is not a retraction

Re-orthonormalizing an iterate with `X = np.linalg.qr(X + step)[0]` lands on
`St(n, k)` but fixes **no sign convention** on the `Q` factor, so the frame can
differ from the intended one by a reflection and hop between the two `O(k)`
cosets from step to step. Measured on a 300-step walk at sigma=0.02 in
`St(20, 4)`: **33–38 sign changes** of `det(center^T X)`, depending on seed.

This interacts badly with ad hoc charts specifically, because those have no
branch bit by design — `C0` ranges over all of `O(k)` and absorbs the coset, so
`ingest_frame_adhoc` assumes the frame stays in its center's coset and has no
way to detect a flip. It returns coordinates for a frame you did not mean, and
`recenter`/`maybe_recenter`, which rebuild the frame *from* coordinates, then
propagate the error until something raises `LinAlgError`.

Nothing in the repository does this — `StreamingPCAStiefelAtlas` advances with
`oja_cayley_woodbury`, a genuine retraction that cannot flip orientation because
`Cay` never leaves `SO`, and recenters from the frame via `chart_at(self.X)`
rather than through the coordinate round-trip. Recorded because it is an easy
trap to fall into when writing new code against this API, and because it cost
two wrong diagnoses before it was identified: the failures look like a chart
boundary problem and are not.

---

## Generalizable lessons

- **Never `np.isclose(x, 0)` on a dimensional quantity.** The default
  `atol=1e-8` is meaningless without a scale. Compare relative to the natural
  scale of the problem.
- **Test against the definition, not the derivation.** Entries 1 and 2 both
  agreed perfectly with the algebra they were transcribed from. Quadrature of
  the defining integral, or direct evaluation of the chart map, shares no
  algebra with the closed form and so can only agree by both being right.
- **A partially-correct expansion pins its own intended form.** In entry 1
  three of four terms were right, which is what made the fourth unambiguous
  rather than a matter of interpretation.
- **A score that mixes a dimensional term with a dimensionless one is not a
  score.** Entry 5 is the same failure as the `np.isclose` lesson above, one
  level up: AIC adds a parameter count to a squared residual, and only the
  residual has units, so the comparison is decided by the choice of unit. The
  check is cheap — rescale the input and see whether the ranking survives.
- **Dead code is untested code, and untested code is usually wrong.** Both
  entry 4 functions had been in the repository for months, had accurate
  docstrings, and did not work. Nothing called them, so nothing noticed. The
  cheapest guard is a property test written from the definition — "a transition
  moves coordinates, not points" — which does not require knowing the intended
  algebra.
- **Guard module-scope work behind `if __name__ == "__main__"`.** An experiment
  driver that runs on import cannot be imported for its helpers, and the
  failure mode is silent overwriting rather than an error.
- **A test of an identity has to satisfy the identity's hypotheses.** The first
  version of `test_base_cocycle_is_orthogonal` fed the cocycle two independent
  random frames and failed at 0.73. The cocycle is only defined on the *overlap*
  of two charts — it relates two coordinate representations of one point — and
  on two different points it returns the matrix of principal-angle cosines,
  which has no reason to be orthogonal. The code was right and the test was
  wrong, which is the more likely way round when a brand-new test fails on
  long-standing code.
- **Before blaming the boundary, check the step.** A random walk built from
  `qr(X + noise)` produced coordinate failures that looked exactly like a chart
  boundary being crossed, and two successive diagnoses of it were wrong. The
  actual cause was that the walk itself was leaving the coset the chart assumed.
  When a manifold algorithm misbehaves, verify that the thing generating the
  iterates is a legitimate motion on the manifold before instrumenting the
  algorithm.
- **A convergence flag that rescales the step is not a convergence flag.**
  `normalize=True` reads like a normalization detail and silently replaces a
  decaying Robbins–Monro schedule with a constant-angle step, converting the
  optimizer from convergent to merely bounded. Any harness that reports accuracy
  alongside timing should assert the accuracy, not print it — the shipped CSV
  recorded total non-convergence in a column nobody read.
