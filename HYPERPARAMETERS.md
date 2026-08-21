# Undocumented hyperparameter choices

Every numeric constant below is currently set without a recorded justification.
This file is an inventory, not a set of recommendations: the values may well all
be right, but at present nothing in the repository says *why* they are what they
are, so nobody (including a reviewer) can tell a considered choice from an
inherited default.

Compiled 2026-08-13, against `fix/boundary-fun-constant-term` (`2bbb40f`).

Two things worth flagging before the list.

**The one that already caused a bug.** `sample_uniformly_from_chart_by_ind` used
to seed its flood fill at the chart origin. That was never a documented
assumption, just an implicit one, and when `construct_boundary_fun` was
corrected the assumption silently became false for five of eight charts on the
sphere fixture, collapsing them to one-point meshes. It failed silently because
nothing recorded that "the origin is interior" was load-bearing. Several entries
below are of the same kind.

**Grid spacings are not free parameters in the way seeds are.** `delta` sets a
discretization; halving it costs time and buys resolution, and the tradeoff is
legible. A seed like `493` is different: it is unfalsifiable as written, and the
only question is whether results are stable across seeds. The two need different
kinds of answer, so they are separated below.

---

## Tier 1 — affects reported scientific results

These feed numbers that appear in figures or tables. An unexamined value here is
a threat to a claim.

| Value | Location | Controls | What is unrecorded |
|---|---|---|---|
| `delta=1.0` | `dynamo_ablation_violins.py:42`, `dynamo_atlas_forward_euler.ipynb`, `dynamo_ode_comparison_graphics.ipynb`, `hmp_cycle_dissection.ipynb` | Mesh spacing for `construct_dense_graph`, i.e. the resolution of the point set that `identify_chart_from_nearest_brute_point` searches | Why 1.0, in what ambient units, and how the RNA-velocity trajectories move as it varies. 1.0 is 10x the function's own default (0.1). Since the mesh *is* the chart-selection rule in this configuration, this silently sets the spatial accuracy of every transition. |
| ~~`construct_dense_graph(delta=0.1, eps=1.0)`~~ | `atlas_general.py:681` | Defaults for mesh spacing and max graph edge length | **Measured 2026-08-17**, on the bunny (1889 points, d=2 in R^3, 24 charts, `delta=0.004`, 60 pairs vs an 8-NN reference). The ratio sets the *bias*, not just connectivity. At `eps = 10 * delta` the graph has 782267 edges and reads geodesics **10% short** (median ratio 0.8961) because edges leap across folds; at `5 * delta`, 0.9325; at `3 * delta`, 0.9581; at `2 * delta`, 0.9855. Correlation meanwhile stays in 0.983-0.992 across the whole sweep, so it cannot detect the problem — the median ratio is the diagnostic. Stable across chart counts 10 and 24 and two k-medoids seeds. The default is in the short-cutting regime, and any distortion figure needs `eps/delta` quoted with it. See `tutorials/02_learned_atlas_from_point_clouds.ipynb` §A5b and `CORRECTIONS.md`. **Still open:** whether the ~0.83 factor on Klein is the same artifact — `carlsson_dist_experiment_naive.py` runs at the default ratio and has not been rerun at a tighter one. |
| `ka.construct_dense_graph()` (defaults) | `carlsson_dist_experiment_naive.py:25` | Metric-preservation experiment on the Klein bottle | Whether the defaults were chosen for this experiment or simply inherited. This is the mesh underlying the reported distance-distortion numbers. |
| `n_pairs = 100` | `carlsson_dist_experiment_naive.py:31` | Number of point pairs whose geodesic distance is compared | Whether 100 pairs is enough to resolve the distortion distribution, and what the sampling error on the reported statistic is. |
| `rad = 1.2` | `yao_utils.py:348` (`rad_dict`), `make_klein_grid_small.py:30` | Radius of every `klein_atlas` chart domain — all charts, hardcoded, no per-chart adaptation | Why 1.2, and what happens at 1.0 or 1.5. This is the single parameter setting chart overlap for the whole Klein/RPB pipeline. Note the contrast with `AtlasGeneral`, where domains are fitted per chart by MVEE. |
| `n_flags = 8` | `yao_utils.py:18` | Number of chart centers per angular coordinate (so 64 charts) | **Partially documented** — the comment explains what the tiling *is*, but not why 8. Included because the count interacts directly with `rad = 1.2` to determine overlap. |
| ~~`k = 8`, `k = 64`~~ | `naive_dynamo_atlas.ipynb` | Number of k-medoids clusters, i.e. number of charts | **Documented 2026-08-13.** README now has a "Choosing the number of charts" section: sweep $k$ and read metric distortion against it, taking the point past which it stops improving, holding `delta` fixed across the sweep. `get_model_aic` is noted as the cheaper likelihood-based alternative. The specific values 8 and 64 still have no recorded sweep behind them — the *method* is documented, this instance is not. |
| `n_neighbors = 30` ("we default to k = 30") | `naive_dynamo_atlas.ipynb` | kNN graph for the dynamo preprocessing | The notebook says it "can be varied" but records no sensitivity check. |
| ~~`perplexity=5.0`, `n_neighbors=5`~~ | `make_data_for_bottleneck_heatmap.py` | t-SNE and UMAP settings in the dimension-reduction comparison | **Disclosed 2026-08-13** rather than tuned, per an explicit decision. The module docstring and inline comments now state that these are untuned and below the library defaults (30 and 15), and that the comparison should be read as "these baselines at these settings". Revisit if a reviewer presses. |
| ~~`n_components=2`~~ | `make_data_for_bottleneck_heatmap.py` | Target dimension for PCA/t-SNE/Isomap/LLE/UMAP | **Disclosed 2026-08-13.** Documented as a deliberate constraint: the Klein bottle does not embed in R^2, so no method can succeed at two components, and the comparison shows what these methods do when asked for an embedding dimension equal to the intrinsic dimension. |
| ~~`n_pts = 20000` (from `1e6`)~~ | `make_data_for_bottleneck_heatmap.py` | Subsample size for the slower embedders | **Disclosed 2026-08-13** as unmeasured. The effect of 2% subsampling on the reported distances is still not known. |
| `stepsize = 1` | `dynamo_atlas_forward_euler.ipynb` | Forward-Euler step | No convergence check recorded. Forward Euler is first-order, so the discretization error is O(h) and h = 1 is large; `tests/test_forward_euler.py` now verifies the order but not that this particular step is small enough for the dynamo vector field. |

## Tier 2 — random seeds, fixed but unexamined

Each is reproducible, which is good. None is accompanied by evidence that the
result is *stable* across seeds, which is the property that actually matters.

| Seed | Location | Governs |
|---|---|---|
| `493` | `carlsson_dist_experiment_naive.py:28` | Which 200 points form the 100 distance pairs |
| `493` | `make_data_for_bottleneck_heatmap.py:39,61` | Subsample for t-SNE/UMAP/Isomap/LLE |
| `493` | `grass_utils.py:105` | Grassmann experiment sampling |
| `600` | `generate_klein_data.py:17` | Synthetic Klein bottle sample |
| `482` | `grass_utils.py:4` | `random_sample_grass_as_stiefel` default |
| `108` | `klein_classification_razor_big.py:20` | Train/test data generation for the classification experiment |
| ~~*(none)*~~ → `42` | `fasterpam(...)` in `naive_randomized_atlas_on_klein.ipynb` (cell 8), `naive_dynamo_atlas.ipynb` (cells 6 and 9), `naive_randomized_atlas_on_klein_plots.py:80` | **Fixed 2026-08-13**: all four call sites now pass `random_state=RANDOM_STATE` with `RANDOM_STATE = 42`. Correcting the original entry, which overstated the problem: `kmedoids` falls back to NumPy's global RNG when `random_state` is omitted, verified empirically, so `np.random.seed(386)` in dynamo cell 6 *was* seeding that call. The real defects were (a) the Klein notebook, which had no seed anywhere and was genuinely unreproducible, and (b) dynamo cell 9, which inherited whatever RNG state cell 6 left behind and so was reproducible only under exact in-order execution. Passing `random_state` explicitly removes both dependencies. |

## Tier 3 — solver and optimizer settings

| Value | Location | Note |
|---|---|---|
| `max_iter = int(1e8)` | `naive_randomized_atlas_on_klein.ipynb`, `naive_dynamo_atlas.ipynb` | Effectively "run to convergence". Harmless, but worth stating as intent rather than as a number. |
| `n_iters=1000, eps=1e-8, alpha=0.1` | `yao_utils.py:156` (`find_closest_theta_phi`) | Gradient-descent budget, tolerance and fixed step for the nearest-point projection onto the Klein bottle. Fixed step with no line search; no record of whether 1000 iterations suffices or whether it converges for all inputs. |
| `dist=1.0` | `yao_utils.py:277` (`klein_atlas.__init__`) | Kernel bandwidth / neighbourhood radius for the RPB flow. Appears alongside `dist_max=1.0` in `evaluate_pos_flow_spectrum` (`:478`), `evaluate_neg_flow_spectrum` (`:521`), `get_points_for_spectrum` (`:1459`) — four separate defaults of 1.0 that may or may not be intended as the same quantity. |
| `construct_mesh_graph(delta=0.1, eps=0.1)` | `yao_utils.py:863` | Note `eps == delta` here, whereas `AtlasGeneral.construct_dense_graph` uses `eps = 10 * delta`. One of the two is probably wrong; at minimum the discrepancy is unexplained. |
| `lr=2.0, t0=50.0` | `atlas_stiefel.py:519,561,594` | Oja step-size schedule `lr / (t + t0)`. No derivation or tuning record. **Measured 2026-08-17**, see `tutorials/03_stiefel_atlas.ipynb` §8: these defaults are overridden by `normalize=True`, which replaces the schedule with `tau = lr / \|G\|` — a *fixed angular step that never decays*, so `lr` sets an accuracy floor instead of a convergence rate. The floor is U-shaped in `lr` (too large: jitter; too small: transient unfinished within the step budget), with the optimum near `lr = 0.01` at n=256, k=5, b=1, T=4000. `end_to_end_timing()` passes `normalize=True`, which is why the committed `end_to_end_timing.csv` records subspace distances of ~0.9998 — i.e. non-convergence — while its docstring claims all three optimizers "reach the same subspace". The timing columns of that CSV are unaffected; the accuracy columns should not be quoted. |
| `gamma=0.1` | `atlas_grassmann.py:649` | Step size |
| `cap=1e4, trans=5` | `atlas_grassmann.py:731` | Unclear semantics from the signature alone; undocumented |
| `sig=0.1` | `atlas_grassmann.py:801` | Scale for random Stiefel matrix generation |
| `max_shell=2` | `atlas_general.py:462` (`find_interior_grid_seed`) | **Mine, added 2026-08-13.** Search half-width when the snapped minimizer lands outside. Documented in the docstring, listed here for completeness. Untested above d=2. |

## Tier 4 — presentation only

Listed so they are not mistaken for model parameters during a future audit.

- `delta = 0.18`, `n_ks_mid = 2` (`dynamo_ablation_violins.py:21-22`) — horizontal
  offset and centering index for violin placement. The name collides with the
  mesh-spacing `delta` on line 42 of the same file, which is worth renaming.
- `fs_ticks = 12`, `fs_label = 14`, `fs_title = 16`, `dpi=300`
  (`dynamo_ablation_violins.py:95-97,121`) — font sizes and output resolution.
- `n_hsc = 309` (`dynamo_ablation_violins.py:27`) — count of hematopoietic stem
  cells. Data-determined rather than chosen, but hardcoded rather than derived
  from the loaded array, so it will silently disagree if the dataset changes.

---

## Suggested order of attack

1. ~~**Seed `fasterpam` in both notebooks.**~~ **Done 2026-08-13** — all four call
   sites pass `random_state=42`.
2. ~~**Justify or vary `k` (chart count).**~~ **Method documented 2026-08-13** —
   the README now describes selecting $k$ from a metric-distortion sweep. Still
   outstanding: actually running that sweep for the published `k = 8` and
   `k = 64`, and recording the curve.
3. **Sensitivity sweep on `delta=1.0`** for the dynamo experiments, since the
   mesh is the chart-selection rule there and 1.0 is 10x the default. *This is
   now the highest-priority open item.*
4. ~~**Check whether the t-SNE/UMAP baselines were tuned.**~~ **Disclosed
   2026-08-13** by explicit decision rather than tuned. Revisit only if pressed.
5. **Reconcile `eps` vs `delta`** between `construct_dense_graph` (10x) and
   `construct_mesh_graph` (1x), and assert the connectivity invariant rather
   than leaving it implicit.
6. The rest can be handled by adding a sentence to each docstring.

## Related, not a hyperparameter

`yao_utils.construct_boundary_fun` (`:564`) had a factor-of-2 error in its cross
term: it computed `Hth2 = 2*Hth` and then `2*np.dot(Hth2, q)`, giving `4*(H h).q`
where expanding `||x - center||^2 - rad^2` requires `2*(H h).q`. **Fixed
2026-08-13**, with `tests/test_boundary_fun.py`. It changes published Klein/RPB
results, and a correction to the paper is to be submitted. The magnitude on the
real fits has since been measured — the corrected chart domains hold 6.1% fewer
mesh points — and `data/klein_synthetic` turned out not to be missing at all,
only misnamed. Note the interaction with `rad = 1.2` above: the boundary
function and the radius jointly set chart overlap, so the sensitivity question
for `rad` should be asked against the corrected boundary, not the published one.

That entry and the other post-submission mathematical corrections now live in
**`CORRECTIONS.md`**, which is the file to revisit when preparing the correction.
This file stays limited to undocumented parameter choices.
