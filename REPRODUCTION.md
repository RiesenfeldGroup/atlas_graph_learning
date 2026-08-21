# Reproduction status

What actually reruns, on this machine, after the corrections recorded in
`CORRECTIONS.md`. Checked 2026-08-13 against branch
`fix/boundary-fun-constant-term`.

The short answer: **everything that touches the corrected code runs, and the
Klein pipeline is not blocked on missing data.** What cannot be rerun here is
blocked by absent Python packages or by memory, and none of it is blocked by a
change we made.

Environment: a Python 3.12 virtualenv built from `requirements.txt`, as set up
in the README. Run scripts from the repository root with `PYTHONPATH` set to
it, or the local modules will not import.

---

## The data was never missing

Earlier notes in this repository said the Klein experiments were blocked because
`data/klein_synthetic` was absent. That was a directory-name confusion, not
missing data:

- `python3 generate_klein_data.py` rebuilds the point cloud from seed 600 in
  about two seconds. The archived copy in `data/klein` is the same data under a
  different directory name — the angles are bit-identical and the 9-vectors
  agree to 1.8e-15, which is BLAS noise.
- The 64 chart fits (`8_h_mat_*`, `8_L_*`, `8_M_*`) come from the computational
  cells of `generate_8x8_charts.ipynb` — load the samples, threshold at
  `rad = 1.2` per chart center, `quad_fit_full(Vecs_in, 2)`. Seconds.
- `python3 klein_classification_razor_big.py` regenerates the razor patches.

With those three steps `klein_atlas` instantiates and the RPB experiment runs.

## Reran successfully

| Step | Time | Note |
|---|---|---|
| `generate_klein_data.py` | 2s | reproduces `data/klein` to 1.8e-15 |
| chart fits from `generate_8x8_charts.ipynb` | seconds | 64 charts, 317-355 points each |
| `klein_classification_razor_big.py` | 1s | |
| `klein_atlas(...)` construction | 272s | mesh 26904 nodes; `eps = 0.6` connects on the first try |
| `carlsson_rpb_experiment.ipynb` (2000 iters) | 8h05m | 15 chart transitions; see below |
| `carlsson_dist_experiment_naive.py` | 46 min + 145s graph | dense graph 23325 nodes, 6157783 edges |
| `grassmann_experiments_data.py` | minutes | 138 arrays, 3 configs x 2 powers |
| `grassmann_graphic.py` | seconds | figure reproduces the published ordering |
| `pytest tests/` | 100s | 90 passed |

The Grassmann figure is unaffected by any of the corrections — `atlas_grassmann`
shares no code with the corrected functions — and it reproduces, which is the
control that says the environment itself is sound.

**Update 2026-08-17.** `grassmann_data/` was regenerated on this machine while
writing the tutorial notebooks: `grassmann_experiments_data.py` ran its whole
battery at module scope, so importing it for `GiFEE_experiment` reran
everything. It is now behind an `if __name__ == "__main__"` guard
(`CORRECTIONS.md`). Checked at the time: 15 of the 23 saved arrays per
configuration — every iterate, distance, chart log and sample — are
bit-identical across runs. The 8 that differ are the wall-clock timing arrays,
which are the x-axis of the published figure. If that figure is to be redrawn
from the stored data, note that its timings are now this workstation's rather
than whatever machine produced the 2026-08-13 run. `pytest tests/` is 260
passing as of the same date, up from 90: +28 for the Grassmann transitions, +8
for `get_model_aic`, and +134 for `atlas_stiefel.py`, which had no pytest
coverage and is still untracked in git.

Note for anyone rerunning the Stiefel material: `end_to_end_timing.csv` and the
two `oja_retraction_timing_*.csv` files at the repository root are outputs of
`atlas_stiefel.py`'s harnesses, dated 2026-06-01, and were produced with
arguments that are not recorded — `end_to_end_timing.csv` has an empty
`denseQa_s` column even at n=256, below the function's own `dense_max_n=1024`
default, so it cannot have been run with the defaults. Its accuracy columns
record a run that did not converge; see `CORRECTIONS.md`.

## Cannot be rerun here, and why

None of these is caused by a change to the code.

**Missing packages in the venv.** `dynamo` (so the whole hematopoiesis family:
`naive_dynamo_atlas.ipynb`, `dynamo_atlas_forward_euler.ipynb`,
`dynamo_ode_comparison_graphics.ipynb`, `dynamo_flow_graphic.py`,
`dynamo_ablation_violins.py`), `ripser` and `persim` (the two persistence
diagrams, `klein_h1_ideal.ipynb` and `klein_h1_atlas.ipynb`, and
`hmp_cycle_dissection.ipynb`), `umap` (`make_data_for_bottleneck_heatmap.py` and
`rpb_comparison/rpb_comparison_umap_svc.py`, hence `run_rpb_comparison.py`), and
`pandas` (`aggregate_distortions_ablation.py`). Installing these was left alone
deliberately: resolving those dependency trees can upgrade numpy and scipy
underneath an environment that currently works.

**Memory.** The PCA, Isomap and t-SNE arms of `run_dist_experiments.py` operate
on the full 1000000-point Carlsson sample. This is the 600 GB cluster note in
the README, not a regression. The atlas arm of the same experiment does run —
it is the 46-minute row above.

**No LaTeX.** `make_klein_grid_small.py`, `boundaries_comparison_polar.py`,
`aggregate_distortions_ablation.py` and anything else setting
`text.usetex = True` will fail at `savefig`. `grassmann_graphic.py` does not set
it, which is why it works.

## Two gaps found while checking, unrelated to the corrections

- **`bottleneck_dist_heatmap.py` does not exist.** The README names it as the
  script that draws Figure 7C of the supplement. Nothing in the repository
  provides it.
- **`carlsson_dist_experiment_naive.py` can never hit its own cache.** It reads
  `data/atlas_dist/distances.npy` inside the `try`, but writes
  `data/atlas_dist_naive/distances.npy`. The `FileNotFoundError` branch
  therefore fires every time and the experiment recomputes from scratch — about
  50 minutes — even when a previous result is sitting on disk.

## Cost of the RPB rerun

2000 iterations took 8h05m. The per-iteration cost is not steady — it ran
between about 6 and 60 seconds, rising while the flows crossed into new charts
and falling back once they settled, so a rate read off the first few hundred
iterations will mislead in either direction. Nearly all of it is
`logarithm_through_graph` doing Dijkstra over the 26904-node mesh once per
positive or negative point within `dist_max`; `shortest_path_cached` amortizes
this only while the flows stay put.

`construct_mesh_graph` itself is O(N^2) with the inner loop in Python
(`yao_utils.py:923`). At `delta = 0.1` that is 26904 points and about four
minutes. It would not survive a finer mesh, and a radius-neighbours query would
replace the whole double loop if that is ever needed.
