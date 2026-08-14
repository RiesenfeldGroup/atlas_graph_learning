# Atlas-based Manifold Representations for Interpretable Riemannian Machine Learning

This repository accompanies the AISTATS 2026 submission "Atlas-based Manifold Representations for Interpretable Riemannian Machine Learning". In addition to containing code necessary to replicate experiments, the `AtlasGeneral` class in `atlas_general.py` is provided for manifold learning and supporting differential-geometric primitives for Riemannian optimization. All experiments in the paper are performed in Python; the packages necessary to rerun these experiments, and to utilize the AtlasGeneral class, are given in `requirements.txt`.

## Environment

`requirements.txt` is the complete environment: a single install covers every experiment family, including the hematopoiesis experiments (`dynamo`), the persistence diagrams (`ripser`, `persim`), the bottleneck heatmap and RPB comparison (`umap`), and the distortion ablation (`pandas`). There is no need for separate environments per experiment family.

```
virtualenv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/          # 90 passed
```

Run scripts from the repository root with `PYTHONPATH` set to it, or the local modules will not import.

Three things are worth knowing before changing any of this:

- **`setuptools` is pinned below 81 on purpose.** `dynamo` imports `pkg_resources`, which setuptools removed in v81. With a newer setuptools every dynamo experiment fails at import with a `ModuleNotFoundError` that does not mention setuptools, which makes it a slow thing to diagnose.
- **`virtualenv`, not `python3 -m venv`.** Some systems ship python3 without `ensurepip`, where `python3 -m venv` fails outright. `virtualenv` works there and produces an equivalent environment.
- **LaTeX is a system dependency, not a Python one.** The scripts that set `text.usetex = True` — `make_klein_grid_small.py`, `boundaries_comparison_polar.py`, `klein_graphic_utils.py`, `aggregate_distortions_ablation.py` — need a LaTeX installation providing `type1cm`, plus `dvipng`, on `PATH`. A minimal TeX Live install will not include `type1cm`; add it with `tlmgr install type1cm`.

`numpy`, `scipy`, `scikit-learn` and `scs` are the numerically load-bearing pins — `mvee.py` solves the minimum-volume enclosing ellipsoid with `solver="SCS"`, so chart geometry depends on it. Change them only with a before/after comparison of the chart fits.

## Choosing the number of charts

The number of charts $k$ is the main model-complexity parameter of an atlas, and it is the one choice a new user has to make that has no safe default. Too few charts and each chart's quadratic is asked to cover more of the manifold than a quadratic can; too many and each is fit from too few points, and the discrepancy between overlapping charts grows.

**In practice, choose $k$ by looking at metric distortion as a function of the number of charts, and taking the point past which it stops improving.** The atlas is a good representation of the manifold exactly insofar as it preserves distances, so distortion is the quantity that matters, and it responds to $k$ in an interpretable way rather than monotonically. This is the criterion used in the paper.

To measure it, compare geodesic distances computed through the atlas against reference distances on a kNN graph built from the same sample:

```python
atlas.construct_dense_graph(delta=...)          # mesh the charts and connect them
xi_0, chart_0 = atlas.ingest_ambient_point(x_0)
xi_1, chart_1 = atlas.ingest_ambient_point(x_1)
_, _, _, dist_atlas = atlas.approximate_shortest_path(xi_0, chart_0, xi_1, chart_1)
```

and regress `dist_atlas` against the reference distance over a sample of point pairs. `carlsson_dist_experiment_naive.py` is a worked example of this on the Klein bottle, and `run_dist_experiments.py` runs it alongside the dimension-reduction baselines. Sweeping $k$ and repeating the measurement gives the curve to read.

Two supporting notes:

- `AtlasGeneral.get_model_aic()` scores a fitted atlas by AIC, using the per-point log-probabilities cached during fitting and the parameter count from `get_num_params_aic()`. It is a cheaper, likelihood-based alternative that does not require a reference metric, but it scores the *fit*, not the preservation of distances, so prefer the distortion curve where a reference graph is available.
- Chart count interacts with mesh spacing. `delta` in `construct_dense_graph` should be held fixed across a sweep over $k$, or the curve will confound the two.

## Rerunning experiments from the paper

Here, we outline steps necessary to recapitulate our experimental results. These are broken up by the application space of interest, rather than by methodology. All commands are run in the parent directory.

Every call to `fasterpam` in this repository passes `random_state=42`, so the learned atlases — and every figure derived from them — are reproducible. Note that `kmedoids` falls back to NumPy's global RNG when `random_state` is omitted, so an unseeded call is reproducible only under exact in-order execution of a notebook; passing it explicitly removes that dependence.

Before proceeding, run following command `mkdir data`.

### Grassmann experiments
All Grassmann experimental results and graphics are generated in the following two steps:

1. `python3 grassmann_experiments_data.py`
2. `python3 grassmann_graphic.py`

### Klein bottle experiments
First, synthetic data needs to be generated from the $k_0$ representation of the Klein bottle:

1. `python3 generate_klein_data.py`; generates data on the Klein bottle from an evenly-space grid in polar coordinates.
2. `python3 klein_classification_razor_big.py`; generates convex and concave patches for purposes of classification.

Afterwards, an `atlas` instance with preselected chart centers is generated in the notebook `generate_8x8_charts.ipynb`. Using this object, the Riemannian principal boundary (RPB) experiment can be rerun in the notebook `carlsson_rpb_experiment.ipynb`. Figure 3 from the paper is generated using data generated from this notebook by running `klein_graphic_aistats.ipynb`. Additionally, Figure 1 from the paper (which is a schematic) is generated by `make_klein_grid_small.py`.

Second, we generate an `atlas` representation of the Klein bottle that is learned in an unsupervised fashion. This is done in the notebook `naive_randomized_atlas_on_klein.ipynb`. Once this is done, we are able to run the following scripts to complete the remaining Klein bottle experiments presented in the paper:

1. `sample_from_klein_for_dist_exp.py`
2. `run_dist_experiments.py`; note that our settings for t-SNE took 600G to run on a computer cluster, so consider downselecting points.
3. `run_rpb_comparison.py`
4. `make_data_for_bottleneck_heatmap.py`

The results of these are visualized by running the following scripts:

1. `dist_experiment_graphic_main.py`; Figure 3 from the paper
2. `dist_experiment_graphic_euc.py`; Figure 8 in the Supplementary Materials
3. `dist_experiment_graphic_high_dim.py`; Figure 8 in the Supplementary Materials
4. `boundaries_comparison_polar.py`; Figure 9 from the Supplementary Materials
5. `bottleneck_dist_heatmap.py`; Figure 7C from the Supplementary Materials

The two persistence diagrams in Figures 7A, 7B from the Supplementary Materials are drawn in the notebooks `klein_h1_ideal.ipynb` and `klein_h1_atlas.ipynb`, respectively.

### Dynamo hematopoiesis experiments
The vector field integration experiments on the Dynamo hematopoiesis data are completed in the following steps:

1. Run the notebook `naive_dynamo_atlas.ipynb` to create an unsupervised `atlas` instance for the Dynamo hematopoiesis data in an unsupervised fashion. The panes of Figure 10 from the Supplementary Materials are shown here.
2. Run the notebooks `dynamo_atlas_forward_euler.ipynb` to integrate the Dynamo ODE im both the ambient space and within the `atlas` representation.
3. Run the notebook `dynamo_ode_comparison_graphics.ipynb`. Figure 5 from the paper is shown in this notebook.
4. Run `dynamo_flow_graphic.py` to generate Figure 11 in the Supplementary Materials.
