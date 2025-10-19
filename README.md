# Atlas-based Manifold Representations for Interpretable Riemannian Machine Learning

This repository accompanies the AISTATS 2026 submission "Atlas-based Manifold Representations for Interpretable Riemannian Machine Learning". In addition to containing code necessary to replicate experiments, the `AtlasGeneral` class in `atlas_general.py` is provided for manifold learning and supporting differential-geometric primitives for Riemannian optimization. All experiments in the paper are performed in Python; the packages necessary to rerun these experiments, and to utilize the AtlasGeneral class, are given in `requirements.txt`.

## Rerunning experiments from the paper

Here, we outline steps necessary to recapitulate our experimental results. These are broken up by the application space of interest, rather than by methodology. All commands are run in the parent directory.

Before proceeding, run following command `mkdir data`.

### Grassmann experiments
All Grassmann experimental results and graphics are generated in the following two steps:

1. `python3 grassmann_experiments_data.py`
2. `python3 grassmann_graphic.py`

### Klein bottle experiments
First, synthetic data needs to be generated from the $k_0$ representation of the Klein bottle:

1. `python3 generate_klein_data.py`; generates data on the Klein bottle from an evenly-space grid in polar coordinates.
2. `python3 klein_classification_razor_big.py`; generates convex and concave patches for purposes of classification.

Afterwards, an `atlas` instance with preselected chart centers is generated in the notebook `generate_8x8_charts.ipynb`. Using this object, the Riemannian principal boundary (RPB) experiment can be rerun in the notebook `carlsson_rpb_experiment.ipynb`. Figure 3 from the paper is generated using data generated from this notebook by running `klein_graphic_aistats.ipynb`.

Second, we generate an `atlas` representation of the Klein bottle that is learned in an unsupervised fashion. This is done in the notebook `naive_randomized_atlas_on_klein.ipynb`. Once this is done, we are able to run the following scripts to complete the remaining Klein bottle experiments presented in the paper:

1. `run_dist_experiments.py`
2. `run_rpb_comparison.py`
3. `make_data_for_bottleneck_heatmap.py`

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
2. Run the notebook `dynamo_ode_comparison_graphics.ipynb` to integrate the Dynamo ODE in both ambient space and within the `atlas` representation. Figure 5 from the paper is shown in this notebook.
3. Run `dynamo_flow_graphic.py` to generate Figure 11 in the Supplementary Materials.
