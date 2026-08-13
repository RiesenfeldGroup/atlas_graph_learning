"""Shared fixtures for the AtlasGeneral test suite.

The repo's modules import each other flat (`from manifold_utils import ...`),
so the repo root has to be on sys.path before `atlas_general` will import.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_general import AtlasGeneral  # noqa: E402
from manifold_utils import quad_fit_full  # noqa: E402
from mvee import mvee  # noqa: E402

N_POINTS = 600
N_CHARTS = 8
SEED = 0


def _build_sphere_atlas(identify_chart_from_brute=False):
    """Learn an atlas of the unit 2-sphere in R^3 the way the paper does.

    Same recipe as the Atlas-Learn cells of naive_randomized_atlas_on_klein.ipynb:
    k-medoids partition -> per-cluster MVEE domain -> per-cluster quadratic fit.
    The sphere is used because its charts are well-conditioned and its geometry
    is known, which keeps these tests about the atlas machinery rather than
    about fit quality.
    """
    from kmedoids import fasterpam
    from sklearn.metrics.pairwise import euclidean_distances

    rng = np.random.default_rng(SEED)
    V = rng.normal(size=(N_POINTS, 3))
    X = V / np.linalg.norm(V, axis=1, keepdims=True)

    # random_state is essential: fasterpam initializes its medoids randomly by
    # default, which changes the learned charts run to run and makes any test
    # about a specific chart flaky.
    labels = np.array(
        fasterpam(
            euclidean_distances(X, X),
            N_CHARTS,
            max_iter=int(1e6),
            random_state=SEED,
        ).labels
    )

    atlas = AtlasGeneral(2, 3, identify_chart_from_brute=identify_chart_from_brute)
    for label in range(N_CHARTS):
        X_oi = X[labels == label]
        A, b, c = mvee(X_oi)
        params = quad_fit_full(X_oi, 2)
        atlas.add_new_chart(
            params["mean"], params["L"], params["M"], params["h_mat"], A, b, c
        )
    atlas.X = X
    return atlas


@pytest.fixture(scope="session")
def sphere_atlas():
    """An 8-chart learned atlas of the unit 2-sphere."""
    return _build_sphere_atlas()


@pytest.fixture(scope="session")
def sphere_atlas_brute():
    """Same atlas, but selecting charts via the dense mesh.

    This is the configuration the dynamo/RNA-velocity experiments use
    (`identify_chart_from_brute=True`), and the only one in which
    `transition_map` actually hands a point to a different chart.
    """
    atlas = _build_sphere_atlas(identify_chart_from_brute=True)
    atlas.construct_dense_graph(delta=0.15, add_edges=False)
    return atlas


def sample_in_domain(atlas, chart, n, rng, scale=0.4):
    """Draw `n` chart coordinates lying inside `chart`'s MVEE domain."""
    boundary_fun = atlas.boundary_fun_dict[chart]
    out = []
    while len(out) < n:
        xi = scale * rng.normal(size=atlas.d)
        if boundary_fun(xi) < 0:
            out.append(xi)
    return out


def sample_exit_points(atlas, chart, n, rng, step=0.02, max_radius=3.0, eps=0.05):
    """Draw `n` chart coordinates just outside `chart`'s MVEE domain.

    Walks outward from an interior point along random directions until
    `boundary_fun` turns non-negative, then takes one more step. This is the
    state in which `forward_euler_iter` actually calls `transition_map`:
    the iterate has left the domain by roughly one integration step.

    Transition tests must use these rather than in-domain points --
    `transition_map` presumes the current chart has already been disqualified,
    so handing it a point sitting comfortably inside its own domain asks it to
    do something it was never meant to do.

    The walk starts from `find_interior_grid_seed`, not from the chart origin.
    The origin is outside its own domain for most charts here, and starting
    there ends the walk at radius zero and returns a point next to the origin
    that is not an exit point at all -- silently turning every transition test
    into a test of near-origin behaviour.

    The first point at or past the crossing is returned, rather than one step
    beyond it. The boundary function is a quartic along a ray and need not stay
    positive once it turns, so stepping further can land back inside; only the
    crossing point itself is guaranteed to satisfy `boundary_fun >= 0`.
    """
    boundary_fun = atlas.boundary_fun_dict[chart]
    base = eps * atlas.find_interior_grid_seed(chart, eps)
    assert boundary_fun(base) < 0, f"chart {chart}: interior seed is not interior"
    out = []
    while len(out) < n:
        direction = rng.normal(size=atlas.d)
        direction /= np.linalg.norm(direction)
        radius = 0.0
        while radius < max_radius and boundary_fun(base + radius * direction) < 0:
            radius += step
        if radius < max_radius:
            out.append(base + radius * direction)
    return out
