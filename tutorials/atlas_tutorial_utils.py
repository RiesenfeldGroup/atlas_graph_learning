"""Helpers shared by the Atlas tutorial notebooks.

Two things live here.

**Atlas-Learn as a function.** The learning procedure in the paper -- partition
the sample with k-medoids, fit an MVEE domain and a quadratic chart to each
cell, assemble an ``AtlasGeneral`` -- exists in the repository only as cells
8, 10 and 12 of ``naive_randomized_atlas_on_klein.ipynb``, duplicated in
``naive_dynamo_atlas.ipynb``. :func:`learn_atlas` is those cells, unchanged in
substance, behind one call. The notebooks show the loop before calling it, so
nothing is hidden; having it as a function is what lets the notebooks sweep the
chart count without copying twenty lines each time.

**Dataset loading and the distortion measurement.** The Stanford bunny
downloader, the kNN reference metric, and the geodesic comparison the README
prescribes for choosing the number of charts.

Nothing here is imported by the experiments that produce the paper's figures.

Run notebooks from the repository root, or with the repository root on
``sys.path`` -- the modules import each other flat.
"""

import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from atlas_general import AtlasGeneral  # noqa: E402
from manifold_utils import quad_fit_full  # noqa: E402
from mvee import mvee  # noqa: E402

BUNNY_URL = "http://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"


# ---------------------------------------------------------------------------
# Atlas-Learn
# ---------------------------------------------------------------------------


def learn_atlas(
    X,
    d,
    n_charts,
    dist_mat=None,
    random_state=42,
    min_points=None,
    identify_chart_from_brute=False,
    linear_to_ambient=False,
    verbose=True,
):
    """Learn an atlas of a d-manifold from a point cloud.

    The procedure of the paper: partition the sample into ``n_charts`` cells
    with k-medoids, then per cell fit a minimum-volume enclosing ellipsoid as
    the chart domain and a degree-2 Taylor chart by least squares.

    Parameters
    ----------
    X : ndarray, shape (n_points, D)
            Point cloud in ambient space.
    d : int
            Intrinsic dimension of the manifold. This is an assumption about
            the data, not something the routine estimates; see
            ``naive_dynamo_atlas.ipynb`` for the multiscale-SVD reading used to
            choose it there.
    n_charts : int
            Number of charts. The main model-complexity parameter, with no
            safe default -- see :func:`metric_distortion` and the "Choosing the
            number of charts" section of the repository README.
    dist_mat : ndarray, shape (n_points, n_points), optional
            Dense distance matrix passed to k-medoids. Defaults to ambient
            Euclidean distance. Pass :func:`knn_geodesic_matrix` output to
            partition by approximate geodesic distance instead, which is what
            the hematopoiesis experiment does and which gives cells that follow
            the manifold rather than cutting across it.
    random_state : int, default 42
            Seed for ``fasterpam``. Not optional in practice: ``kmedoids``
            falls back to NumPy's global RNG when this is omitted, so the
            learned atlas -- and every number downstream of it -- changes from
            run to run.
    min_points : int, optional
            Cells with fewer points than this are skipped rather than fitted.
            Defaults to the number of coefficients a degree-2 fit in d
            variables needs, ``1 + d + d(d+1)/2``, below which ``quad_fit_full``
            is solving an underdetermined system.
    identify_chart_from_brute : bool, default False
            Passed to ``AtlasGeneral``. Selects charts by nearest mesh point
            rather than by fit residual; requires ``construct_dense_graph`` to
            have been called before the atlas is used. This is the setting the
            RNA-velocity experiments use.
    linear_to_ambient : bool, default False
            Passed to ``AtlasGeneral``. Drops the quadratic term when leaving a
            chart, so the map back to the ambient space is
            ``phi(xi) = x_0 + L xi`` and the chart *is* its tangent plane. The
            quadratic coefficients are still fitted and still fix the frame;
            they are simply not used to leave it. The paper's RNA-velocity
            experiments run this way, and Part B follows them: a degree-2 fit in
            ``d`` variables costs ``1 + d + d(d+1)/2`` coefficients per normal
            direction, which a chart cell of a few hundred points can estimate
            but only noisily. Because the flag is set at construction it is
            already in force when ``construct_dense_graph`` runs, which matters
            -- the mesh is sampled *through* the chart map, so this decides what
            the mesh is made of, and with ``identify_chart_from_brute=True`` the
            mesh is also the chart-selection rule.
    verbose : bool, default True
            Report skipped cells.

    Returns
    -------
    atlas : AtlasGeneral
            The learned atlas, with ``X`` attached (``get_model_aic`` needs it).
    labels : ndarray, shape (n_points,)
            k-medoids cell assignment. ``-1`` for points in skipped cells.

    Notes
    -----
    ``fasterpam`` needs a dense n x n distance matrix, so memory grows as the
    square of the sample size; a few thousand points is the comfortable ceiling
    on a workstation. ``AtlasGeneral.construct_dense_graph`` is a Python double
    loop over mesh points and is the tighter constraint in practice.
    """
    from kmedoids import fasterpam
    from sklearn.metrics.pairwise import euclidean_distances

    X = np.asarray(X, dtype=float)
    n_points, D = X.shape
    if min_points is None:
        min_points = 1 + d + (d * (d + 1)) // 2

    if dist_mat is None:
        dist_mat = euclidean_distances(X, X)

    pam = fasterpam(dist_mat, n_charts, max_iter=int(1e8), random_state=random_state)
    labels = np.asarray(pam.labels)

    atlas = AtlasGeneral(
        d,
        D,
        identify_chart_from_brute=identify_chart_from_brute,
        linear_to_ambient=linear_to_ambient,
    )
    kept = np.full(n_points, -1)
    for label in range(n_charts):
        in_cell = labels == label
        n_in_cell = int(in_cell.sum())
        if n_in_cell < min_points:
            if verbose:
                print(
                    f"  skipping cell {label}: {n_in_cell} points, "
                    f"fewer than the {min_points} a degree-2 fit in "
                    f"{d} variables needs"
                )
            continue
        X_cell = X[in_cell]
        A, b, c = mvee(X_cell)
        params = quad_fit_full(X_cell, d)
        atlas.add_new_chart(
            params["mean"], params["L"], params["M"], params["h_mat"], A, b, c
        )
        kept[in_cell] = label

    atlas.X = X
    return atlas, kept


# ---------------------------------------------------------------------------
# Reference metric and distortion
# ---------------------------------------------------------------------------


def knn_geodesic_matrix(X, n_neighbors=8, verbose=True):
    """Dense all-pairs shortest-path distance on a symmetrized kNN graph.

    The standard stand-in for the true geodesic metric of the manifold the
    sample came from, and the reference the paper compares atlas distances
    against.

    Parameters
    ----------
    X : ndarray, shape (n_points, D)
    n_neighbors : int, default 8
            Neighbours per point. Too few disconnects the graph; too many
            short-circuits across the manifold, which shortens the reference
            distances and flatters any method compared against it.
    verbose : bool, default True

    Returns
    -------
    ndarray, shape (n_points, n_points)
            Geodesic distances. ``np.inf`` between points in different
            connected components.

    Raises
    ------
    ValueError
            If the graph is disconnected, since a reference metric with
            infinities silently drops pairs from every downstream comparison.
    """
    from scipy.sparse.csgraph import connected_components, shortest_path
    from sklearn.neighbors import kneighbors_graph

    knn = kneighbors_graph(X, n_neighbors, mode="distance")
    knn = knn.maximum(knn.T)  # symmetrize: j is a neighbour of i or vice versa

    n_components, _ = connected_components(knn, directed=False)
    if n_components != 1:
        raise ValueError(
            f"kNN graph has {n_components} connected components at "
            f"n_neighbors={n_neighbors}; raise n_neighbors or drop the "
            "outlying points before measuring distortion"
        )

    if verbose:
        print(f"  Dijkstra over {X.shape[0]} nodes, {knn.nnz // 2} edges")
    return shortest_path(knn, method="D", directed=False)


def metric_distortion(atlas, X, dist_ref, n_pairs=100, seed=493, verbose=True):
    """Compare atlas geodesics against a reference metric on random point pairs.

    The measurement the README prescribes for choosing the number of charts:
    an atlas is a good representation of a manifold exactly insofar as it
    preserves distances.

    ``atlas.construct_dense_graph`` must have been called first, with the same
    ``delta`` across any sweep over chart count -- otherwise the curve
    confounds mesh resolution with model complexity.

    Parameters
    ----------
    atlas : AtlasGeneral
    X : ndarray, shape (n_points, D)
    dist_ref : ndarray, shape (n_points, n_points)
            Reference distances, e.g. from :func:`knn_geodesic_matrix`.
    n_pairs : int, default 100
            Point pairs to sample. The paper uses 100.
    seed : int, default 493
            The paper's seed for this measurement.
    verbose : bool, default True

    Returns
    -------
    dict
            ``dist_atlas``, ``dist_ref`` (the sampled values), ``ratio``,
            ``correlation``, ``median_ratio``, ``n_failed``.

    Notes
    -----
    Pairs on which the atlas cannot produce a path are reported in
    ``n_failed`` rather than dropped silently: a chart count that fragments the
    mesh graph shows up here and nowhere else in the summary statistics.
    """
    rng = np.random.default_rng(seed)
    pairs = rng.choice(X.shape[0], size=(n_pairs, 2), replace=True)

    d_atlas, d_ref, n_failed = [], [], 0
    for i, j in pairs:
        if i == j:
            continue
        try:
            xi_0, chart_0 = atlas.ingest_ambient_point(X[i])
            xi_1, chart_1 = atlas.ingest_ambient_point(X[j])
            *_, dist = atlas.approximate_shortest_path(xi_0, chart_0, xi_1, chart_1)
        except Exception:
            n_failed += 1
            continue
        if not np.isfinite(dist):
            n_failed += 1
            continue
        d_atlas.append(dist)
        d_ref.append(dist_ref[i, j])

    d_atlas = np.asarray(d_atlas)
    d_ref = np.asarray(d_ref)
    ratio = d_atlas / d_ref

    out = {
        "dist_atlas": d_atlas,
        "dist_ref": d_ref,
        "ratio": ratio,
        "correlation": float(np.corrcoef(d_atlas, d_ref)[0, 1]),
        "median_ratio": float(np.median(ratio)),
        "n_failed": n_failed,
    }
    if verbose:
        print(
            f"  {len(d_atlas)} pairs, {n_failed} failed | "
            f"correlation {out['correlation']:.4f} | "
            f"median atlas/reference {out['median_ratio']:.4f}"
        )
    return out


# ---------------------------------------------------------------------------
# Stanford bunny
# ---------------------------------------------------------------------------


def download_bunny(data_dir="data", verbose=True):
    """Fetch the Stanford bunny archive, caching it under ``data_dir``.

    From the Stanford Computer Graphics Laboratory's 3D Scanning Repository.
    Free for research use; see the README inside the archive for the terms.

    Returns
    -------
    pathlib.Path
            Path to the downloaded ``bunny.tar.gz``.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / "bunny.tar.gz"
    if dest.exists():
        if verbose:
            print(f"  using cached {dest}")
        return dest
    if verbose:
        print(f"  downloading {BUNNY_URL}")
    urllib.request.urlretrieve(BUNNY_URL, dest)
    return dest


def load_bunny(data_dir="data", resolution=3, verbose=True):
    """Load the Stanford bunny reconstruction as a point cloud with faces.

    Parameters
    ----------
    data_dir : str, default "data"
    resolution : {2, 3, 4} or None, default 3
            Which decimation of ``bun_zipper`` to read. 3 gives 1889 vertices,
            2 gives 8171, ``None`` gives the full 35947. The tutorial uses 3:
            ``fasterpam`` wants a dense distance matrix and
            ``construct_dense_graph`` is an O(n^2) Python loop, so the full
            mesh is not a tutorial-scale object.

    Returns
    -------
    V : ndarray, shape (n_vertices, 3)
            Vertex coordinates, in metres as scanned.
    F : ndarray, shape (n_faces, 3)
            Triangle vertex indices. Not used to learn the atlas -- the atlas
            sees only ``V`` -- but available as a check on it.
    """
    archive = download_bunny(data_dir=data_dir, verbose=verbose)
    name = (
        "bunny/reconstruction/bun_zipper.ply"
        if resolution is None
        else f"bunny/reconstruction/bun_zipper_res{resolution}.ply"
    )
    with tarfile.open(archive) as tar:
        raw = tar.extractfile(name).read().decode("ascii")

    lines = raw.splitlines()
    n_vertices = n_faces = None
    for offset, line in enumerate(lines):
        if line.startswith("element vertex"):
            n_vertices = int(line.split()[-1])
        elif line.startswith("element face"):
            n_faces = int(line.split()[-1])
        elif line.strip() == "end_header":
            break

    body = lines[offset + 1 :]
    V = np.array(
        [[float(v) for v in row.split()[:3]] for row in body[:n_vertices]]
    )
    F = np.array(
        [
            [int(v) for v in row.split()[1:4]]
            for row in body[n_vertices : n_vertices + n_faces]
        ]
    )
    if verbose:
        print(f"  bunny res{resolution}: {V.shape[0]} vertices, {F.shape[0]} faces")
    return V, F


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_charts_3d(ax, X, labels, cmap_name="tab20", s=4, alpha=0.9):
    """Scatter a 3-D point cloud coloured by chart assignment."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap(cmap_name)
    for label in np.unique(labels):
        in_cell = labels == label
        color = "0.7" if label < 0 else cmap(int(label) % cmap.N)
        ax.scatter(
            X[in_cell, 0],
            X[in_cell, 1],
            X[in_cell, 2],
            color=color,
            s=s,
            alpha=alpha,
            linewidths=0,
        )
    return ax


def set_equal_aspect_3d(ax, X):
    """Equal aspect on a 3-D axis, so a sphere looks like a sphere."""
    spans = X.max(axis=0) - X.min(axis=0)
    centers = (X.max(axis=0) + X.min(axis=0)) / 2
    radius = spans.max() / 2
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
    return ax
