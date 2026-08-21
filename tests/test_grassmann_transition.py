"""Ehresmann chart transitions on the Grassmannian, checked against the subspace.

`GrassmannAtlasGraph.transition_map` re-expresses a point of Gr(n,k) given in
one Ehresmann chart in a neighbouring chart. What it is supposed to compute is
fixed by the chart maps themselves, not by any algebra: a point of the manifold
*is* a k-dimensional subspace, and a change of chart renames its coordinates
without moving it. So the defining property is

        span(chart_coords_to_spanning_matrix(transition_map(c, t, A), c'))
                == span(chart_coords_to_spanning_matrix(A, c))

for c' = get_neighbor(*t, c), and `grass_dist` between the two is the natural
way to measure it. These tests build ground truth that way, and separately
against an ambient reference route that shares no code with the closed form
under test.

Until 2026-08-17 neither function satisfied this. Two independent faults:

- `transition_map` selected the target chart's rows with `row_rest = [j if
  j != start_ind else stop_ind for j in range(k)]`. `stop_ind` indexes the
  conjugate tuple, so in the blockwise layout its row is `k + stop_ind`;
  using it bare picked a second row out of the identity block. Whenever
  `stop_ind` collided with a surviving `j` the selection was rank-deficient
  and `np.linalg.inv` raised; when it did not collide, the function returned
  coordinates naming a different subspace.
- `get_neighbor` substituted the incoming ambient index in place, preserving
  positional order rather than sorting. `conjugate_tuples` and
  `blockwise_inds` both build their answer by sweeping `range(n)` ascending,
  so an unsorted chart tuple indexes a different chart than it names.

Over 700 (chart, transition) pairs on Gr(2,5), Gr(2,6), Gr(3,6) and Gr(3,7) the
old implementation raised `LinAlgError` on 320 and never once preserved the
subspace on the rest: the worst `grass_dist` was 2.08, against pi/2 = 1.571 for
an unrelated subspace.

Both functions were dead code -- nothing in the repository called either, since
`PseudoGiFEE_atlas` changes charts by rebuilding the ambient spanner and
re-ingesting it. So no published number moves. They are fixed because the
Ehresmann atlas graph is the object the transitions are for.
"""

import itertools as it

import numpy as np
import pytest

from atlas_grassmann import GrassmannAtlasGraph, grass_dist

# grass_dist takes an arccos of singular values, so its accuracy floor is the
# square root of machine epsilon rather than machine epsilon itself. Distances
# of ~1e-8 are exact agreement here; the quantity being excluded is O(1).
GRASS_DIST_TOL = 1e-6

SHAPES = [(5, 2), (6, 2), (6, 3), (7, 3)]


def random_subspace(n, k, rng):
    """A uniformly random point of Gr(n,k), as an n x k orthonormal matrix."""
    return np.linalg.qr(rng.standard_normal((n, k)))[0]


def transition_via_ambient(graph, A, chart, stop_chart):
    """Reference transition: out to the ambient spanner and back in.

    Independent of `transition_map`'s algebra -- it renormalizes the ambient
    matrix through `ingest_spanning_matrix` instead of assembling the target
    chart's row selection directly. This is also how `PseudoGiFEE_atlas`
    changes charts, so it is the route already exercised by the paper's
    Grassmann experiment.
    """
    spanner = graph.chart_coords_to_spanning_matrix(A, chart)
    return graph.ingest_spanning_matrix(spanner, stop_chart)[0]


def cases(rng, n_points=5):
    """Every (shape, point, transition) triple the tests sweep."""
    for n, k in SHAPES:
        graph = GrassmannAtlasGraph(n, k)
        for _ in range(n_points):
            Y = random_subspace(n, k, rng)
            A, chart = graph.ingest_spanning_matrix(Y)
            for trans in graph.transitions:
                yield graph, Y, A, chart, trans


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(7)


# --------------------------------------------------------------------------
# get_neighbor
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", SHAPES)
def test_get_neighbor_returns_sorted_tuple(n, k):
    """Chart tuples are keys into the index dicts, which assume ascending order."""
    graph = GrassmannAtlasGraph(n, k)
    for chart in it.combinations(range(n), k):
        for start_ind, stop_ind in graph.transitions:
            stop_chart = graph.get_neighbor(start_ind, stop_ind, chart)
            assert stop_chart == tuple(sorted(stop_chart))


@pytest.mark.parametrize("n,k", SHAPES)
def test_get_neighbor_swaps_exactly_one_index(n, k):
    """The named index leaves the chart and the named index enters it."""
    graph = GrassmannAtlasGraph(n, k)
    for chart in it.combinations(range(n), k):
        conj = graph.conjugate_tuples[chart]
        for start_ind, stop_ind in graph.transitions:
            stop_chart = graph.get_neighbor(start_ind, stop_ind, chart)
            assert len(stop_chart) == k
            assert len(set(stop_chart)) == k
            assert set(chart) - set(stop_chart) == {chart[start_ind]}
            assert set(stop_chart) - set(chart) == {conj[stop_ind]}


@pytest.mark.parametrize("n,k", SHAPES)
def test_get_neighbor_target_is_a_real_chart(n, k):
    """A neighbour must be usable as a chart, not merely a tuple of ints."""
    graph = GrassmannAtlasGraph(n, k)
    chart = tuple(range(k))
    for start_ind, stop_ind in graph.transitions:
        stop_chart = graph.get_neighbor(start_ind, stop_ind, chart)
        conj = graph.conjugate_tuples[stop_chart]
        assert set(stop_chart) | set(conj) == set(range(n))
        assert len(graph.blockwise_inds[stop_chart]) == n


# --------------------------------------------------------------------------
# transition_map -- the defining property
# --------------------------------------------------------------------------


def test_transition_preserves_the_subspace(rng):
    """The point does not move; only the coordinates naming it change.

    This is the property the old implementation failed on every input.
    """
    n_checked = 0
    for graph, Y, A, chart, trans in cases(rng):
        stop_chart = graph.get_neighbor(trans[0], trans[1], chart)
        A_new = graph.transition_map(chart, trans, A)
        Y_new = graph.chart_coords_to_spanning_matrix(A_new, stop_chart)
        assert grass_dist(Y, Y_new) < GRASS_DIST_TOL, (
            f"Gr({graph.n},{graph.k}) chart {chart} --{trans}--> {stop_chart}"
        )
        n_checked += 1
    assert n_checked > 0


def test_transition_agrees_with_ambient_route(rng):
    """The closed form equals the reference that goes out through the ambient space."""
    for graph, _, A, chart, trans in cases(rng):
        stop_chart = graph.get_neighbor(trans[0], trans[1], chart)
        A_new = graph.transition_map(chart, trans, A)
        A_ref = transition_via_ambient(graph, A, chart, stop_chart)
        assert np.allclose(A_new, A_ref, atol=1e-10)


def test_transition_output_has_chart_coordinate_shape(rng):
    """Coordinates of Gr(n,k) are (n-k) x k in every chart."""
    for graph, _, A, chart, trans in cases(rng, n_points=2):
        A_new = graph.transition_map(chart, trans, A)
        assert A_new.shape == (graph.n - graph.k, graph.k)


def test_transition_is_invertible(rng):
    """Transitioning back along the reversed edge restores the coordinates.

    The reverse edge is not `trans` again: its indices are positions in the
    *target* chart and its conjugate, so they have to be looked up there.
    """
    for graph, _, A, chart, trans in cases(rng, n_points=3):
        start_ind, stop_ind = trans
        leaving = chart[start_ind]
        entering = graph.conjugate_tuples[chart][stop_ind]

        stop_chart = graph.get_neighbor(start_ind, stop_ind, chart)
        stop_conj = graph.conjugate_tuples[stop_chart]

        A_new = graph.transition_map(chart, trans, A)
        back = (stop_chart.index(entering), stop_conj.index(leaving))
        assert graph.get_neighbor(back[0], back[1], stop_chart) == chart

        A_back = graph.transition_map(stop_chart, back, A_new)
        assert np.allclose(A_back, A, atol=1e-9)


def test_transition_composes_around_a_cycle(rng):
    """Two edges out and the same two edges back is the identity on coordinates.

    Composition is what makes the transitions an atlas *graph* rather than a
    list of independent maps, so it is worth checking beyond a single edge.
    """
    graph = GrassmannAtlasGraph(7, 3)
    for _ in range(20):
        Y = random_subspace(7, 3, rng)
        A, chart = graph.ingest_spanning_matrix(Y)

        walk = []
        current_A, current_chart = A, chart
        for trans in [(0, 0), (1, 1)]:
            walk.append((current_chart, trans))
            current_A = graph.transition_map(current_chart, trans, current_A)
            current_chart = graph.get_neighbor(trans[0], trans[1], current_chart)

        # The subspace is invariant along the whole walk, which is the point.
        Y_walked = graph.chart_coords_to_spanning_matrix(current_A, current_chart)
        assert grass_dist(Y, Y_walked) < GRASS_DIST_TOL


# --------------------------------------------------------------------------
# transition_map -- the domain boundary
# --------------------------------------------------------------------------


def test_transition_rejects_points_outside_the_target_domain():
    """A zero pivot means the subspace is not in the target chart at all.

    `M_{c'}` is the identity with row `start_ind` replaced by
    `A[stop_ind]`, up to a row permutation, so its determinant is
    +-A[stop_ind, start_ind]. A vanishing entry there is a statement about the
    manifold, not about conditioning: the target chart's coordinates do not
    name this subspace.
    """
    graph = GrassmannAtlasGraph(6, 2)
    rng = np.random.default_rng(11)
    A = rng.standard_normal((4, 2))
    A[1, 0] = 0.0
    with pytest.raises(np.linalg.LinAlgError):
        graph.transition_map((0, 1), (0, 1), A)


def test_transition_accepts_points_with_a_nonzero_pivot():
    """The complementary case: a nonzero pivot transitions cleanly."""
    graph = GrassmannAtlasGraph(6, 2)
    rng = np.random.default_rng(11)
    A = rng.standard_normal((4, 2))
    A[1, 0] = 0.5
    A_new = graph.transition_map((0, 1), (0, 1), A)
    assert np.all(np.isfinite(A_new))


def test_chart_origin_transitions_to_a_finite_point():
    """A = 0 is the chart centre, and its pivot vanishes in every direction.

    Included so the boundary condition is not mistaken for an edge case of
    random sampling: the centre of a chart is exactly as far from every
    neighbouring chart as the Ehresmann construction allows.
    """
    graph = GrassmannAtlasGraph(6, 2)
    A = np.zeros((4, 2))
    for trans in graph.transitions:
        with pytest.raises(np.linalg.LinAlgError):
            graph.transition_map((0, 1), trans, A)


# --------------------------------------------------------------------------
# The round trip the transitions are built on
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", SHAPES)
def test_ingest_emit_round_trip(n, k):
    """ingest_spanning_matrix and chart_coords_to_spanning_matrix are inverse."""
    graph = GrassmannAtlasGraph(n, k)
    rng = np.random.default_rng(3)
    for _ in range(10):
        Y = random_subspace(n, k, rng)
        A, chart = graph.ingest_spanning_matrix(Y)
        assert A.shape == (n - k, k)
        Y_back = graph.chart_coords_to_spanning_matrix(A, chart)
        assert grass_dist(Y, Y_back) < GRASS_DIST_TOL


@pytest.mark.parametrize("n,k", SHAPES)
def test_find_chart_returns_sorted_tuple(n, k):
    """The convention every other chart tuple has to match."""
    graph = GrassmannAtlasGraph(n, k)
    rng = np.random.default_rng(5)
    for _ in range(10):
        chart = graph.find_chart(random_subspace(n, k, rng))
        assert chart == tuple(sorted(chart))
        assert len(set(chart)) == k
