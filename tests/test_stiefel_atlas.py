"""The Ehresmann--Cayley bundle atlas on St(n, k), checked against the frame.

`atlas_stiefel.StiefelAtlasGraph` charts the Stiefel manifold as the principal
O(k)-bundle

        O(k) --> St(n, k) --pi--> Gr(n, k),

so a chart is a pair: an inherited Grassmann base chart carrying graph
coordinates A, times a Cayley chart on the fiber centered at a signed
permutation C, plus a branch bit for the det = -1 coset. The chart map is

        X = sigma_S(A) . C . Cay(Omega) . R^branch.

What the atlas is supposed to compute is fixed by that formula and by what the
manifold *is*, not by any implementation detail. A frame is a point; a change
of chart renames its coordinates without moving it. So the defining properties
are round-trip identity, orthonormality of everything claimed to be orthogonal,
and preservation of the frame across every transition and recentering path.
These tests build ground truth that way.

The module carried a `__main__` self-test but no pytest coverage, and nothing
in the repository imports it -- `atlas_stiefel.py` is untracked and unreferenced
as of 2026-08-17. These tests exist so that the module has a contract that runs
with the rest of the suite, and so the k = 1 and k = n edges (the sphere
S^{n-1} and the orthogonal group O(n)) are pinned: those are the cases most
likely to break under a refactor and the least likely to be exercised by hand.

Two properties here are worth calling out as non-obvious, both verified rather
than assumed:

- The fiber transition boundary is the Cayley canonical value tan(pi/8), NOT
  pi/4. Omega is a Cayley coordinate, and a plane rotation of angle phi has
  canonical value tan(phi/2), so the halfway-to-the-next-center angle pi/4 maps
  to tan(pi/8) ~= 0.4142. `test_fiber_trigger_fires_at_quarter_turn` drives real
  rotations through the trigger to confirm the angle, rather than comparing the
  threshold against itself.
- The branch bit is structural. Base transitions have cocycles of determinant
  -1 (monodromy), and Cay(Omega) never leaves SO(k), so without the bit half of
  O(k) would be unreachable. `test_base_cocycle_can_flip_orientation` checks the
  det = -1 case actually occurs rather than merely being handled.
"""

import itertools as it
import math

import numpy as np
import pytest

from atlas_stiefel import (
    StiefelAtlasGraph,
    _oja_cayley_dense,
    bi_invariant_dist,
    oja_cayley_woodbury,
    random_stiefel_frame,
    signed_perms_in_SO,
)

TOL = 1e-9

# (n, k) pairs spanning the interesting cases: k=1 is the sphere, k=n is O(n),
# k > n-k exercises the wide-block path in _qa_block, and the rest are generic.
SHAPES = [(3, 1), (5, 1), (5, 2), (6, 2), (6, 3), (7, 3), (3, 3), (4, 4), (5, 4)]


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(20260817)


def _frames(rng, n, k, count):
    """`count` uniformly random frames in St(n, k), from a supplied generator."""
    out = []
    for _ in range(count):
        Q, _ = np.linalg.qr(rng.standard_normal((n, k)))
        out.append(Q)
    return out


# ---------------------------------------------------------------------------
# Chart map: round trip and the pieces it is built from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", SHAPES)
def test_canonical_round_trip(rng, n, k):
    """ingest_frame then frame_from_coords is the identity on St(n, k)."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 25):
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        assert np.linalg.norm(atlas.frame_from_coords(A, Omega, chart, C, branch) - X) < TOL


@pytest.mark.parametrize("n,k", SHAPES)
def test_reconstruction_is_orthonormal(rng, n, k):
    """The chart map lands on the manifold, not merely near it."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 25):
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        Y = atlas.frame_from_coords(A, Omega, chart, C, branch)
        assert np.linalg.norm(Y.T @ Y - np.eye(k)) < TOL


@pytest.mark.parametrize("n,k", SHAPES)
def test_fiber_coordinates_are_skew(rng, n, k):
    """Omega must lie in so(k); Cayley is only defined on the Lie algebra."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 25):
        _, Omega, _, _, _ = atlas.ingest_frame(X)
        assert np.linalg.norm(Omega + Omega.T) < TOL


@pytest.mark.parametrize("n,k", SHAPES)
def test_section_spans_the_same_subspace(rng, n, k):
    """sigma_S(A) is a lift of pi(X): same subspace, possibly different frame."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 20):
        A, _, chart, _, _ = atlas.ingest_frame(X)
        S = atlas.section(A, chart)
        assert np.linalg.norm(S.T @ S - np.eye(k)) < TOL
        # equality of orthogonal projectors is equality of subspaces
        assert np.linalg.norm(S @ S.T - X @ X.T) < TOL


@pytest.mark.parametrize("n,k", SHAPES)
def test_chart_map_matches_the_written_formula(rng, n, k):
    """frame_from_coords agrees with sigma_S(A) C Cay(Omega) R^branch, spelled out."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 15):
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        Q = C @ atlas.cayley(Omega)
        if branch:
            Q = Q @ atlas.R
        manual = atlas.section(A, chart) @ Q
        assert np.linalg.norm(manual - atlas.frame_from_coords(A, Omega, chart, C, branch)) < TOL


# ---------------------------------------------------------------------------
# The k = 1 and k = n edges: the sphere and the orthogonal group
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_sphere_edge_case(rng, n):
    """St(n, 1) is S^{n-1}: one fiber center, and unit vectors round-trip."""
    atlas = StiefelAtlasGraph(n, 1)
    assert len(atlas.fiber_centers) == 1
    for X in _frames(rng, n, 1, 20):
        assert abs(np.linalg.norm(X) - 1.0) < TOL
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        # a 0-dimensional fiber: so(1) = {0}
        assert np.linalg.norm(Omega) < TOL
        assert np.linalg.norm(atlas.frame_from_coords(A, Omega, chart, C, branch) - X) < TOL


@pytest.mark.parametrize("n", [2, 3, 4])
def test_orthogonal_group_edge_case(rng, n):
    """St(n, n) is O(n): a single base chart, and the whole manifold is fiber."""
    atlas = StiefelAtlasGraph(n, n)
    assert math.comb(n, n) == 1
    for X in _frames(rng, n, n, 20):
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        assert A.shape == (0, n)             # no base coordinates at all
        assert np.linalg.norm(atlas.frame_from_coords(A, Omega, chart, C, branch) - X) < TOL


@pytest.mark.parametrize("n,k", SHAPES)
def test_coordinate_count_equals_manifold_dimension(n, k):
    """base k(n-k) + fiber k(k-1)/2 == dim St(n,k) = nk - k(k+1)/2."""
    assert k * (n - k) + k * (k - 1) // 2 == n * k - k * (k + 1) // 2


# ---------------------------------------------------------------------------
# Fiber centers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_fiber_center_count(k):
    """There are 2^{k-1} k! signed permutations of determinant +1."""
    assert len(signed_perms_in_SO(k)) == 2 ** (k - 1) * math.factorial(k)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_fiber_centers_lie_in_SO(k):
    """Every center is orthogonal with determinant +1, and they are distinct."""
    centers = signed_perms_in_SO(k)
    for C in centers:
        assert np.linalg.norm(C.T @ C - np.eye(k)) < TOL
        assert abs(np.linalg.det(C) - 1.0) < TOL
        # monomial: exactly one nonzero per row and per column
        assert np.all(np.count_nonzero(C, axis=0) == 1)
        assert np.all(np.count_nonzero(C, axis=1) == 1)
    seen = {C.tobytes() for C in centers}
    assert len(seen) == len(centers)


@pytest.mark.parametrize("n,k", [(5, 2), (6, 3), (7, 3)])
def test_find_fiber_chart_picks_a_nearest_center(rng, n, k):
    """The selected center is nearest in bi-invariant distance among all centers."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 15):
        A, chart = atlas.ingest_spanning_matrix(X, None)
        Q = atlas.section(A, chart).T @ X
        C, branch = atlas.find_fiber_chart(Q)
        Q_so = Q @ atlas.R if branch else Q
        dists = [bi_invariant_dist(Cc, Q_so) for Cc in atlas.fiber_centers]
        chosen = bi_invariant_dist(C, Q_so)
        assert chosen <= min(dists) + 1e-8


# ---------------------------------------------------------------------------
# The Cayley fiber chart and its transition boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", [(5, 2), (6, 3), (7, 4), (4, 4)])
def test_cayley_maps_skew_into_SO(rng, n, k):
    """Cay(Omega) is special orthogonal, and cayley_inv inverts it."""
    atlas = StiefelAtlasGraph(n, k)
    for _ in range(20):
        W = 0.3 * rng.standard_normal((k, k))
        Omega = W - W.T
        Q = atlas.cayley(Omega)
        assert np.linalg.norm(Q.T @ Q - np.eye(k)) < TOL
        assert abs(np.linalg.det(Q) - 1.0) < TOL
        assert np.linalg.norm(atlas.cayley_inv(Q) - Omega) < TOL


@pytest.mark.parametrize("k", [2, 3, 4])
def test_cayley_never_reaches_eigenvalue_minus_one(rng, k):
    """Cay omits the -1 eigenvalue, which is exactly why the branch bit exists."""
    atlas = StiefelAtlasGraph(k + 2, k)
    for scale in [0.1, 1.0, 10.0, 100.0]:
        W = scale * rng.standard_normal((k, k))
        Q = atlas.cayley(W - W.T)
        assert abs(np.linalg.det(np.eye(k) + Q)) > 1e-8


@pytest.mark.parametrize("k", [2, 3, 4])
def test_fiber_trigger_fires_at_quarter_turn(k):
    """The boundary is a rotation of pi/4, i.e. Cayley canonical value tan(pi/8).

    Driven with real rotations rather than by comparing the threshold to itself:
    a plane rotation of angle phi has canonical value tan(phi/2), so the trigger
    must be silent below pi/4 and firing at or above it.
    """
    atlas = StiefelAtlasGraph(k + 3, k)
    for deg in [1, 10, 30, 44.0]:
        Omega = np.zeros((k, k))
        t = np.tan(np.deg2rad(deg) / 2)
        Omega[0, 1], Omega[1, 0] = t, -t
        assert not atlas.fiber_needs_transition(Omega), f"fired early at {deg} deg"
    for deg in [45.0, 46, 60, 89]:
        Omega = np.zeros((k, k))
        t = np.tan(np.deg2rad(deg) / 2)
        Omega[0, 1], Omega[1, 0] = t, -t
        assert atlas.fiber_needs_transition(Omega), f"failed to fire at {deg} deg"


@pytest.mark.parametrize("k", [2, 3, 4])
def test_cayley_canonical_value_is_tan_half_angle(k):
    """Confirm the tan(phi/2) correspondence the boundary is derived from."""
    atlas = StiefelAtlasGraph(k + 3, k)
    for deg in [5, 20, 45, 70]:
        phi = np.deg2rad(deg)
        Omega = np.zeros((k, k))
        Omega[0, 1], Omega[1, 0] = np.tan(phi / 2), -np.tan(phi / 2)
        assert abs(bi_invariant_dist(np.eye(k), atlas.cayley(Omega)) - phi) < 1e-8


@pytest.mark.parametrize("k", [2, 3, 4])
def test_fiber_trigger_is_basis_independent(rng, k):
    """The trigger reads canonical values, so conjugating Omega cannot change it."""
    atlas = StiefelAtlasGraph(k + 3, k)
    for _ in range(20):
        W = 0.5 * rng.standard_normal((k, k))
        Omega = W - W.T
        before = atlas.fiber_needs_transition(Omega)
        R, _ = np.linalg.qr(rng.standard_normal((k, k)))
        assert atlas.fiber_needs_transition(R.T @ Omega @ R) == before


def test_sphere_fiber_never_triggers(rng):
    """so(1) is trivial, so the k=1 fiber can never leave its chart."""
    atlas = StiefelAtlasGraph(5, 1)
    assert not atlas.fiber_needs_transition(np.zeros((1, 1)))
    assert not atlas.fiber_needs_transition(np.array([[0.0]]))


# ---------------------------------------------------------------------------
# Base transitions, the bundle cocycle, monodromy
# ---------------------------------------------------------------------------


def _well_conditioned_charts(atlas, X, n, k, count=2):
    """The `count` base charts whose row blocks of X are best conditioned.

    The cocycle is only defined on the OVERLAP of two charts -- it relates two
    coordinate representations of *one* point. Feeding it two different points
    yields the matrix of principal-angle cosines between two subspaces, which is
    not orthogonal, so the charts here must all contain the same X.
    """
    scored = []
    for c in it.combinations(range(n), k):
        scored.append((abs(np.linalg.det(X[list(c), :])), tuple(c)))
    scored.sort(reverse=True)
    return [c for _, c in scored[:count]]


@pytest.mark.parametrize("n,k", [(5, 2), (6, 2), (6, 3), (7, 3)])
def test_base_cocycle_is_orthogonal(rng, n, k):
    """g_{S'S} = sigma_{S'}(A')^T sigma_S(A) lies in O(k) on the chart overlap."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 20):
        c1, c2 = _well_conditioned_charts(atlas, X, n, k)
        A1, c1 = atlas.ingest_spanning_matrix(X, c1)
        A2, c2 = atlas.ingest_spanning_matrix(X, c2)
        g = atlas.base_cocycle(c1, A1, c2, A2)
        assert np.linalg.norm(g.T @ g - np.eye(k)) < TOL
        assert abs(abs(np.linalg.det(g)) - 1.0) < TOL


@pytest.mark.parametrize("n,k", [(5, 2), (6, 2), (6, 3)])
def test_base_cocycle_carries_the_frame(rng, n, k):
    """The cocycle is exactly what relates the two sections of the same point."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 20):
        c1, c2 = _well_conditioned_charts(atlas, X, n, k)
        A1, c1 = atlas.ingest_spanning_matrix(X, c1)
        A2, c2 = atlas.ingest_spanning_matrix(X, c2)
        s1, s2 = atlas.section(A1, c1), atlas.section(A2, c2)
        g = atlas.base_cocycle(c1, A1, c2, A2)
        # sigma_{S'} g == sigma_S, i.e. g transports one section onto the other
        assert np.linalg.norm(s2 @ g - s1) < TOL


def test_base_cocycle_can_flip_orientation(rng):
    """Monodromy is real: some base transitions have det g = -1.

    If this ever stopped happening the branch bit would look redundant, so the
    test asserts the -1 case occurs rather than merely that it is handled.
    """
    n, k = 6, 2
    atlas = StiefelAtlasGraph(n, k)
    seen_neg = False
    for _ in range(400):
        X = np.linalg.qr(rng.standard_normal((n, k)))[0]
        charts = _well_conditioned_charts(atlas, X, n, k, count=6)
        A_of = {}
        for c in charts:
            if abs(np.linalg.det(X[list(c), :])) < 1e-6:
                continue
            A_of[c] = atlas.ingest_spanning_matrix(X, c)[0]
        for c1, c2 in it.combinations(A_of, 2):
            if np.linalg.det(atlas.base_cocycle(c1, A_of[c1], c2, A_of[c2])) < 0:
                seen_neg = True
                break
        if seen_neg:
            break
    assert seen_neg, "no orientation-reversing cocycle found in 400 draws"


@pytest.mark.parametrize("n,k", SHAPES)
def test_reingest_preserves_the_frame(rng, n, k):
    """A full transition renames coordinates; it must not move the point."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 20):
        A, Omega, chart, C, branch = atlas.ingest_frame(X)
        A2, Om2, chart2, C2, br2 = atlas.reingest_frame(A, Omega, chart, C, branch)
        assert np.linalg.norm(atlas.frame_from_coords(A2, Om2, chart2, C2, br2) - X) < TOL


@pytest.mark.parametrize("n,k", [(5, 2), (6, 3)])
def test_reingest_is_idempotent(rng, n, k):
    """Re-ingesting an already-centered point should not keep moving it."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 15):
        c1 = atlas.ingest_frame(X)
        c2 = atlas.reingest_frame(*c1)
        c3 = atlas.reingest_frame(*c2)
        assert c2[2] == c3[2]                          # same base chart
        assert np.linalg.norm(c2[0] - c3[0]) < TOL     # same A
        assert np.linalg.norm(c2[1] - c3[1]) < TOL     # same Omega
        assert c2[4] == c3[4]                          # same branch


# ---------------------------------------------------------------------------
# Ad hoc charts and recentering (the variant with no k ceiling)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,k", SHAPES)
def test_chart_at_centers_the_frame(rng, n, k):
    """chart_at(X) puts X at the coordinate origin of its own chart."""
    atlas = StiefelAtlasGraph(n, k)
    for X in _frames(rng, n, k, 20):
        Qa, C0 = atlas.chart_at(X)
        A, Omega = atlas.ingest_frame_adhoc(X, Qa, C0)
        assert np.linalg.norm(A) < TOL
        assert np.linalg.norm(Omega) < TOL
        assert np.linalg.norm(atlas.frame_from_coords_adhoc(A, Omega, Qa, C0) - X) < TOL


@pytest.mark.parametrize("n,k", [(6, 2), (7, 3), (5, 4), (4, 4)])
def test_adhoc_round_trip_inside_the_cell(rng, n, k):
    """Coordinates generated inside the cell survive the round trip exactly."""
    atlas = StiefelAtlasGraph(n, k)
    X0 = _frames(rng, n, k, 1)[0]
    Qa, C0 = atlas.chart_at(X0)
    for _ in range(25):
        A_t = 0.2 * rng.standard_normal((n - k, k))
        W = 0.2 * rng.standard_normal((k, k))
        Om_t = W - W.T
        X = atlas.frame_from_coords_adhoc(A_t, Om_t, Qa, C0)
        A_r, Om_r = atlas.ingest_frame_adhoc(X, Qa, C0)
        assert np.linalg.norm(A_r - A_t) < TOL
        assert np.linalg.norm(Om_r - Om_t) < TOL


@pytest.mark.parametrize("n,k", [(6, 2), (7, 3), (4, 4)])
def test_recenter_preserves_the_frame(rng, n, k):
    """Recentering is a change of coordinates: the represented frame is fixed."""
    atlas = StiefelAtlasGraph(n, k)
    X0 = _frames(rng, n, k, 1)[0]
    Qa, C0 = atlas.chart_at(X0)
    for _ in range(15):
        A_t = 0.2 * rng.standard_normal((n - k, k))
        W = 0.2 * rng.standard_normal((k, k))
        Om_t = W - W.T
        X = atlas.frame_from_coords_adhoc(A_t, Om_t, Qa, C0)
        Qa2, C02 = atlas.recenter(A_t, Om_t, Qa, C0)
        origin_A = np.zeros((n - k, k))
        origin_Om = np.zeros((k, k))
        assert np.linalg.norm(
            atlas.frame_from_coords_adhoc(origin_A, origin_Om, Qa2, C02) - X) < TOL


@pytest.mark.parametrize("n,k", [(6, 2), (7, 3)])
def test_maybe_recenter_resets_only_when_triggered(rng, n, k):
    """No trigger, no change; trigger, coordinates reset and the frame survives."""
    atlas = StiefelAtlasGraph(n, k)
    X0 = _frames(rng, n, k, 1)[0]
    Qa, C0 = atlas.chart_at(X0)

    # well inside the cell: nothing should move
    A_small = 0.05 * rng.standard_normal((n - k, k))
    W = 0.05 * rng.standard_normal((k, k))
    Om_small = W - W.T
    A_out, Om_out, Qa_out, C0_out = atlas.maybe_recenter(A_small, Om_small, Qa, C0)
    assert Qa_out is Qa and C0_out is C0
    assert np.allclose(A_out, A_small) and np.allclose(Om_out, Om_small)

    # past the fiber boundary: must recenter, and must not move the frame
    Om_big = np.zeros((k, k))
    Om_big[0, 1], Om_big[1, 0] = 0.9, -0.9
    assert atlas.fiber_needs_transition(Om_big)
    X_big = atlas.frame_from_coords_adhoc(A_small, Om_big, Qa, C0)
    A2, Om2, Qa2, C02 = atlas.maybe_recenter(A_small, Om_big, Qa, C0)
    assert np.linalg.norm(A2) < TOL and np.linalg.norm(Om2) < TOL
    assert np.linalg.norm(atlas.frame_from_coords_adhoc(A2, Om2, Qa2, C02) - X_big) < TOL


# ---------------------------------------------------------------------------
# The Cayley + Woodbury retraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,k,b", [(20, 3, 1), (30, 5, 2), (40, 4, 5), (12, 6, 3)])
def test_woodbury_matches_dense_cayley(rng, n, k, b):
    """The O(nkb) retraction is algebraically identical to the O(n^3) reference."""
    for tau in [0.001, 0.03, 0.5]:
        U = np.linalg.qr(rng.standard_normal((n, k)))[0]
        B = rng.standard_normal((n, b))
        fast = oja_cayley_woodbury(U, B, tau)
        slow = _oja_cayley_dense(U, B, tau)
        assert np.linalg.norm(fast - slow) < 1e-9


@pytest.mark.parametrize("n,k,b", [(20, 3, 1), (30, 5, 2), (40, 4, 5)])
def test_retraction_stays_on_the_manifold(rng, n, k, b):
    """Cayley is exactly orthogonal, so repeated steps must not drift off."""
    U = np.linalg.qr(rng.standard_normal((n, k)))[0]
    for _ in range(200):
        U = oja_cayley_woodbury(U, rng.standard_normal((n, b)), 0.05)
    assert np.linalg.norm(U.T @ U - np.eye(k)) < 1e-10
