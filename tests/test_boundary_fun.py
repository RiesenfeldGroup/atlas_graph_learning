"""The Klein chart boundary function, checked against the ambient ball test.

`klein_atlas.construct_boundary_fun` returns the polynomial whose sign decides
chart membership: `boundary_fun(xi) >= 0` is the condition that sends the
principal flow to a new chart (`yao_utils.py:667`, and again at `:757`, `:892`,
`:1167`). What it is supposed to compute is fixed by the chart map that
`xi_chart_to_ambient` implements,

        phi(tau) = center + L tau + M h_mat.T [1, quad(tau)],

namely the signed ball test `||phi(tau) - center||^2 - rad^2`. The consumer at
`:667` re-derives that same ambient point three lines after calling the
boundary function, so there is no ambiguity about the intended quantity.

These tests build the ground truth from `phi` directly. That shares no algebra
with the closed-form expansion under test -- which is the point, since until
2026-08-13 the expansion carried a cross term of `4 quad . (H h_vec)` where the
expansion gives `2 quad . (H h_vec)`, and its other three terms were correct.

`klein_atlas` needs `data/klein_synthetic` to instantiate and that data is
absent, but `construct_boundary_fun` never touches `self`, so every test here
calls it unbound on explicitly constructed charts.
"""

import types

import numpy as np
import pytest

from atlas_general import AtlasGeneral
from manifold_utils import get_quadratic_and_const_terms
from yao_utils import klein_atlas


def build(rad, h_vec, H):
    """`construct_boundary_fun` called unbound, no Klein data required."""
    return klein_atlas.construct_boundary_fun(None, rad, h_vec, H)


def ambient_ball_test(tau, rad, L, M, h_mat):
    """Ground truth: the ball test evaluated on the chart map itself.

    A transcription of `xi_chart_to_ambient` (`yao_utils.py:796`) with the
    center at the origin, and nothing else. No expansion, no cancellation --
    the point is built, then measured.
    """
    x = L @ tau + M @ h_mat.T @ get_quadratic_and_const_terms(tau)
    return np.dot(x, x) - rad**2


def random_chart(rng, d, D):
    """An orthonormal tangent/normal frame in R^D and a quadratic fit for it.

    L and M must have orthonormal, mutually orthogonal columns -- that is what
    makes ||phi(tau) - center||^2 split as ||tau||^2 + ||nu||^2, and it is what
    the Stiefel matrices in `L_dict`/`M_dict` supply. A QR of a random square
    matrix gives such a frame.
    """
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    L, M = Q[:, :d], Q[:, d:]
    n_quad = d * (d + 1) // 2
    h_mat = 0.5 * rng.normal(size=(1 + n_quad, D - d))
    return L, M, h_mat


# ---------------------------------------------------------------------------
# Agreement with the ball test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d, D", [(1, 2), (2, 9), (2, 3), (3, 10), (4, 12)])
def test_matches_the_ambient_ball_test(d, D):
    """The property the boundary function exists to have.

    Swept over chart dimension and codimension because the failure this
    replaces was a scalar coefficient, equally wrong in every dimension --
    exactly the kind of error a single hand-checked case does not catch.
    """
    rng = np.random.default_rng(100 * d + D)
    for _ in range(40):
        L, M, h_mat = random_chart(rng, d, D)
        rad = rng.uniform(0.5, 2.0)
        boundary_fun = build(rad, h_mat[0, :], h_mat[1:, :])
        tau = rng.normal(size=d)
        got = boundary_fun(tau)
        want = ambient_ball_test(tau, rad, L, M, h_mat)
        assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


def test_agrees_with_the_general_ellipsoid_implementation():
    """Cross-check against `atlas_general.construct_boundary_fun`.

    That function expands `q(x) = x.T A x + b.T x + c` for a general ellipsoid;
    the Klein version is its sphere special case, A = I, b = 0, c = -rad^2,
    about the chart center. The two were written separately, so agreement is
    evidence beyond the ball test above. Note that its cubic term vanishes here
    because it is proportional to `L.T A M = L.T M = 0`, which is why the Klein
    version has no cubic term to get wrong.
    """
    rng = np.random.default_rng(2024)
    general = types.SimpleNamespace(linear_to_ambient=False)
    for _ in range(10):
        d, D = 2, 9
        L, M, h_mat = random_chart(rng, d, D)
        rad = rng.uniform(0.5, 2.0)
        x_0 = np.zeros(D)

        klein_fun = build(rad, h_mat[0, :], h_mat[1:, :])
        general_fun = AtlasGeneral.construct_boundary_fun(
            general, x_0, L, M, h_mat, np.eye(D), np.zeros(D), -(rad**2)
        )
        for _ in range(5):
            tau = rng.normal(size=d)
            assert klein_fun(tau) == pytest.approx(general_fun(tau), rel=1e-10)


# ---------------------------------------------------------------------------
# The cross term, isolated
# ---------------------------------------------------------------------------


def test_the_parabola_is_the_quartic_it_should_be():
    """One tangent and one normal coordinate: the whole thing by hand.

    With `L = e_1`, `M = e_2`, `h_vec = [1]`, `H = [[1]]` the chart is the curve
    `t -> (t, 1 + t^2)`, and

        ||phi(t)||^2 - rad^2 = t^2 + (1 + t^2)^2 - 1.44 = t^4 + 3 t^2 - 0.44.

    The old code produced `t^4 + 5 t^2 - 0.44`: right quartic, right constant,
    wrong middle. Every expected value below is that hand-evaluated quartic, so
    this test does not depend on the ball-test helper either.
    """
    rad = 1.2
    boundary_fun = build(rad, np.array([1.0]), np.array([[1.0]]))
    for t in [0.0, 1 / 3, 0.5, 1.0, 2.0]:
        expected = t**4 + 3 * t**2 - 0.44
        assert boundary_fun(np.array([t])) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("g, h", [(1.0, 1.0), (2.0, -0.5), (-0.25, 3.0)])
def test_the_cross_term_coefficient_is_two(g, h):
    """Solve for the coefficient of the cross term and check it is 2, not 4.

    For `d = 1` the boundary function is `g^2 t^4 + t^2 + alpha g h t^2 + h^2 -
    rad^2`, with every part but `alpha` independently known. Subtracting them
    off recovers `alpha` exactly, which states the defect as a number rather
    than as a discrepancy.
    """
    rad, t = 1.2, 0.7
    boundary_fun = build(rad, np.array([h]), np.array([[g]]))
    residual = boundary_fun(np.array([t])) - (g**2 * t**4 + t**2 + h**2 - rad**2)
    assert residual / (g * h * t**2) == pytest.approx(2.0, rel=1e-12)


def test_a_point_inside_the_ball_is_not_reported_outside():
    """The consequence at `:667`: membership, not just the numeric value.

    On the parabola above the true boundary sits at |t| = 0.3743286613 and the
    old code put it at |t| = 0.2941146567, so every point in between was
    declared outside its own chart and triggered a spurious chart switch. The
    sign of the error follows `(H h_vec) . quad`, so on a real fit it moves the
    boundary both ways depending on direction rather than merely shrinking it.
    """
    rad = 1.2
    boundary_fun = build(rad, np.array([1.0]), np.array([[1.0]]))
    assert boundary_fun(np.array([1 / 3])) < 0.0
    assert boundary_fun(np.array([0.3743286613])) == pytest.approx(0.0, abs=1e-9)


def test_membership_agrees_with_the_ball_test_over_a_grid():
    """Sign agreement everywhere, including across the boundary.

    The numeric tests above sample points that are almost all comfortably
    inside or outside. This walks a grid that straddles the boundary, where a
    coefficient error turns into a wrong chart assignment.

    The seed is chosen so that the chart has an interior origin
    (`||h_vec|| = 1.03 < rad`) and the old coefficient misclassifies 38 of the
    625 grid points. Seeds exist for which it misclassifies none, so this test
    is a demonstration of reach rather than a bound on it.
    """
    rng = np.random.default_rng(3)
    L, M, h_mat = random_chart(rng, 2, 9)
    rad = 1.2
    boundary_fun = build(rad, h_mat[0, :], h_mat[1:, :])
    grid = np.linspace(-1.5, 1.5, 25)
    for t_0 in grid:
        for t_1 in grid:
            tau = np.array([t_0, t_1])
            got = boundary_fun(tau)
            want = ambient_ball_test(tau, rad, L, M, h_mat)
            assert np.sign(got) == np.sign(want) or abs(want) < 1e-9


# ---------------------------------------------------------------------------
# Structural properties
# ---------------------------------------------------------------------------


def test_a_flat_chart_gives_the_plain_ball():
    """With no quadratic part and no intercept the chart is a flat disc.

    Then the boundary reduces to `||tau||^2 - rad^2`, which is the one case the
    old code also got right -- the cross term vanishes with `h_vec = 0` -- and
    so is a control rather than a regression.
    """
    boundary_fun = build(1.2, np.zeros(3), np.zeros((6, 3)))
    for tau in [np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.5])]:
        assert boundary_fun(tau) == pytest.approx(np.dot(tau, tau) - 1.44)


def test_the_origin_sits_at_the_intercept():
    """`boundary_fun(0) = ||h_vec||^2 - rad^2`: the fit's intercept decides it.

    This is why "the chart origin is interior" is an assumption and not a fact
    -- a fit whose intercept exceeds the radius has an origin outside its own
    domain. See the note on `sample_uniformly_from_chart_by_ind` in
    HYPERPARAMETERS.md.
    """
    rng = np.random.default_rng(9)
    h_vec = rng.normal(size=4)
    boundary_fun = build(1.2, h_vec, rng.normal(size=(3, 4)))
    got = boundary_fun(np.zeros(2))
    assert got == pytest.approx(np.dot(h_vec, h_vec) - 1.44)


def test_shrinking_the_radius_can_only_push_points_outside():
    """Monotone in rad^2, with the rest of the polynomial untouched."""
    rng = np.random.default_rng(21)
    L, M, h_mat = random_chart(rng, 2, 9)
    tau = np.array([0.4, -0.3])
    values = [build(rad, h_mat[0, :], h_mat[1:, :])(tau) for rad in (0.8, 1.2, 2.0)]
    assert values[0] > values[1] > values[2]
