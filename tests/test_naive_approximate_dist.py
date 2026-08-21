"""The closed form for the naive approximate distance, checked against the integral.

`naive_approximate_dist` evaluates Equation (naive_approx_dist) of the
supplement -- the length of a straight chart-coordinate path in the metric the
chart inherits from the ambient space -- in closed form. The supplement states
only the integral, so the integral is the specification and the closed form is
an implementation detail. These tests therefore compare the closed form against
direct numerical quadrature of that integral rather than against any algebraic
expression, which is the whole point: the previous implementation agreed
perfectly with the derivation it was transcribed from, and both were wrong.

`quad` on a smooth, strictly positive integrand over [0, 1] is accurate to
roughly machine precision here, so the tolerances are tight enough that an
algebra error of any size fails rather than merely loosening a bound.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from yao_utils import naive_approximate_dist


def reference_dist(xi_0, xi_1, K):
    """The defining integral, evaluated numerically.

    Deliberately a transcription of the supplement's equation and nothing else:
    it shares no algebra with the function under test, so the two can only
    agree by both being right.
    """
    nmd = K.shape[2]
    xi_dot = xi_1 - xi_0
    lam = np.dot(xi_dot, xi_dot)

    def integrand(t):
        xi_t = (1 - t) * xi_0 + t * xi_1
        normal = sum(np.dot(xi_dot, np.dot(K[:, :, j], xi_t)) ** 2 for j in range(nmd))
        return np.sqrt(lam + normal)

    return quad(integrand, 0, 1, limit=200)[0]


def random_case(rng, d, nmd, scale=1.0):
    """A chart curvature tensor and a pair of coordinates.

    K[:, :, j] is the Hessian of the j-th normal coordinate, hence symmetric;
    an asymmetric draw would exercise the code outside its domain of validity.
    """
    K = rng.normal(size=(d, d, nmd))
    K = 0.5 * (K + np.transpose(K, (1, 0, 2)))
    return scale * rng.normal(size=d), scale * rng.normal(size=d), K


# ---------------------------------------------------------------------------
# Agreement with the integral
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d, nmd", [(2, 1), (2, 3), (3, 2), (3, 5), (5, 25)])
def test_closed_form_matches_numerical_integration(d, nmd):
    """The property the closed form exists to have.

    Swept over chart dimension and codimension because the failure this
    replaces was invisible in neither -- it was a scalar algebra error, equally
    wrong everywhere, which is exactly why a single hand-checked case would not
    have caught it.
    """
    rng = np.random.default_rng(1000 * d + nmd)
    for _ in range(40):
        xi_0, xi_1, K = random_case(rng, d, nmd)
        got = naive_approximate_dist(xi_0, xi_1, K)
        want = reference_dist(xi_0, xi_1, K)
        assert got == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("seed, scale", [(31, 1e-3), (37, 1e-1), (41, 1.0), (43, 10.0)])
def test_agreement_holds_across_magnitudes(seed, scale):
    """Both branches of the primitive have to survive the extremes.

    Small `scale` sends the curvature contribution toward zero and drives `k`
    toward the clamp; large `scale` makes it dominate `lam`. A formula that is
    only right in the middle is not right.

    Small `scale` is also what exposed the branch-selection bug: `c_sqr` scales
    like the fourth power of `scale`, so at `scale = 1e-3` it lands near 1e-11
    and an absolute cutoff of 1e-8 diverts a perfectly well-conditioned case
    into the constant-integrand approximation.
    """
    rng = np.random.default_rng(seed)
    for _ in range(30):
        xi_0, xi_1, K = random_case(rng, 3, 2, scale=scale)
        got = naive_approximate_dist(xi_0, xi_1, K)
        want = reference_dist(xi_0, xi_1, K)
        assert got == pytest.approx(want, rel=1e-9)


# ---------------------------------------------------------------------------
# The degenerate branch
# ---------------------------------------------------------------------------


def test_a_flat_chart_gives_the_euclidean_distance():
    """With K = 0 the chart map is affine and the answer is exactly |xi_1 - xi_0|.

    This is the case the old degenerate branch got wrong, and it is not
    hypothetical: the supplement's dynamo experiment sets every quadratic
    coefficient to zero because the charts hold too few points to fit them, so
    every distance on such an atlas was being reported as 0.
    """
    K = np.zeros((2, 2, 1))
    xi_0, xi_1 = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert naive_approximate_dist(xi_0, xi_1, K) == pytest.approx(5.0)


def test_a_direction_of_vanishing_curvature_is_not_zero_distance():
    """c_sqr = 0 with K nonzero: the branch that used to return 0 unconditionally.

    Here xi_dot^T K xi_dot = 0, so kappa_1 == kappa_0 and the integrand is
    constant -- but nonzero. The guard the old code used to decide this case
    was `mu_01 - mu_00 != 0`, which is unsatisfiable whenever c_sqr = 0, so the
    computing branch was dead and the function returned 0.
    """
    K = np.zeros((2, 2, 1))
    K[:, :, 0] = np.array([[1.0, 0.0], [0.0, -1.0]])
    xi_0, xi_1 = np.array([0.0, 0.0]), np.array([1.0, 1.0])

    xi_dot = xi_1 - xi_0
    assert np.dot(xi_dot, np.dot(K[:, :, 0], xi_dot)) == pytest.approx(0.0)

    got = naive_approximate_dist(xi_0, xi_1, K)
    assert got == pytest.approx(reference_dist(xi_0, xi_1, K))
    assert got > 0.0


@pytest.mark.parametrize("exponent", range(0, 13))
def test_accuracy_is_maintained_across_the_branch_crossover(exponent):
    """Sweep c_sqr through the cutoff and demand accuracy on both sides of it.

    The chart below has `lam = 1` and `c_sqr = kappa^2`, so varying `kappa`
    walks `c_sqr / (lam + mu_00)` from 1e-2 down to 1e-26 -- straight through
    machine epsilon, where the implementation changes branch. Which branch runs
    is an implementation detail; that the answer stays right is not.

    This is the test the original defect would have failed twice over: once on
    the closed form and once, near the bottom of the sweep, on the constant
    branch that returned 0.
    """
    kappa = 1e-1 ** (exponent + 1)
    K = np.zeros((2, 2, 1))
    K[:, :, 0] = kappa * np.eye(2)
    xi_0, xi_1 = np.array([0.3, 0.0]), np.array([1.3, 0.0])

    got = naive_approximate_dist(xi_0, xi_1, K)
    want = reference_dist(xi_0, xi_1, K)
    assert got == pytest.approx(want, rel=1e-8)
    assert got >= 1.0 - 1e-12, "distance dropped below the Euclidean floor"


def test_coincident_points_are_at_distance_zero():
    """The one case that legitimately returns 0."""
    rng = np.random.default_rng(7)
    _, _, K = random_case(rng, 3, 2)
    xi = rng.normal(size=3)
    assert naive_approximate_dist(xi, xi, K) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Structural properties
# ---------------------------------------------------------------------------


def test_distance_is_symmetric():
    """Reversing the path cannot change its length.

    Independent of the quadrature check: the closed form treats its two
    arguments asymmetrically -- the integral runs from xi_0 to xi_1 and the
    primitive is evaluated from `a` to `1 + a` -- so symmetry is a real
    constraint on the algebra rather than a restatement of it.
    """
    rng = np.random.default_rng(11)
    for _ in range(50):
        xi_0, xi_1, K = random_case(rng, 3, 2)
        forward = naive_approximate_dist(xi_0, xi_1, K)
        backward = naive_approximate_dist(xi_1, xi_0, K)
        assert forward == pytest.approx(backward, rel=1e-12)


def test_curvature_only_ever_lengthens_the_path():
    """The distance is bounded below by the straight-line distance in coordinates.

    The radicand is |xi_1 - xi_0|^2 plus a sum of squares, so the result can
    never dip below |xi_1 - xi_0|. The old formula violated this routinely --
    it undershot by 15% on some draws and overshot by 109% on others, which is
    what makes a one-sided bound worth pinning separately.
    """
    rng = np.random.default_rng(13)
    for _ in range(100):
        xi_0, xi_1, K = random_case(rng, 3, 3)
        euclidean = np.linalg.norm(xi_1 - xi_0)
        assert naive_approximate_dist(xi_0, xi_1, K) >= euclidean - 1e-12


def test_distance_grows_with_curvature():
    """Scaling K up must not shorten the path.

    A monotonicity the integrand makes obvious and the closed form does not.
    """
    rng = np.random.default_rng(17)
    for _ in range(30):
        xi_0, xi_1, K = random_case(rng, 3, 2)
        dists = [naive_approximate_dist(xi_0, xi_1, s * K) for s in (0.0, 1.0, 2.0)]
        assert dists[0] <= dists[1] + 1e-12
        assert dists[1] <= dists[2] + 1e-12
