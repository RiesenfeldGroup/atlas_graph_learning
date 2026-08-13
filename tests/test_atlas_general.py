"""Round-trip property tests for AtlasGeneral.

These pin down the three invariants that any chart-based atlas has to satisfy:

  1. chart coordinates round-trip:  ingest(emit(xi)) == xi
  2. chart selection returns the best-fitting chart
  3. a chart transition does not move the point it is transporting

(1) and (2) are regression tests for two defects found in Aug 2026, both of
which had been present since the earliest version of this module:

  * `identify_chart` / `get_ind_to_chart` took `argmin` of a log-probability
    (`chart_to_fun` returns -(squared normal residual), so larger is better),
    and therefore returned the *worst*-fitting chart.
  * `ingest_ambient_point_given_ind` computed `x_0 - x` where every other
    method uses `x - x_0`, reflecting each ingested point through its chart
    origin.

Composed, the two sent a point on the unit sphere roughly to its antipode on
every chart transition.
"""

import numpy as np
import pytest

from conftest import N_CHARTS, sample_exit_points, sample_in_domain


# ---------------------------------------------------------------------------
# 1. Coordinate round-trip
# ---------------------------------------------------------------------------


def test_chart_coordinate_round_trip(sphere_atlas):
    """emit then ingest is the identity on each chart's own coordinates.

    Exact up to floating point: xi_chart_to_ambient adds L @ xi + M @ h(xi),
    and L.T @ M == 0, so L.T @ (x - x_0) recovers xi with no residual.
    """
    rng = np.random.default_rng(1)
    for chart in range(N_CHARTS):
        for xi in sample_in_domain(sphere_atlas, chart, 25, rng):
            x = sphere_atlas.xi_chart_to_ambient(xi, chart)
            xi_back = sphere_atlas.ingest_ambient_point_given_ind(x, chart)
            np.testing.assert_allclose(xi_back, xi, atol=1e-10)


def test_ingest_preserves_sign_of_displacement(sphere_atlas):
    """A point displaced along +L[:, 0] must ingest to a positive coordinate.

    Sharper than the round-trip test: it fails for a sign error even if some
    other convention were changed to compensate.
    """
    for chart in range(N_CHARTS):
        x_0, L = sphere_atlas.chart_dict[chart][0], sphere_atlas.chart_dict[chart][1]
        for axis in range(sphere_atlas.d):
            x = x_0 + 0.1 * L[:, axis]
            xi = sphere_atlas.ingest_ambient_point_given_ind(x, chart)
            assert xi[axis] > 0, (
                f"chart {chart}: displacement along +L[:, {axis}] ingested to "
                f"{xi[axis]:.4f}; the chart coordinates are reflected"
            )
            np.testing.assert_allclose(xi[axis], 0.1, atol=1e-10)


def test_chart_origin_ingests_to_zero(sphere_atlas):
    """The chart's own centerpoint sits at the origin of its coordinates."""
    for chart in range(N_CHARTS):
        x_0 = sphere_atlas.chart_dict[chart][0]
        xi = sphere_atlas.ingest_ambient_point_given_ind(x_0, chart)
        np.testing.assert_allclose(xi, np.zeros(sphere_atlas.d), atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Chart selection
# ---------------------------------------------------------------------------


def _logprobs(atlas, x):
    X = x.reshape(1, atlas.D)
    return np.array(
        [
            atlas.chart_to_fun(X, *atlas.chart_dict[j][:4])[0]
            for j in range(atlas.n_charts)
        ]
    )


def test_identify_chart_returns_best_fitting_chart(sphere_atlas):
    """identify_chart maximizes chart_to_fun, i.e. minimizes normal residual."""
    rng = np.random.default_rng(2)
    for chart in range(N_CHARTS):
        for xi in sample_in_domain(sphere_atlas, chart, 15, rng):
            x = sphere_atlas.xi_chart_to_ambient(xi, chart)
            assert int(sphere_atlas.identify_chart(x)) == int(
                np.argmax(_logprobs(sphere_atlas, x))
            )


def test_emitted_point_identifies_to_its_emitting_chart(sphere_atlas):
    """A point emitted by chart i must be claimed by chart i.

    phi_i(xi) satisfies chart i's quadratic model exactly, so its normal
    residual under chart i is identically zero and no chart can beat it. This
    is the sharpest available check on the argmin/argmax direction: under the
    old `argmin` it returned whichever chart fit *worst*.

    Note the chart's own centerpoint is deliberately not used here: phi_i(0)
    carries the fit's constant term, so x_0 has a nonzero residual under its
    own chart and a neighboring chart may legitimately fit it better.
    """
    rng = np.random.default_rng(6)
    for chart in range(N_CHARTS):
        for xi in sample_in_domain(sphere_atlas, chart, 15, rng):
            x = sphere_atlas.xi_chart_to_ambient(xi, chart)
            assert int(sphere_atlas.identify_chart(x)) == chart


def test_get_ind_to_chart_agrees_with_identify_chart(sphere_atlas):
    """The vectorized chart assignment matches the per-point one."""
    inds = sphere_atlas.get_ind_to_chart()
    assert inds.shape == (sphere_atlas.X.shape[0],)
    for row in range(0, sphere_atlas.X.shape[0], 37):  # subsample; identify_chart is O(n_charts)
        assert int(inds[row]) == int(sphere_atlas.identify_chart(sphere_atlas.X[row, :]))


def test_ingest_ambient_point_round_trips_through_chosen_chart(sphere_atlas):
    """ingest_ambient_point returns coordinates that re-emit the same point.

    This is the end-to-end version of the two regressions above: it exercises
    chart selection and coordinate conversion together, which is exactly what
    `transition_map` does.
    """
    rng = np.random.default_rng(3)
    for chart in range(N_CHARTS):
        for xi in sample_in_domain(sphere_atlas, chart, 15, rng):
            x = sphere_atlas.xi_chart_to_ambient(xi, chart)
            xi_new, chart_new = sphere_atlas.ingest_ambient_point(x)
            x_back = sphere_atlas.xi_chart_to_ambient(xi_new, chart_new)
            np.testing.assert_allclose(x_back, x, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. Transitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["sphere_atlas", "sphere_atlas_brute"])
def test_transition_preserves_ambient_point(fixture, request):
    """Handing a point to another chart must not move it in ambient space.

    The residual after a transition is the new chart's normal-fit error at that
    point, i.e. the atlas discrepancy across that edge. On this 8-chart sphere
    it stays well under the 0.94 gap between the two closest chart centers, so
    a transition can never be confused with a jump to a different region.

    Run for both chart-selection paths: by fit residual, and via the dense mesh
    (`identify_chart_from_brute=True`, the configuration the dynamo experiments
    use).

    The tolerance is 0.45 rather than the 0.25 that held before
    `construct_boundary_fun` was corrected, and the loosening is a property of
    the test population rather than a regression. `sample_exit_points` returns
    points at the first boundary crossing, and that crossing used to fire at
    about 0.88 of the true Mahalanobis radius, so the points handed over were
    still well inside their own domain and close to their chart center. They now
    sit at the true boundary, which is further out and genuinely harder to hand
    off. Measured end to end the correction is a large improvement, not a
    degradation: integrating a full revolution of V(x) = omega x x with the
    boundary-triggered stepper drops the closed-loop error from 1.6754 to 0.1019
    and the transition count from 353 to 76.
    """
    atlas = request.getfixturevalue(fixture)
    rng = np.random.default_rng(4)
    displacements = []
    for chart in range(N_CHARTS):
        for xi in sample_exit_points(atlas, chart, 20, rng):
            x_before = atlas.xi_chart_to_ambient(xi, chart)
            xi_new, chart_new = atlas.transition_map(xi.copy(), chart)
            x_after = atlas.xi_chart_to_ambient(xi_new, chart_new)
            displacements.append(np.linalg.norm(x_after - x_before))

    displacements = np.array(displacements)
    assert displacements.max() < 0.45, (
        f"a transition moved a point by up to {displacements.max():.4f} in "
        "ambient space"
    )
    # The tail is what the tolerance above admits; the bulk should stay small,
    # and a rule that started handing points to far-away charts would show up
    # here well before it showed up in the maximum.
    assert np.median(displacements) < 0.20, (
        f"median transition displacement was {np.median(displacements):.4f}"
    )


@pytest.mark.parametrize("fixture", ["sphere_atlas", "sphere_atlas_brute"])
def test_transition_always_leaves_the_current_chart(fixture, request):
    """transition_map is called only after the current chart is disqualified.

    So it must never hand the point back to the chart it was given. Before the
    exclusion was added this failed on both paths: on the residual path always
    (phi_i(xi) scores zero under chart i by construction), and on the mesh path
    for 89% of exit points, whose nearest mesh point still belonged to the
    chart being left.
    """
    atlas = request.getfixturevalue(fixture)
    rng = np.random.default_rng(8)
    for chart in range(N_CHARTS):
        for xi in sample_exit_points(atlas, chart, 15, rng):
            _, chart_new = atlas.transition_map(xi.copy(), chart)
            assert chart_new != chart


@pytest.mark.xfail(
    strict=True,
    reason="forward_euler_iter does `xi += stepsize * xi_prime`, updating the "
    "caller's array in place. Left as-is pending a decision, since callers in "
    "the notebooks may rely on the current behavior.",
)
def test_forward_euler_does_not_mutate_its_input(sphere_atlas_brute):
    """forward_euler_iter must not write through its `xi` argument.

    `xi += stepsize * xi_prime` updates in place, so a caller that keeps a
    reference to the starting point silently has it changed underneath.
    """
    atlas = sphere_atlas_brute
    xi = np.array([0.05, 0.05])
    xi_original = xi.copy()
    atlas.forward_euler_iter(xi, 0, np.array([0.01, 0.0]), stepsize=1.0)
    np.testing.assert_array_equal(
        xi, xi_original, err_msg="forward_euler_iter mutated its xi argument"
    )


# ---------------------------------------------------------------------------
# Known gaps, documented as strict xfails so they flip to failures once fixed
# ---------------------------------------------------------------------------


def test_points_outside_every_domain_are_still_well_approximated(sphere_atlas):
    """The design invariant for near-but-not-quite-overlapping charts.

    Chart domains are deliberately close to overlapping without doing so, so a
    point is *not* required to lie in any MVEE. What is required is that some
    nearby chart's quadratic still models it about as well as it models the
    points that do lie inside a domain. If that ever stopped holding, the gaps
    between domains would have become real holes in the representation.

    (The points that fall outside every domain are mostly each MVEE's own
    contact points, which sit at Mahalanobis radius exactly 1.)
    """
    atlas = sphere_atlas
    X = atlas.X
    residuals = np.stack(
        [
            np.sqrt(-atlas.chart_to_fun(X, *atlas.chart_dict[j][:4]))
            for j in range(atlas.n_charts)
        ]
    ).T
    best = residuals.min(axis=1)

    q = np.stack(
        [
            np.einsum("ij,jk,ik->i", X, atlas.chart_dict[j][4], X)
            + X @ atlas.chart_dict[j][5]
            + atlas.chart_dict[j][6]
            for j in range(atlas.n_charts)
        ]
    ).T
    covered = (q < 0).any(axis=1)

    assert np.percentile(best, 95) < 0.05, (
        f"95th-percentile best-chart residual is {np.percentile(best, 95):.4f}; "
        "the charts no longer approximate the data closely"
    )
    if (~covered).any():
        median_out = float(np.median(best[~covered]))
        median_in = float(np.median(best[covered]))
        assert median_out < 3 * median_in, (
            f"points outside every domain are fit far worse (median "
            f"{median_out:.4f}) than points inside one (median {median_in:.4f}); "
            "the inter-chart gaps have become real holes"
        )


def test_identified_chart_is_geometrically_nearby(sphere_atlas):
    """Selection by fit residual must not hand a point to a distant chart.

    A far-off chart whose normal space happens to align could in principle
    score well by accident. It should not: the chosen chart is expected to be
    one of the closest few by centerpoint distance.
    """
    from sklearn.metrics.pairwise import euclidean_distances

    atlas = sphere_atlas
    centers = np.stack([atlas.chart_dict[j][0] for j in range(atlas.n_charts)])
    ranks = np.argsort(np.argsort(euclidean_distances(atlas.X, centers), axis=1), axis=1)
    chosen = np.array([int(atlas.identify_chart(x)) for x in atlas.X])
    rank_of_chosen = ranks[np.arange(len(atlas.X)), chosen]
    assert (rank_of_chosen < 4).mean() > 0.95, (
        "the residual criterion is selecting geometrically distant charts: "
        f"only {(rank_of_chosen < 4).mean() * 100:.0f}% are among the 4 nearest"
    )


def test_far_out_of_domain_point_is_handed_off(sphere_atlas):
    """Even a badly extrapolated iterate gets released to another chart.

    Regression for the degeneracy that made transition_map a no-op: a point at
    xi = (1.5, 1.5) extrapolates to ambient norm 2.586 on a *unit* sphere and
    was still claimed by the chart that emitted it.
    """
    atlas = sphere_atlas
    handed_off = 0
    for chart in range(N_CHARTS):
        for radius in (1.0, 1.5, 2.0):
            xi = np.array([radius, radius])
            if atlas.boundary_fun_dict[chart](xi) < 0:
                continue  # still inside; nothing to transition out of
            _, chart_new = atlas.transition_map(xi.copy(), chart)
            handed_off += chart_new != chart
    assert handed_off > 0, "no out-of-domain point was ever handed to another chart"


# ---------------------------------------------------------------------------
# 4. The chart domain is the ellipsoid pulled back through the chart map
# ---------------------------------------------------------------------------


def test_boundary_fun_is_the_mvee_evaluated_at_the_chart_image(sphere_atlas):
    """boundary_fun(xi) must equal q(phi(xi)) for the chart's own ellipsoid.

    This is the defining property of the domain test, and it did not hold:
    `construct_boundary_fun` built its quadratic part from `h_mat[1:, :].T`,
    dropping the constant row of the fit, while `xi_chart_to_ambient` applies
    the whole of `h_mat`. The domain test was therefore evaluated at
    `phi(xi) - M @ h_mat[0]`, a point displaced by 0.10 to 0.13 on a *unit*
    sphere.

    The consequence was a domain test biased toward declaring points outside:
    at the first boundary crossing the iterate was still at only ~0.88 of the
    true Mahalanobis radius, so 93% of the points `boundary_fun` rejected were
    in fact strictly inside the chart's own MVEE. Transitions fired while the
    point still belonged where it was, which is precisely when no neighbouring
    chart is yet a better home for it.
    """
    atlas = sphere_atlas
    rng = np.random.default_rng(11)
    worst = 0.0
    for chart in range(N_CHARTS):
        _, _, _, _, A, b, c = atlas.chart_dict[chart]
        for xi in 0.7 * rng.normal(size=(60, atlas.d)):
            x = atlas.xi_chart_to_ambient(xi, chart)
            expected = float(x @ A @ x + b @ x + c)
            worst = max(worst, abs(atlas.boundary_fun_dict[chart](xi) - expected))
    assert worst < 1e-10, (
        f"boundary_fun disagrees with its own MVEE by up to {worst:.3e}; the "
        "domain test is not being evaluated at the chart image"
    )


def test_every_chart_contributes_a_substantial_mesh(sphere_atlas):
    """Each chart must enumerate a real neighbourhood, not a single point.

    Regression for the failure mode that correcting `construct_boundary_fun`
    introduces if the enumeration is left seeded at the chart origin. The
    origin is routinely *outside* its own corrected domain: the MVEE is thin in
    the normal directions, so the fitted surface only dips inside the ellipsoid
    away from the origin, deepest around |xi| ~ 0.5. Seeding the flood fill at
    zero therefore expanded nothing and five of these eight charts collapsed to
    a one-point mesh, silently gutting the dense graph rather than failing.
    """
    atlas = sphere_atlas
    sizes = [
        atlas.sample_uniformly_from_chart_by_ind(chart, eps=0.15).shape[0]
        for chart in range(N_CHARTS)
    ]
    assert min(sizes) > 20, f"a chart enumerated only {min(sizes)} mesh points: {sizes}"


def test_interior_seed_is_inside_the_domain(sphere_atlas):
    """The seed handed to the flood fill has to satisfy the domain test itself.

    Also pins the cheap case: where the origin is already interior, it is
    returned unchanged, so charts that never had this problem enumerate exactly
    the region they enumerated before.
    """
    atlas = sphere_atlas
    eps = 0.15
    for chart in range(N_CHARTS):
        seed = atlas.find_interior_grid_seed(chart, eps)
        assert atlas.boundary_fun_dict[chart](eps * seed) < 0, (
            f"seed for chart {chart} is outside its own domain"
        )
        if atlas.boundary_fun_dict[chart](np.zeros(atlas.d)) < 0:
            np.testing.assert_array_equal(seed, np.zeros(atlas.d))
