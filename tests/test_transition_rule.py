"""Behavior of the MVEE-depth transition rule used by forward_euler_iter.

The tests in test_forward_euler.py check that a single step is the right step.
These check the other half: that the chart the iterate is carried in stays
appropriate as it travels, over trajectories long enough to leave the chart it
started in.

The instrument throughout is a closed loop. Integrating V(x) = omega x x once
around the sphere, the exact flow returns to its starting point, so the distance
between the endpoint and the start is the whole accumulated error, with no
reference solution needed. Crucially it does not go to zero as the step shrinks
unless the chart bookkeeping is right -- error from mishandled transitions is
paid per crossing, so a rule that crosses more often as the step shrinks gets
worse under refinement rather than better. That is the failure this rule exists
to prevent, and the reason these tests sweep the step size rather than fixing it.
"""

import numpy as np
import pytest

OMEGA = np.array([0.0, 0.0, 1.0])


def _rotation_field(x):
    return np.cross(OMEGA, x)


def _start_point(atlas):
    x_0 = atlas.chart_dict[0][0]
    return x_0 / np.linalg.norm(x_0)


def _revolution(atlas, n_steps, naive=False, **kwargs):
    """Integrate one full revolution; report the closed-loop error.

    Returns the endpoint-to-start distance, the number of chart transitions,
    and the largest deviation of the trajectory from the unit sphere.
    """
    xi, chart = atlas.ingest_ambient_point(_start_point(atlas))
    x_start = atlas.xi_chart_to_ambient(xi, chart)
    stepsize = 2 * np.pi / n_steps

    n_transitions = 0
    off_sphere = 0.0
    for _ in range(n_steps):
        x = atlas.xi_chart_to_ambient(xi, chart)
        off_sphere = max(off_sphere, abs(np.linalg.norm(x) - 1.0))
        xi_prime = atlas.ambient_vec_to_xi_prime(
            xi, chart, _rotation_field(x), naive=naive
        )
        chart_before = chart
        xi, chart = atlas.forward_euler_iter(xi, chart, xi_prime, stepsize, **kwargs)
        n_transitions += int(chart != chart_before)

    x_end = atlas.xi_chart_to_ambient(xi, chart)
    return np.linalg.norm(x_end - x_start), n_transitions, off_sphere


# ---------------------------------------------------------------------------
# The rule itself
# ---------------------------------------------------------------------------


def _would_switch(atlas, xi, chart, xi_prime, stepsize, margin=0.0):
    """Reimplementation of the rule, used to predict what the method should do."""
    x = atlas.xi_chart_to_ambient(xi + stepsize * xi_prime, chart)
    best, violations = atlas.deepest_chart(x)
    if best == chart or violations[best] >= violations[chart] - margin:
        return chart
    x_best = atlas.xi_chart_to_ambient(
        atlas.ingest_ambient_point_given_ind(x, best), best
    )
    if atlas.mvee_violation(x_best, best) < atlas.mvee_violation(x_best, chart):
        return best
    return chart


def test_no_transition_while_the_current_chart_is_deepest(sphere_atlas):
    """A step landing well inside the current domain must not change chart.

    Without this, an atlas would pay handoff error on steps that had no reason
    to hand anything off.
    """
    atlas = sphere_atlas
    rng = np.random.default_rng(21)
    for chart in range(atlas.n_charts):
        for _ in range(20):
            xi = 0.2 * rng.normal(size=atlas.d)
            x = atlas.xi_chart_to_ambient(xi, chart)
            best, violations = atlas.deepest_chart(x)
            if best != chart and violations[best] < violations[chart]:
                continue  # legitimately another chart's territory
            _, chart_new = atlas.forward_euler_iter(
                xi, chart, 1e-3 * rng.normal(size=atlas.d)
            )
            assert chart_new == chart


def test_the_rule_agrees_with_the_depth_ranking_it_is_built_on(sphere_atlas):
    """Whether the chart changes must be exactly what the violations say.

    Checked at the point the step actually reaches -- which is not the point the
    caller aimed at, since a chart map does not reproduce a foreign chart's
    center when handed its coordinates -- so this is a statement about the rule,
    not about the geometry of the fixture.
    """
    atlas = sphere_atlas
    rng = np.random.default_rng(23)
    switched = 0
    for chart in range(atlas.n_charts):
        for _ in range(60):
            xi = 0.5 * rng.normal(size=atlas.d)
            xi_prime = rng.normal(size=atlas.d)
            stepsize = 0.3

            expected = _would_switch(atlas, xi, chart, xi_prime, stepsize)
            _, chart_new = atlas.forward_euler_iter(xi, chart, xi_prime, stepsize)
            assert chart_new == expected
            switched += int(chart_new != chart)
    assert switched > 0, "fixture produced no transitions at all"


def test_transition_preserves_the_ambient_point(sphere_atlas):
    """A handoff must re-express the point, not relocate it.

    Restricted to points the integrator could actually be at -- on or near the
    learned surface -- because far outside every domain the charts' quadratics
    are extrapolations that genuinely disagree, and a handoff there moves the
    point by however much they differ. The residual that remains is the atlas
    discrepancy between the two charts, a property of the fit rather than of the
    transition; what must not happen is a gross jump of the kind a wrong
    coordinate convention produces.
    """
    atlas = sphere_atlas
    rng = np.random.default_rng(22)
    checked = 0
    worst = 0.0
    for chart in range(atlas.n_charts):
        for _ in range(60):
            xi = 0.6 * rng.normal(size=atlas.d)
            xi_prime = rng.normal(size=atlas.d)
            x_before = atlas.xi_chart_to_ambient(xi + 0.15 * xi_prime, chart)
            if atlas.mvee_violation(x_before, chart) > 0.5:
                continue  # a wild extrapolation, not a state in transit
            xi_new, chart_new = atlas.forward_euler_iter(xi, chart, xi_prime, 0.15)
            if chart_new == chart:
                continue
            x_after = atlas.xi_chart_to_ambient(xi_new, chart_new)
            worst = max(worst, np.linalg.norm(x_after - x_before))
            checked += 1
    assert checked > 10, "fixture produced too few transitions to test"
    assert worst < 0.15, f"largest handoff displacement was {worst:.4f}"


def test_an_accepted_transition_is_not_immediately_reversible(sphere_atlas):
    """The property the self-consistency test exists to guarantee.

    After a handoff the receiving chart must still be the deeper of the two at
    the point it actually produced, not merely at the point it was handed.
    Otherwise the next step switches straight back and the iterate pays a
    discrepancy in each direction indefinitely.
    """
    atlas = sphere_atlas
    rng = np.random.default_rng(24)
    checked = 0
    for chart in range(atlas.n_charts):
        for _ in range(60):
            xi = 0.5 * rng.normal(size=atlas.d)
            xi_prime = rng.normal(size=atlas.d)
            xi_new, chart_new = atlas.forward_euler_iter(xi, chart, xi_prime, 0.3)
            if chart_new == chart:
                continue
            x_new = atlas.xi_chart_to_ambient(xi_new, chart_new)
            assert atlas.mvee_violation(x_new, chart_new) < atlas.mvee_violation(
                x_new, chart
            ), "the chart just handed to is already losing at the point it produced"
            checked += 1
    assert checked > 10, "fixture produced too few transitions to test"


def test_transitions_that_would_reverse_are_refused(sphere_atlas):
    """The test must actually reject something, or it is not doing any work.

    Rejections need a step small enough that the switch commits on a depth
    advantage comparable to the discrepancy, which is the regime the guard
    exists for; at coarse steps every proposal is durable and none are refused.
    """
    atlas = sphere_atlas
    rng = np.random.default_rng(25)
    refused = proposed = 0
    for chart in range(atlas.n_charts):
        for _ in range(400):
            xi = 0.7 * rng.normal(size=atlas.d)
            xi_prime = rng.normal(size=atlas.d)
            x_end = atlas.xi_chart_to_ambient(xi + 1e-3 * xi_prime, chart)
            best, violations = atlas.deepest_chart(x_end)
            if best == chart or violations[best] >= violations[chart]:
                continue
            proposed += 1
            _, chart_new = atlas.forward_euler_iter(xi, chart, xi_prime, 1e-3)
            refused += int(chart_new == chart)
    assert proposed > 0
    assert refused > 0, (
        "no proposed transition was ever refused; the self-consistency test is "
        "inert on this fixture and would not catch a regression"
    )


def test_margin_remains_available_as_an_extra_floor(sphere_atlas):
    """The fixed margin is kept, defaulting to 0, on top of the exact test.

    A large margin suppresses transitions but cannot abolish them: holding a
    chart past the point where a neighbor fits better sends the iterate further
    outside its own domain, which raises its violation without bound, so any
    finite margin is eventually exceeded.
    """
    atlas = sphere_atlas
    _, unmargined, _ = _revolution(atlas, 400, margin=0.0)
    _, margined, _ = _revolution(atlas, 400, margin=10.0)
    assert 0 < margined < unmargined


# ---------------------------------------------------------------------------
# Closed-loop behavior
# ---------------------------------------------------------------------------


def test_one_revolution_returns_to_its_starting_point(sphere_atlas):
    """The whole point: integrate a closed orbit and come back to the start.

    The tolerance is set by the charts' own fit error -- the trajectory follows
    the learned surface, which sits up to 0.025 off the unit sphere here -- not
    by the integrator.
    """
    error, n_transitions, off_sphere = _revolution(sphere_atlas, 400)
    assert error < 0.1, f"closed-loop error {error:.4f} after 400 steps"
    assert n_transitions < 20, (
        f"{n_transitions} transitions in one revolution across "
        f"{sphere_atlas.n_charts} charts; the rule is thrashing"
    )
    assert off_sphere < 0.05


def test_refinement_does_not_increase_the_error(sphere_atlas):
    """Smaller steps must not make the answer worse.

    This is the regression that matters. Under the old boundary-exit trigger the
    crossing count scaled with the step count (353 crossings at 400 steps, 1411
    at 1600) and the error grew with refinement instead of settling. Here the
    error must fall to the fit-error floor and stay there.
    """
    errors, transitions = [], []
    for n_steps in (200, 400, 1600, 6400):
        error, n_transitions, _ = _revolution(sphere_atlas, n_steps)
        errors.append(error)
        transitions.append(n_transitions)

    assert errors[-1] < errors[0], (
        f"refining the step made the trajectory worse: {errors}"
    )
    for coarse, fine in zip(errors, errors[1:]):
        assert fine < coarse + 0.01, f"error grew under refinement: {errors}"
    assert max(transitions) < 20, (
        f"transition count is tracking the step count: {transitions}"
    )


def test_transition_count_is_set_by_the_geometry_not_the_step_size(sphere_atlas):
    """Crossings must count how many charts the orbit passes through.

    A latitude circle over an 8-chart atlas crosses a handful of charts, and
    that number is a fact about the path and the atlas. If it moves with the
    step size, the iterate is re-deciding rather than travelling.
    """
    counts = [_revolution(sphere_atlas, n)[1] for n in (400, 1600, 6400, 25600)]
    assert max(counts) - min(counts) <= 2, (
        f"transition count varied with step size: {counts}"
    )


@pytest.mark.parametrize("naive", [False, True])
def test_stable_at_step_sizes_below_the_atlas_discrepancy(sphere_atlas, naive):
    """The regime the margin exists for.

    Once a step moves the iterate less than a handoff does, an unmargined rule
    can undo each switch on the following step and thrash. Both velocity
    conversions have to survive this, since the naive one hits the regime first.
    """
    error, n_transitions, _ = _revolution(sphere_atlas, 25600, naive=naive)
    assert n_transitions < 20, f"{n_transitions} transitions at 25600 steps"
    assert error < 0.1, f"closed-loop error {error:.4f} at 25600 steps"
