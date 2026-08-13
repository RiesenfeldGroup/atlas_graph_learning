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
            if best != chart and violations[best] < violations[chart] - 1e-2:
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

            x_end = atlas.xi_chart_to_ambient(xi + stepsize * xi_prime, chart)
            best, violations = atlas.deepest_chart(x_end)
            expected = (
                best
                if best != chart and violations[best] < violations[chart] - 1e-2
                else chart
            )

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


def test_zero_margin_is_accepted_and_switches_more_readily(sphere_atlas):
    """margin=0 recovers the plain 'any strict improvement' rule.

    Kept reachable because the margin is an empirical robustness choice rather
    than part of the definition of the rule.
    """
    atlas = sphere_atlas
    _, strict, _ = _revolution(atlas, 400, margin=0.0)
    _, margined, _ = _revolution(atlas, 400, margin=1e-2)
    assert strict >= margined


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
