"""Correctness tests for forward-Euler integration on an AtlasGeneral.

The vector field is the rotation V(x) = omega x x about the z-axis, which is
tangent to the sphere everywhere and whose exact flow is a rotation.

A note on what "correct" means here. Integrating on the atlas solves the ODE on
the *learned* manifold -- the union of the charts' quadratic surfaces -- not on
the true sphere. Those differ by the quadratic fit error, which on this fixture
is up to 0.09 in ambient distance and does **not** shrink as the step size does.
So comparing an atlas trajectory against the exact rotation of the sphere plateaus
at the fit error and tests the fit, not the integrator.

To test the integrator, these tests compare against a high-accuracy reference
solution of the same ODE *in chart coordinates*, obtained from scipy. That
isolates discretization error, and forward Euler should then show clean
first-order convergence to it.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

OMEGA = np.array([0.0, 0.0, 1.0])
CHART = 0
T_FINAL = 0.06


def _rotation_field(x):
    return np.cross(OMEGA, x)


def _start_point(atlas):
    """The chart's centerpoint, normalized onto the true sphere."""
    x_0 = atlas.chart_dict[CHART][0]
    return x_0 / np.linalg.norm(x_0)


def _chart_ode(atlas):
    """The ODE in chart coordinates that the atlas is actually integrating."""

    def f(_t, xi):
        xi = np.asarray(xi)
        x = atlas.xi_chart_to_ambient(xi, CHART)
        return atlas.ambient_vec_to_xi_prime(xi, CHART, _rotation_field(x))

    return f


def _reference_solution(atlas, t_final=T_FINAL):
    xi_0 = atlas.ingest_ambient_point_given_ind(_start_point(atlas), CHART)
    sol = solve_ivp(_chart_ode(atlas), (0.0, t_final), xi_0, rtol=1e-12, atol=1e-14)
    return sol.y[:, -1]


def _integrate(atlas, n_steps, stepsize, collect=False):
    """Run forward_euler_iter, returning the final (xi, chart) or the trajectory.

    `xi.copy()` is passed in deliberately: forward_euler_iter updates its
    argument in place (see test_atlas_general.py), and these tests should not
    depend on that.
    """
    xi = atlas.ingest_ambient_point_given_ind(_start_point(atlas), CHART)
    chart = CHART
    traj = []
    for _ in range(n_steps):
        x = atlas.xi_chart_to_ambient(xi, chart)
        xi_prime = atlas.ambient_vec_to_xi_prime(xi, chart, _rotation_field(x))
        xi, chart = atlas.forward_euler_iter(xi.copy(), chart, xi_prime, stepsize)
        if collect:
            traj.append((xi.copy(), chart))
    return traj if collect else (xi, chart)


def test_three_steps_take_the_requested_steps(sphere_atlas):
    """With no boundary crossing, each step is exactly xi + h * xi_prime.

    This is the definition of forward Euler, and it is what the chart-transition
    branch must not perturb when the iterate stays inside its domain.
    """
    atlas = sphere_atlas
    h = 0.02
    xi = atlas.ingest_ambient_point_given_ind(_start_point(atlas), CHART)
    chart = CHART
    for step in range(3):
        x = atlas.xi_chart_to_ambient(xi, chart)
        xi_prime = atlas.ambient_vec_to_xi_prime(xi, chart, _rotation_field(x))
        expected = xi + h * xi_prime
        xi, chart = atlas.forward_euler_iter(xi.copy(), chart, xi_prime, h)
        assert chart == CHART, f"step {step + 1} unexpectedly changed chart"
        np.testing.assert_allclose(xi, expected, atol=1e-14)


def test_three_steps_match_reference_solution(sphere_atlas):
    """Three steps land within one-step Euler error of the exact chart flow."""
    atlas = sphere_atlas
    xi_end, _ = _integrate(atlas, n_steps=3, stepsize=T_FINAL / 3)
    reference = _reference_solution(atlas)
    error = np.linalg.norm(xi_end - reference)
    assert error < 1e-3, f"3-step error vs reference solution was {error:.3e}"


def test_forward_euler_is_first_order(sphere_atlas):
    """Halving the step size halves the error: the method is order 1.

    A wrong sign, a mis-scaled step, or a dropped term would show up either as
    a broken ratio or as convergence to the wrong limit.
    """
    atlas = sphere_atlas
    reference = _reference_solution(atlas)

    errors = []
    for n_steps in (3, 6, 12, 24, 48):
        xi_end, _ = _integrate(atlas, n_steps, T_FINAL / n_steps)
        errors.append(np.linalg.norm(xi_end - reference))

    for coarse, fine in zip(errors, errors[1:]):
        assert 1.8 < coarse / fine < 2.2, (
            f"error ratio {coarse / fine:.3f} is not the ~2 expected of a "
            f"first-order method; errors were {errors}"
        )
    assert errors[-1] < 1e-4


def test_trajectory_stays_on_the_learned_manifold(sphere_atlas):
    """Iterates stay on the chart surface, i.e. near the true sphere.

    Tolerance is the chart's own quadratic fit error (max 0.09 on this fixture),
    not zero: the atlas trajectory follows the learned surface, and the gap
    between that and the unit sphere is a property of the fit.
    """
    atlas = sphere_atlas
    for xi, chart in _integrate(atlas, n_steps=3, stepsize=0.02, collect=True):
        x = atlas.xi_chart_to_ambient(xi, chart)
        assert abs(np.linalg.norm(x) - 1.0) < 0.1


def test_zero_velocity_is_a_fixed_point(sphere_atlas):
    """A zero tangent vector must not move the iterate."""
    atlas = sphere_atlas
    xi = atlas.ingest_ambient_point_given_ind(_start_point(atlas), CHART)
    xi_new, chart_new = atlas.forward_euler_iter(
        xi.copy(), CHART, np.zeros(atlas.d), stepsize=1.0
    )
    np.testing.assert_allclose(xi_new, xi, atol=1e-14)
    assert chart_new == CHART


@pytest.mark.parametrize("stepsize", [0.005, 0.01, 0.02])
def test_step_displacement_tracks_the_field_magnitude(sphere_atlas, stepsize):
    """Ambient displacement per step is stepsize * |v|, to first order.

    Catches a step applied in the wrong coordinates: the chart-coordinate step
    has to push through D(phi) to the right ambient distance.
    """
    atlas = sphere_atlas
    xi = atlas.ingest_ambient_point_given_ind(_start_point(atlas), CHART)
    x = atlas.xi_chart_to_ambient(xi, CHART)
    v = _rotation_field(x)
    xi_prime = atlas.ambient_vec_to_xi_prime(xi, CHART, v)
    xi_new, chart_new = atlas.forward_euler_iter(
        xi.copy(), CHART, xi_prime, stepsize
    )
    moved = np.linalg.norm(atlas.xi_chart_to_ambient(xi_new, chart_new) - x)
    expected = stepsize * np.linalg.norm(v)
    assert abs(moved - expected) < 0.05 * expected
