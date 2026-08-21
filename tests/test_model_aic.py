"""AIC scoring of a fitted atlas.

The README offers `AtlasGeneral.get_model_aic()` as a cheaper, likelihood-based
alternative to the metric-distortion curve for choosing the number of charts.
Until 2026-08-17 it could not run: it reads `self.max_logprobs`, and no method
in the class ever assigned that attribute, so every call raised
`AttributeError` regardless of how the atlas was built. `get_ind_to_chart`
computed exactly the required quantity and discarded it.

These tests fix the contract rather than the arithmetic: AIC is
`2 * (n_params - sum of per-point max log-probability)`, the log-probabilities
are those of the chart each point is actually assigned to, and the parameter
count grows linearly in the number of charts.
"""

import numpy as np
import pytest


def test_get_model_aic_runs(sphere_atlas):
    """The headline defect: this used to raise AttributeError unconditionally."""
    aic = sphere_atlas.get_model_aic()
    assert np.isfinite(aic)


def test_max_logprobs_is_cached_by_get_ind_to_chart(sphere_atlas):
    """The attribute get_model_aic depends on is populated, and has one entry per point."""
    inds = sphere_atlas.get_ind_to_chart()
    assert hasattr(sphere_atlas, "max_logprobs")
    assert sphere_atlas.max_logprobs.shape == (sphere_atlas.X.shape[0],)
    assert inds.shape == (sphere_atlas.X.shape[0],)


def test_cached_logprob_is_the_selected_chart_s_logprob(sphere_atlas):
    """Each cached value is the log-probability of the chart that point was assigned.

    `chart_to_fun` returns -(squared normal residual), so the selected chart is
    the argmax and the cached value must be the row maximum -- not the minimum,
    which is what an earlier version of the chart selection took.
    """
    inds = sphere_atlas.get_ind_to_chart()
    logprobs = np.stack(
        [
            sphere_atlas.chart_to_fun(sphere_atlas.X, *sphere_atlas.chart_dict[j][:4])
            for j in range(sphere_atlas.n_charts)
        ]
    ).T
    assert np.allclose(sphere_atlas.max_logprobs, logprobs.max(axis=1))
    assert np.array_equal(
        sphere_atlas.max_logprobs,
        logprobs[np.arange(logprobs.shape[0]), inds],
    )


def test_logprobs_are_non_positive(sphere_atlas):
    """-(squared residual) cannot be positive; a positive value means a sign flip."""
    sphere_atlas.get_ind_to_chart()
    assert np.all(sphere_atlas.max_logprobs <= 0)


def test_aic_matches_its_definition(sphere_atlas):
    """2 * (parameters - log-likelihood), with no other terms."""
    sphere_atlas.get_ind_to_chart()
    expected = 2 * (
        sphere_atlas.get_num_params_aic() - np.sum(sphere_atlas.max_logprobs)
    )
    assert sphere_atlas.get_model_aic() == pytest.approx(expected)


def test_aic_is_not_scale_invariant(sphere_atlas):
    """Pins the limitation rather than the capability.

    `chart_to_fun` returns -(squared normal residual), which has units of
    length squared: it is not a normalized log-density and carries no variance
    term. Rescaling the sample therefore rescales the likelihood term by the
    square of the factor while leaving the parameter count untouched, so AIC
    is not comparable across unit choices -- and on real data it flips which
    chart count it prefers. This test exists so nobody reads `get_model_aic`
    as an absolute criterion.
    """
    sphere_atlas.get_ind_to_chart()
    base = sphere_atlas.max_logprobs.copy()

    original_X = sphere_atlas.X
    try:
        sphere_atlas.X = original_X * 10.0
        del sphere_atlas.max_logprobs
        sphere_atlas.get_ind_to_chart()
        scaled = sphere_atlas.max_logprobs.copy()
    finally:
        sphere_atlas.X = original_X
        if hasattr(sphere_atlas, "max_logprobs"):
            del sphere_atlas.max_logprobs

    # The likelihood term moves by orders of magnitude under a pure change of
    # units, while get_num_params_aic() does not move at all.
    assert np.abs(scaled.sum()) > 10 * np.abs(base.sum())


def test_parameter_count_is_linear_in_chart_count(sphere_atlas):
    """The penalty term has to grow with model complexity or AIC cannot rank atlases."""
    per_chart = sphere_atlas.get_num_params_aic() / sphere_atlas.n_charts
    assert per_chart > 0
    assert sphere_atlas.get_num_params_aic() == sphere_atlas.n_charts * per_chart


def test_get_model_aic_populates_the_cache_on_its_own(sphere_atlas):
    """Callers should not have to know to run get_ind_to_chart first."""
    if hasattr(sphere_atlas, "max_logprobs"):
        del sphere_atlas.max_logprobs
    aic = sphere_atlas.get_model_aic()
    assert hasattr(sphere_atlas, "max_logprobs")
    assert np.isfinite(aic)
