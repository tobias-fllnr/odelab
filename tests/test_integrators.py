"""Baseline tests for the odelab integrators. These should all pass."""

import numpy as np
import pytest

from odelab.integrators import euler_step, integrate, rk4_step
from odelab.problems import analytic_decay, exponential_decay


def test_euler_step_advances_linearly():
    # dy/dt = 2  =>  one step of size 0.5 adds 1.0
    f = lambda t, y: 2.0
    assert euler_step(f, 0.0, 5.0, 0.5) == 5.0 + 0.5 * 2.0


def test_integrate_preserves_initial_condition():
    f = exponential_decay(k=1.0)
    t, y = integrate(f, y0=3.0, t0=0.0, t1=1.0, n_steps=10)
    assert t[0] == 0.0
    assert y[0] == 3.0
    assert len(t) == len(y) == 11


def test_integrate_matches_analytic_decay():
    y0, k = 1.0, 1.0
    t, y = integrate(exponential_decay(k), y0, 0.0, 2.0, n_steps=2000)
    exact = analytic_decay(t, y0, k)
    assert np.max(np.abs(y - exact)) < 1e-2


def test_euler_is_first_order():
    # Doubling the number of steps should roughly halve the error (order ~1).
    y0, k = 1.0, 1.0
    err = {}
    for n in (100, 200):
        t, y = integrate(exponential_decay(k), y0, 0.0, 1.0, n_steps=n)
        err[n] = np.max(np.abs(y - analytic_decay(t, y0, k)))
    ratio = err[100] / err[200]
    assert 1.7 < ratio < 2.3


def test_rk4_step_matches_known_formula():
    # Constant RHS: RK4 reduces to y + dt * f, same as Euler for this case.
    f_const = lambda t, y: 2.0
    assert rk4_step(f_const, 0.0, 5.0, 0.5) == 5.0 + 0.5 * 2.0

    # Linear RHS dy/dt = y: hand-computed k1..k4 for t=0.0, y=1.0, dt=0.1.
    f_linear = lambda t, y: y
    k1 = 1.0
    k2 = 1.0 + 0.05 * k1
    k3 = 1.0 + 0.05 * k2
    k4 = 1.0 + 0.1 * k3
    expected = 1.0 + (0.1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    assert rk4_step(f_linear, 0.0, 1.0, 0.1) == pytest.approx(expected)


def test_integrate_with_rk4_preserves_initial_condition():
    f = exponential_decay(k=1.0)
    t, y = integrate(f, y0=3.0, t0=0.0, t1=1.0, n_steps=10, method=rk4_step)
    assert t[0] == 0.0
    assert y[0] == 3.0
    assert len(t) == len(y) == 11


def test_integrate_matches_analytic_decay_rk4():
    y0, k = 1.0, 1.0
    t, y = integrate(exponential_decay(k), y0, 0.0, 2.0, n_steps=2000, method=rk4_step)
    exact = analytic_decay(t, y0, k)
    assert np.max(np.abs(y - exact)) < 1e-8


def test_rk4_is_fourth_order():
    # Doubling the number of steps should shrink the error by ~2**4 = 16x.
    y0, k = 1.0, 1.0
    err = {}
    for n in (20, 40):
        t, y = integrate(exponential_decay(k), y0, 0.0, 1.0, n_steps=n, method=rk4_step)
        err[n] = np.max(np.abs(y - analytic_decay(t, y0, k)))
    ratio = err[20] / err[40]
    assert 10 < ratio < 20
