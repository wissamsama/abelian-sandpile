"""Numerical checks of the results proved in the report."""

import numpy as np
import pytest

from sandpile import (
    add_grain,
    count_spanning_trees,
    group_sum,
    identity,
    is_recurrent,
    recurrent_configurations,
    stabilize,
    stable_configurations,
    toppling_matrix,
)

SMALL_BOXES = [(1,), (2,), (5,), (8,), (2, 2), (2, 3), (3, 3), (2, 2, 1), (3, 1, 1)]


def as_key(eta):
    return tuple(np.asarray(eta).ravel())


def test_one_dimensional_recurrent_set():
    """Crazy office: recurrent configurations have at most one site at height 1."""
    n = 6
    recurrent = recurrent_configurations((n,))
    assert len(recurrent) == n + 1
    assert all((eta == 1).sum() <= 1 for eta in recurrent)


@pytest.mark.parametrize("shape", SMALL_BOXES)
def test_number_of_recurrent_configurations_is_det_delta(shape):
    """|R| = det(Delta) = number of rooted spanning trees (matrix-tree theorem)."""
    assert len(recurrent_configurations(shape)) == count_spanning_trees(shape)


@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 2, 1)])
def test_addition_operators_permute_recurrent_set(shape):
    """Each a_x is a bijection of R, so the uniform measure on R is stationary."""
    recurrent = {as_key(eta) for eta in recurrent_configurations(shape)}
    for site in np.ndindex(shape):
        image = {as_key(add_grain(np.array(key).reshape(shape), site)[0]) for key in recurrent}
        assert image == recurrent


@pytest.mark.parametrize("shape", [(4,), (2, 3), (3, 3), (2, 2, 2)])
def test_abelian_property(shape):
    """a_x a_y = a_y a_x on random stable configurations."""
    rng = np.random.default_rng(0)
    two_d = 2 * len(shape)
    sites = list(np.ndindex(shape))
    for _ in range(50):
        eta = rng.integers(1, two_d + 1, size=shape)
        x, y = (sites[i] for i in rng.choice(len(sites), size=2))
        xy = add_grain(add_grain(eta, y)[0], x)[0]
        yx = add_grain(add_grain(eta, x)[0], y)[0]
        np.testing.assert_array_equal(xy, yx)


@pytest.mark.parametrize("shape", [(7,), (6, 5), (4, 4, 3)])
def test_toppling_numbers_solve_linear_system(shape):
    """eta - Delta n = stab(eta), with n the vector of toppling numbers."""
    rng = np.random.default_rng(1)
    eta = rng.integers(1, 4 * len(shape) * 3, size=shape)
    stable, n = stabilize(eta)
    delta = toppling_matrix(shape)
    np.testing.assert_array_equal(eta.ravel() - delta @ n.ravel(), stable.ravel())


@pytest.mark.parametrize("shape", [(5,), (2, 3), (3, 3), (16, 16)])
def test_identity_is_neutral(shape):
    e = identity(shape)
    assert is_recurrent(e)
    rng = np.random.default_rng(2)
    two_d = 2 * len(shape)
    for _ in range(20):
        # A configuration above z_max is recurrent after stabilization.
        eta = stabilize(rng.integers(two_d, 3 * two_d, size=shape))[0]
        assert is_recurrent(eta)
        np.testing.assert_array_equal(group_sum(e, eta), eta)


@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 2, 1)])
def test_batched_and_single_burning_agree(shape):
    batched = {as_key(eta) for eta in recurrent_configurations(shape)}
    single = {as_key(eta) for eta in stable_configurations(shape) if is_recurrent(eta)}
    assert batched == single


def test_maximal_configuration_is_recurrent_and_minimal_is_not():
    shape = (4, 4)
    assert is_recurrent(np.full(shape, 4))
    assert not is_recurrent(np.ones(shape, dtype=int))


def test_heights_below_one_are_rejected():
    with pytest.raises(ValueError):
        stabilize(np.zeros((2, 2), dtype=int))
