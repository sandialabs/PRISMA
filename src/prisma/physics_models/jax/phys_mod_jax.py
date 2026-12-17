from functools import partial
import jax
from jax import Array
from jax import jit
import jax.numpy as jnp
from numbers import Real
from scipy import constants as const

from .phys_mod_jax_lib import beem_approx_j, Ibeem_point_j


@jit
def beem_approx_f_j(x: Array, w: Array) -> Array:
    """
    Compute list-vectorized parameterized BEEM equation.

    Parameters
    ----------
    x
        Bias voltage inputs
    w
        Model parameters

    Returns
    -------
    BEEM current outputs
    """
    return beem_approx_j(x, w[0], w[1], w[2])


@partial(jit, static_argnames='trapezoid_res')
def beem_integral_f_vector_j(x: Array, w: Array,
                             It: Real = 10000,
                             trapezoid_res: int = 100) -> Real:
    '''
    Vectorized parameterized integral BEEM equation

    Parameters
    ----------
    x
        Scalar point of vt tip voltage
    w
        Parameters to learn Ioff, vb, R
    It
        tunnel current in pA
    trapezoid_res
        number of elements to use for trapezoid rule numerical integration

    Returns
    -------
    BEEM current in pA
    '''

    v = x
    Ioff = w[0]
    vb = w[1]
    R = w[2]

    kB = const.physical_constants['Boltzmann constant in eV/K'][0]
    T = 300
    lower_limit = vb - v
    upper_limit = 3 * kB * T

    Ibeem_point_w_offset_j_v \
        = jax.vmap(Ibeem_point_j,
                   in_axes=(0, None, None, None, None, 0, None, None))

    # return np.array([single_point(vi, vb, R, Ioff) for vi in v])

    return Ibeem_point_w_offset_j_v(v, vb, R, Ioff, It,
                                    lower_limit, upper_limit, trapezoid_res)


@jit
def exp_mod_f_j(x, w):
    y0 = w[0]
    x0 = w[1]
    a = w[2]
    ae = w[3]
    return a * jnp.exp(ae * (x - x0)) + y0


@jit
def exp2_mod_f_j(x, w):
    a = w[0]
    b = w[1]
    return a * jnp.exp(b * x)


@jit
def polynom_mod_f_j(x, w):
    w0 = w[0]
    w1 = w[1]
    w2 = w[2]
    return w0 + w1 * x + w2 * x**2


@jit
def sin_mod_f_j(x, w):
    w0 = w[0]
    w1 = w[1]
    w2 = w[2]
    w3 = w[3]
    return w0 + w3 * jnp.sin(w2 * (x - w1))
