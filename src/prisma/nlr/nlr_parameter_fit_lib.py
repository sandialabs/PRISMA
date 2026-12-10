from functools import partial
import numpy as np
import numpy.linalg as LA
from scipy.differentiate import jacobian, hessian
from scipy.linalg import svd
from scipy.optimize import curve_fit

from prisma.calc.metric import get_SSE


def curve_fit_series(x_series, y_series, p0, model_f):
    spectr_sample_ct = len(x_series)
    param_ct = len(p0)
    w_opt_series_np = np.empty((spectr_sample_ct, param_ct))
    w_cov_series_np = np.empty((spectr_sample_ct, param_ct, param_ct))
    for i in range(spectr_sample_ct):
        w_opt_i, w_cov_i = curve_fit(model_f, x_series[i], y_series[i], p0=p0)
        w_opt_series_np[i] = w_opt_i
        w_cov_series_np[i] = w_cov_i
    return w_opt_series_np, w_cov_series_np
    # save_np_val(save_dir, f"w_opt_series_{model_name}.npy", w_opt_series_np)
    # save_np_val(save_dir, f"w_cov_Ibeem_series_{model_name}.npy",
    #             w_cov_series_np)


def get_nonlin_f_x(nonlin_f, x):
    return lambda m_prior: nonlin_f(x, m_prior)


def gaussian_pdf(x, mu, sigma):
    return (1. / (sigma * np.sqrt(2 * np.pi)) * np.exp(-.5 * ((x - mu) / sigma)**2))


def get_ML_cov_num(Phi_n, w_ML, t_n, beta):
    def get_pdf(w, Phi_i=None, t_i=None):
        return gaussian_pdf(t_i, np.dot(Phi_i, w), 1. / beta)
    def get_log_liklihood(w):
        log_liklihood = 0
        for i in range(Phi_n.shape[0]):
            get_pdf_n = partial(get_pdf, Phi_i=Phi_n[i], t_i=t_n[i])
            pdf = np.apply_along_axis(get_pdf_n, 0, w)
            log_pdf = np.log(pdf)
            log_pdf[np.isneginf(log_pdf)] = -1e-9
            log_liklihood += log_pdf
        return log_liklihood
    hess = hessian(get_log_liklihood, w_ML).ddf
    exp_hess = hess / Phi_n.shape[0]
    fisher = -1 * exp_hess
    cov = LA.pinv(fisher) # can be positive or negative
    return cov


def get_sigma_sq(nonlin_f_x_n, w, t_n):
    """
    Derived from `scipy/scipy/optimize/_minpack_py.py` `curve_fit()`.
    For license details, see `src/prisma/nlr/SciPy/LICENSE.txt`.
    sigma is 1 / beta
    function measurement noise
    """
    t_n_ML = nonlin_f_x_n(w)
    sse = get_SSE(t_n_ML, t_n)
    n = len(t_n)
    p = len(w)
    s_sq = sse / (n - p)  # variance of epsilon measurement noise
    return s_sq


def get_ML_cov_sp(nonlin_f, x_n, w_ML, t_n=None, absolute_sigma=False):
    """
    Derived from `scipy/scipy/optimize/_minpack_py.py` `curve_fit()`.
    For license details, see `src/prisma/nlr/SciPy/LICENSE.txt`.
    Do Moore-Penrose inverse discarding zero singular values.
    """
    nonlin_f_x_n = get_nonlin_f_x(nonlin_f, x_n)
    jac = jacobian(nonlin_f_x_n, w_ML).df
    _, s, VT = svd(jac, full_matrices=False)
    threshold = np.finfo(float).eps * max(jac.shape) * s[0]
    s = s[s > threshold]
    VT = VT[:s.size]
    pcov = np.dot(VT.T / s**2, VT)
    if not absolute_sigma:
        s_sq = get_sigma_sq(nonlin_f_x_n, w_ML, t_n)
        pcov = pcov * s_sq
    return pcov
