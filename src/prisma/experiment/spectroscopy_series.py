from abc import ABC, abstractmethod
from jax.stages import Wrapped
import matplotlib.pyplot as plt
from nanonis_spm import Nanonis
import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import curve_fit
from time import perf_counter

from prisma.apf.api import ActiveParameterFitSigmaSqPred, \
    AbstractActiveParameterFit
from prisma.experiment import bias_spectr, cfg_bias_spectr, signals_valget
from prisma.file import save_np_val, load_np_val, check_savedir_fpath
from prisma.plot.plot_lib import plot_spectrum_series_sort, \
    plot_hist_series, plot_spectrum
from prisma.samplers.abstract import AbstractDomainSampler


def get_series_avg(series_np):
    return np.mean(series_np, axis=0)


def get_series_stddev(series_np):
    return np.std(series_np, axis=0)


def get_save_name(save_fname, spectr_name):
    if spectr_name is not None:
        return spectr_name + "_" + save_fname
    else:
        return save_fname


def save_np(save_dir, save_fname, data, spectr_name=None):
    fname = get_save_name(save_fname, spectr_name)
    save_np_val(save_dir, fname, data)


def load_np(save_dir, save_fname, spectr_name=None):
    fname = get_save_name(save_fname, spectr_name)
    return load_np_val(save_dir, fname)


def check_np(save_dir, save_fname, spectr_name=None):
    fname = get_save_name(save_fname, spectr_name)
    return check_savedir_fpath(save_dir, fname)


def get_p_opt_cov_nan(p_ct: int):
    popt = np.full(p_ct, np.nan)
    pcov = np.full((p_ct, p_ct), np.nan)
    return popt, pcov


class AbstractSpectroscopySeries(ABC):

    # @property
    # @abstractmethod
    # def sample_ct(self) -> int:
    #     ...

    def __init__(self, series_ct):
        self.x_n_series_np = self.t_n_series_np = self.popt_np \
            = self.pcov_np = self.sigma_np = self.sample_ct \
            = self.perf_np = None
        self.series_ct = series_ct

    def get_series_avg(self, attrname):
        return get_series_avg(getattr(self, attrname))

    def get_series_stddev(self, attrname):
        return get_series_stddev(getattr(self, attrname))

    def plot_spectrum_i(self, i,
                        f_cf=None,
                        xlabel="bias (V)",
                        ylabel="curent (I)",
                        title="I/V Spectra"):
        x = self.x_n_series_np[i]
        plot_spectrum(x,
                      self.t_n_series_np[i],
                      xlabel=xlabel,
                      ylabel=ylabel,
                      title=title)
        if f_cf is not None:
            popt = list(self.popt_np[i])
            plt.plot(x,
                     f_cf(x, *popt))
            plt.legend(["samples", "curve fit"])

    def plot_spectra(self,
                     xlabel="bias (V)",
                     ylabel="curent (I)",
                     title="I/V Spectra"):
        plot_spectrum_series_sort(self.x_n_series_np,
                                  self.t_n_series_np,
                                  xlabel=xlabel,
                                  ylabel=ylabel,
                                  title=title)

    def plot_sample_locs(self, bins=100,
                         xlabel="bias (V)",
                         title="Sample Location",
                         **kwargs):
        plot_hist_series(self.x_n_series_np.flatten(),
                         kwargs,
                         bins=bins,
                         xlabel=xlabel, title=title)

    def curve_fit_spectra(self, f_cf, p0):
        p_ct = len(p0)
        self.popt_np = np.empty((self.series_ct, p_ct))
        self.pcov_np = np.empty((self.series_ct, p_ct, p_ct))
        self.sigma_np = np.empty((self.series_ct, self.sample_ct))
        for i in range(self.series_ct):
            x = self.x_n_series_np[i]
            t = self.t_n_series_np[i]
            if self.x_n_series_np.shape[1] <= p_ct:
                popt, pcov = get_p_opt_cov_nan(p_ct)
            else:
                try:
                    popt, pcov = curve_fit(f_cf, x, t, p0=p0)
                except RuntimeError:
                    # RuntimeError: Optimal parameters not found: Number of
                    # calls to function has reached maxfev = 800.
                    popt, pcov = get_p_opt_cov_nan(p_ct)
            self.popt_np[i] = popt
            self.pcov_np[i] = pcov
            sigma = np.abs(f_cf(x, *popt) - t)
            self.sigma_np[i] = sigma

    def plot_cf_p(self, p_idx, bins=100, **kwargs):
        plot_hist_series(self.popt_np[:, p_idx].flatten(),
                         kwargs, bins=bins)

    def save_spectroscopy_series(self, save_dir, spectr_name=None,
                                 min_data=False):
        save_np(save_dir, "x_n_spectr_series.npy",
                self.x_n_series_np, spectr_name=spectr_name)
        save_np(save_dir, "t_n_spectr_series.npy",
                self.t_n_series_np, spectr_name=spectr_name)
        if self.popt_np is not None:
            save_np(save_dir, "popt_spectr_series.npy",
                    self.popt_np, spectr_name=spectr_name)
        if self.pcov_np is not None:
            save_np(save_dir, "pcov_spectr_series.npy",
                    self.pcov_np, spectr_name=spectr_name)
        if self.sigma_np is not None:
            save_np(save_dir, "sigma_spectr_series.npy",
                    self.sigma_np, spectr_name=spectr_name)
        if self.perf_np is not None:
            save_np(save_dir, "perf_spectr_series.npy",
                    self.perf_np, spectr_name=spectr_name)

    def load_spectroscopy_series(self, save_dir, spectr_name=None,
                                 min_data=False):
        self.x_n_series_np = load_np(save_dir, "x_n_spectr_series.npy",
                                     spectr_name=spectr_name)
        self.t_n_series_np = load_np(save_dir, "t_n_spectr_series.npy",
                                     spectr_name=spectr_name)
        if check_np(save_dir, "popt_spectr_series.npy",
                    spectr_name=spectr_name):
            self.popt_np = load_np(save_dir, "popt_spectr_series.npy",
                                   spectr_name=spectr_name)
        if check_np(save_dir, "pcov_spectr_series.npy",
                    spectr_name=spectr_name):
            self.pcov_np = load_np(save_dir, "pcov_spectr_series.npy",
                                   spectr_name=spectr_name)
        if check_np(save_dir, "sigma_spectr_series.npy",
                    spectr_name=spectr_name):
            self.sigma_np = load_np(save_dir, "sigma_spectr_series.npy",
                                    spectr_name=spectr_name)
        if check_np(save_dir, "perf_spectr_series.npy",
                    spectr_name=spectr_name):
            self.perf_np = load_np(save_dir, "perf_spectr_series.npy",
                                   spectr_name=spectr_name)

    @abstractmethod
    def run(self):
        ...

    def run_perf(self):
        ...


class AbstractNanonisSpectroscopySeries(AbstractSpectroscopySeries):

    def __init__(self, ni: Nanonis,
                 series_ct: int, sample_ct: int,
                 x0: float, xf: float):
        super().__init__(series_ct)
        self.ni = ni
        self.sample_ct = sample_ct
        self.x0 = x0
        self.xf = xf


class SpectroscopySeriesSweep(AbstractNanonisSpectroscopySeries):

    def run(self):
        self.x_n_series_np = np.empty((self.series_ct, self.sample_ct))
        self.t_n_series_np = np.empty((self.series_ct, self.sample_ct))
        cfg_bias_spectr(self.ni, self.x0, self.xf)
        for i in range(self.series_ct):
            bias_acq, current_acq = bias_spectr(self.ni)
            self.x_n_series_np[i] = bias_acq
            self.t_n_series_np[i] = current_acq


class SpectroscopySeriesTap(AbstractNanonisSpectroscopySeries):

    def run(self):
        self.x_n_series_np = np.empty((self.series_ct, self.sample_ct))
        self.t_n_series_np = np.empty((self.series_ct, self.sample_ct))
        x_np = np.linspace(self.x0, self.xf, self.sample_ct)
        for i in range(self.series_ct):
            for j in range(self.sample_ct):
                x = x_np[j]
                ch_read = signals_valget(x)
                self.x_n_series_np[i, j] = x
                self.t_n_series_np[i, j] = ch_read


class SpectroscopySeriesPredet(AbstractSpectroscopySeries):

    def __init__(self, sampler: AbstractDomainSampler,
                 series_ct: int, nonlin_f: Wrapped,
                 sample_ct: int,
                 acq_domain_min: float, acq_domain_max: float):
        super().__init__(series_ct)
        self.sampler = sampler
        self.nonlin_f = nonlin_f
        self.sample_ct = sample_ct
        self.acq_domain_min = acq_domain_min
        self.acq_domain_max = acq_domain_max
        self.x_n_series_np = np.empty((self.series_ct, self.sample_ct))
        self.t_n_series_np = np.empty((self.series_ct, self.sample_ct))

    def run(self):
        for i in range(self.series_ct):
            self.x_n_series_np[i] \
                = np.linspace(self.acq_domain_min, self.acq_domain_max,
                              self.sample_ct)
            for j in range(self.sample_ct):
                self.t_n_series_np[i] \
                    = self.sampler.sample(self.x_n_series_np[i, j])

    def run_perf(self):
        self.perf_np = np.zeros(self.series_ct)
        for i in range(self.series_ct):
            pc_st = perf_counter()
            self.x_n_series_np[i] \
                = np.linspace(self.acq_domain_min, self.acq_domain_max,
                              self.sample_ct)
            for j in range(self.sample_ct):
                t_samp = self.sampler.sample(self.x_n_series_np[i, j])
                self.t_n_series_np[i, j] = t_samp
            pc_ed = perf_counter()
            pc_t = pc_ed - pc_st
            self.perf_np[i] = pc_t


class AbstractAPFSpectroscopySeries(AbstractSpectroscopySeries):

    def __init__(self, sampler: AbstractDomainSampler,
                 series_ct: int, nonlin_f: Wrapped,
                 acq_domain: ArrayLike, beta: float,
                 m_0: ArrayLike, S_0: ArrayLike,
                 sample_ct: int):
        super().__init__(series_ct)
        self.sampler = sampler
        self.nonlin_f = nonlin_f
        self.acq_domain = acq_domain
        self.beta = beta
        self.m_0 = m_0
        self.S_0 = S_0
        self.sample_ct = sample_ct
        self.apf_l: None | list[AbstractActiveParameterFit] = None
        self.param_ct = len(m_0)
        self.domain_len = len(acq_domain)
        self.phi_n_series_np \
            = self.m_prior_series_np = self.var_prior_series_np \
            = self.acq_val_series_np = None

    def init_spectroscopy_series_np(self):
        self.x_n_series_np = np.empty((self.series_ct, self.sample_ct))
        self.t_n_series_np = np.empty((self.series_ct, self.sample_ct))
        self.phi_n_series_np = np.empty((self.series_ct, self.sample_ct,
                                         self.param_ct))
        self.m_prior_series_np = np.empty((self.series_ct, self.sample_ct + 1,
                                           self.param_ct))
        self.var_prior_series_np = np.empty((self.series_ct,
                                             self.sample_ct + 1,
                                             self.param_ct, self.param_ct))
        self.acq_val_series_np = np.empty((self.series_ct, self.sample_ct,
                                           self.domain_len))
        for i, apf in enumerate(self.apf_l):
            apf.init_np_arrs()
            self.x_n_series_np[i] = apf.x_n_np
            self.t_n_series_np[i] = apf.t_n_np
            self.phi_n_series_np[i] = apf.phi_n_np
            self.m_prior_series_np[i] = apf.m_prior_np
            self.var_prior_series_np[i] = apf.var_prior_np
            self.acq_val_series_np[i] = apf.acq_val_np

    def save_spectroscopy_series(self, save_dir, spectr_name=None,
                                 min_data=False):
        super().save_spectroscopy_series(save_dir, spectr_name=spectr_name)
        save_np(save_dir, "phi_n_spectr_series.npy",
                self.phi_n_series_np, spectr_name=spectr_name)
        save_np(save_dir, "m_prior_spectr_series.npy",
                self.m_prior_series_np, spectr_name=spectr_name)
        save_np(save_dir, "var_prior_spectr_series.npy",
                self.var_prior_series_np, spectr_name=spectr_name)
        if not min_data:
            save_np(save_dir, "acq_val_spectr_series.npy",
                    self.acq_val_series_np, spectr_name=spectr_name)

    def load_spectroscopy_series(self, save_dir, spectr_name=None,
                                 min_data=False):
        super().load_spectroscopy_series(save_dir, spectr_name=spectr_name)
        self.phi_n_series_np = load_np(save_dir, "phi_n_spectr_series.npy",
                                       spectr_name=spectr_name)
        self.m_prior_series_np = load_np(save_dir, "m_prior_spectr_series.npy",
                                         spectr_name=spectr_name)
        self.var_prior_series_np = load_np(save_dir,
                                           "var_prior_spectr_series.npy",
                                           spectr_name=spectr_name)
        if not min_data:
            self.acq_val_series_np = load_np(save_dir,
                                             "acq_val_spectr_series.npy",
                                             spectr_name=spectr_name)

    def _fit_apf_l(self):
        for apf in self.apf_l:
            apf.fit()

    def _fit_apf_l_perf(self):
        for i, apf in enumerate(self.apf_l):
            pc_st = perf_counter()
            apf.fit()
            pc_ed = perf_counter()
            pc_t = pc_ed - pc_st
            self.perf_np[i] = pc_t

    @abstractmethod
    def _set_apf_l(self):
        ...

    def run(self):
        self._set_apf_l()
        self._fit_apf_l()

    def run_perf(self):
        self.perf_np = np.zeros(self.series_ct)
        self._set_apf_l()
        self._fit_apf_l_perf()


class SpectroscopySeriesSSP(AbstractAPFSpectroscopySeries):

    def _set_apf_l(self):
        self.apf_l = [
            ActiveParameterFitSigmaSqPred(self.nonlin_f, self.acq_domain,
                                          self.sampler, self.beta,
                                          self.m_0, self.S_0, self.sample_ct)
            for _ in range(self.series_ct)
        ]


class SpectroscopySeriesSSPRP(AbstractAPFSpectroscopySeries):

    def __init__(self, sampler: AbstractDomainSampler,
                 series_ct: int, nonlin_f: Wrapped,
                 acq_domain: ArrayLike, beta: float,
                 m_0: ArrayLike, S_0: ArrayLike,
                 sample_ct: int,
                 magnitude_rp: float, scale_rp: float):
        super().__init__(sampler, series_ct,
                         nonlin_f, acq_domain, beta,
                         m_0, S_0, sample_ct)
        self.magnitude_rp = magnitude_rp
        self.scale_rp = scale_rp

    def _set_apf_l(self):
        self.apf_l = []
        for _ in range(self.series_ct):
            apf = ActiveParameterFitSigmaSqPred(
                self.nonlin_f, self.acq_domain,
                self.sampler, self.beta,
                self.m_0, self.S_0, self.sample_ct
            )
            apf.enable_repulse(self.magnitude_rp, self.scale_rp)
            self.apf_l.append(apf)
