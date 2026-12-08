from abc import ABC, abstractmethod
from functools import partial
import numpy as np
from scipy.stats import norm

from prisma.experiment.spectroscopy_series \
    import SpectroscopySeriesPredet, SpectroscopySeriesSSPRP,\
        get_series_avg, get_series_stddev
from prisma.samplers.pseudorandom.noise import RandomNoiseSampler
from prisma.samplers.pseudorandom.function import \
    PrecomputedNoiseVectorizedJAXFunctionDomainSampler

# from bnlr_jax_seq_lib import bnlr_js_pcr, bnlr_rp_js_pcr
# from samplers import PrecomputedNoiseVectorizedFunctionDomainSampler


class AbstractSurvey(ABC):

    def __init__(self, series_ct, nonlin_f_j,
                 nonlin_f_cf, p0):
        self.series_ct = series_ct
        self.nonlin_f_j = nonlin_f_j
        self.nonlin_f_cf = nonlin_f_cf
        self.p0 = p0
        self.series_l = None
        self.exp_ct = None

    # @property
    # @abstractmethod
    # def series_l(self) -> list[AbstractAPFSpectroscopySeries]:
    #     ...

    def run(self):
        for series in self.series_l:
            series.run_perf()

    def curve_fit(self):
        for series in self.series_l:
            series.curve_fit_spectra(self.nonlin_f_cf, self.p0)

    def get_survey_avg(self, attrname):
        return [
            get_series_avg(getattr(self.series_l[i], attrname))
                           for i in range(self.exp_ct)
        ]
    
    def get_survey_stddev(self, attrname):
        return [
            get_series_stddev(getattr(self.series_l[i], attrname))
                              for i in range(self.exp_ct)
        ]

    def get_attr_survey_npa(self, attrname):
        attr_l = [
            getattr(self.series_l[i], attrname)
            for i in range(self.exp_ct)
        ]
        attr_npa = np.stack(attr_l)


class AbstractSampleSurvey(AbstractSurvey):

    def __init__(self, series_ct, sample_ct_max, w_actual, sigma_f, nonlin_f_j,
                 nonlin_f_cf, p0):
        super().__init__(series_ct, nonlin_f_j, nonlin_f_cf, p0)
        self.w_actual = w_actual
        self.nonlin_f_w = partial(nonlin_f_j, w=w_actual)
        t_noise_rv = norm(scale=sigma_f)
        t_noise_sampler = RandomNoiseSampler(t_noise_rv)
        self.t_noise_np = np.array(t_noise_sampler.sample(series_ct * sample_ct_max))
        self.sample_ct_npa = np.array([i for i in range(sample_ct_max)])
        self.exp_ct = sample_ct_max

    def _get_sampler(self):
        t_sampler = PrecomputedNoiseVectorizedJAXFunctionDomainSampler(self.nonlin_f_w, self.t_noise_np)
        return t_sampler

    def get_stats(self):
        self.perf_avg_l = self.get_survey_avg('perf_np')
    
    def get_stats_cf(self):
        popt = self.get_attr_survey_npa('popt_np')
        self.popt_avg = np.mean(popt, axis=1)
        self.popt_stddev = np.std(popt, axis=1)
        popt_error = popt - self.w_actual
        self.popt_error_avg = np.mean(popt_error, axis=1)
        self.popt_error_stddev = np.std(popt_error, axis=1)
        popt_error_abs = np.abs(popt_error)
        self.popt_error_abs_avg = np.mean(popt_error_abs, axis=1)
        self.popt_error_abs_stddev = np.std(popt_error_abs, axis=1)


class AbstractParameterSurvey(AbstractSurvey):

    def __init__(self):
        pass


class SampleSurveyNLR(AbstractSampleSurvey):

    def __init__(self, series_ct, sample_ct_max, w_actual, sigma_f,
                 nonlin_f_j,
                 nonlin_f_cf, p0,
                 acq_domain_min, acq_domain_max):
    
            super().__init__(series_ct, sample_ct_max, w_actual, sigma_f, nonlin_f_j,
                             nonlin_f_cf, p0)

            self.series_l = []
            for i in range(sample_ct_max):

                t_sampler = self._get_sampler()
                self.series_l.append(
                    SpectroscopySeriesPredet(t_sampler, series_ct, nonlin_f_j,
                                             i, acq_domain_min, acq_domain_max)
                )


class AbstractSampleSurveyAPF(AbstractSampleSurvey):

    # @property
    # @abstractmethod
    # def series_init(self) -> AbstractAPFSpectroscopySeries:
    #     ...

    def __init__(self, series_ct, sample_ct_max, w_actual, sigma_f,
                 nonlin_f_j,
                 nonlin_f_cf,
                 acq_domain, beta, m_0, S_0):
        super().__init__(series_ct, sample_ct_max, w_actual, sigma_f,
                         nonlin_f_j,
                         nonlin_f_cf, m_0)
        self.series_init_l = None
        self.acq_domain = acq_domain
        self.beta = beta
        self.m_0 = m_0
        self.S_0 = S_0

    def init_run(self):
        for series in self.series_init_l:
            series.run()

    def get_stats(self):
        super().get_stats()
        m_prior = self.get_attr_survey_npa('m_prior_series_np')
        m_best = m_prior[:, :, -1, :]
        self.m_best_avg = np.mean(m_best, axis=1)
        self.m_best_stddev = np.std(m_best, axis=1)
        m_error = m_best - self.w_actual
        self.m_error_avg = np.mean(m_error, axis=1)
        self.m_error_stddev = np.std(m_error, axis=1)
        m_error_abs = np.abs(m_error)
        self.m_error_abs_avg = np.mean(m_error_abs, axis=1)
        self.m_error_abs_stddev = np.std(m_error_abs, axis=1)

class SampleSurveyAPFSSPRP(AbstractSampleSurveyAPF):

    def __init__(self, series_ct, sample_ct_max, w_actual, sigma_f,
                 nonlin_f_j,
                 nonlin_f_cf,
                 acq_domain, beta, m_0, S_0,
                 magnitude_rp, scale_rp):

        super().__init__(series_ct, sample_ct_max, w_actual, sigma_f, nonlin_f_j,
                         nonlin_f_cf,
                         acq_domain, beta, m_0, S_0)
        self.magnitude_rp = magnitude_rp
        self.scale_rp = scale_rp

        self.series_init_l = []
        self.series_l = []
        for i in range(sample_ct_max):
            series_init = self._get_series(1, i)
            self.series_init_l.append(series_init)
            series = self._get_series(series_ct, i)
            self.series_l.append(series)
    
    def _get_series(self, series_ct, sample_ct):
        t_sampler = self._get_sampler()
        series = SpectroscopySeriesSSPRP(
            t_sampler, series_ct,
            self.nonlin_f_j,
            self.acq_domain, self.beta, self.m_0, self.S_0,
            sample_ct, self.magnitude_rp, self.scale_rp
        )
        return series


class ParameterSurveyAPFSSPRP(AbstractSampleSurveyAPF):

    def __init__(self):
        pass


# def init_exp_t_f_sampler_ps(exp_ct, beem_approx_f_js_gt, exp_sc_t_noise_sample_npa):
#     exp_sc_t_f_sampler_l = []
#     for i in range(exp_ct):
#         exp_sc_t_f_sampler_l.append(PrecomputedNoiseVectorizedFunctionDomainSampler(beem_approx_f_js_gt,
#                                                                exp_sc_t_noise_sample_npa[i]))
#     return exp_sc_t_f_sampler_l


# def bnlr_js_ps_sequential(beem_approx_f_js, beem_approx_f,
#                           sample_ct_max, sample_ct_npa, exp_ct,
#                           x_bnlr,exp_sc_t_f_sampler_l, beta, m_0_bnlr, S_0_bnlr):
#     x_n_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     t_n_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     phi_n_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     # sample_ct_max x exp_ct x [sample_ct_max + 1] x (M)
#     m_prior_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     # sample_ct_max x exp_ct x [sample_ct_max + 1] x (M x M)
#     var_prior_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     var_max_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     pc_d_bnlr_exp = np.empty((sample_ct_max, exp_ct)) # sample_ct_max x exp_ct
#     for exp_i in range(exp_ct):
#         for sc_j in range(sample_ct_max):
#             sample_ct = sample_ct_npa[sc_j]
#             # if first experiment for given sample ct
#             # dry run to avoid performance tracking compilation
#             if exp_i == 0:
#                 x_n_np, t_n_np, phi_n_np, m_prior_np, var_prior_np, var_max_np \
#                     = bnlr_js_pcr(beem_approx_f_js, x_bnlr, exp_sc_t_f_sampler_l[exp_i],
#                                   beta, m_0_bnlr, S_0_bnlr, sample_ct)
#             pc_st = perf_counter()
#             x_n_np, t_n_np, phi_n_np, m_prior_np, var_prior_np, var_max_np \
#                 = bnlr_js_pcr(beem_approx_f_js, x_bnlr, exp_sc_t_f_sampler_l[exp_i],
#                               beta, m_0_bnlr, S_0_bnlr, sample_ct)
#             pc_ed = perf_counter()
#             pc_d_js = pc_ed - pc_st
#             x_n_np_exp[sc_j, exp_i] = x_n_np
#             t_n_np_exp[sc_j, exp_i] = t_n_np
#             phi_n_np_exp[sc_j, exp_i] = phi_n_np
#             m_prior_np_exp[sc_j, exp_i] = m_prior_np
#             var_prior_np_exp[sc_j, exp_i] = var_prior_np
#             var_max_np_exp[sc_j, exp_i] = var_max_np
#             pc_d_bnlr_exp[sc_j, exp_i] = pc_d_js
#     return x_n_np_exp, t_n_np_exp, phi_n_np_exp, \
#         m_prior_np_exp, var_prior_np_exp, var_max_np_exp, pc_d_bnlr_exp


# def bnlr_rp_js_ps_sequential(beem_approx_f_js, beem_approx_f,
#                              sample_ct_max, sample_ct_npa, exp_ct,
#                              x_bnlr,exp_sc_t_f_sampler_l, beta, m_0_bnlr, S_0_bnlr,
#                              magnitude_rp, scale_rp):
#     x_n_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     t_n_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     phi_n_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     # sample_ct_max x exp_ct x [sample_ct_max + 1] x (M)
#     m_prior_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     # sample_ct_max x exp_ct x [sample_ct_max + 1] x (M x M)
#     var_prior_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     var_max_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     pc_d_bnlr_exp = np.empty((sample_ct_max, exp_ct)) # sample_ct_max x exp_ct
#     rp_np_exp = np.empty((sample_ct_max, exp_ct), dtype=object)
#     for exp_i in range(exp_ct):
#         for sc_j in range(sample_ct_max):
#             sample_ct = sample_ct_npa[sc_j]
#             # if first experiment for given sample ct
#             # dry run to avoid performance tracking compilation
#             if exp_i == 0:
#                 x_n_np, t_n_np, phi_n_np, m_prior_np, var_prior_np, var_max_np, rp_np \
#                     = bnlr_rp_js_pcr(beem_approx_f_js, x_bnlr, exp_sc_t_f_sampler_l[exp_i],
#                                      beta, m_0_bnlr, S_0_bnlr, sample_ct,
#                                      magnitude_rp, scale_rp)
#             pc_st = perf_counter()
#             x_n_np, t_n_np, phi_n_np, m_prior_np, var_prior_np, var_max_np, rp_np \
#                 = bnlr_rp_js_pcr(beem_approx_f_js, x_bnlr, exp_sc_t_f_sampler_l[exp_i],
#                                  beta, m_0_bnlr, S_0_bnlr, sample_ct,
#                                  magnitude_rp, scale_rp)
#             pc_ed = perf_counter()
#             pc_d_js = pc_ed - pc_st
#             x_n_np_exp[sc_j, exp_i] = x_n_np
#             t_n_np_exp[sc_j, exp_i] = t_n_np
#             phi_n_np_exp[sc_j, exp_i] = phi_n_np
#             m_prior_np_exp[sc_j, exp_i] = m_prior_np
#             var_prior_np_exp[sc_j, exp_i] = var_prior_np
#             var_max_np_exp[sc_j, exp_i] = var_max_np
#             pc_d_bnlr_exp[sc_j, exp_i] = pc_d_js
#             rp_np_exp[sc_j, exp_i] = rp_np
#     return x_n_np_exp, t_n_np_exp, phi_n_np_exp, \
#         m_prior_np_exp, var_prior_np_exp, var_max_np_exp, pc_d_bnlr_exp, \
#         rp_np_exp
