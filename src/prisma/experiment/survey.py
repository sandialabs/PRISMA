from abc import ABC
from functools import partial
import numpy as np
from scipy.stats import norm, multivariate_normal

from prisma.experiment.spectroscopy_series \
    import SpectroscopySeriesPredet, SpectroscopySeriesSSPRP, \
    AbstractSpectroscopySeries
from prisma.nlr import get_ML_cov_sp
from prisma.samplers.pseudorandom.noise import RandomNoiseSampler
from prisma.samplers.pseudorandom.function import \
    PrecomputedNoiseVectorizedJAXFunctionDomainSampler


def get_exp_name(survey_name, i):
    exp_name = survey_name + f"_{i}"
    return exp_name


def get_t_noise_np(sigma_f, series_ct, max_sample_ct):
    t_noise_rv = norm(scale=sigma_f)
    t_noise_sampler = RandomNoiseSampler(t_noise_rv)
    t_noise_np = np.array(
        t_noise_sampler.sample(series_ct * max_sample_ct))
    return t_noise_np


class AbstractSurvey(ABC):

    def __init__(self, exp_ct, series_ct, nonlin_f_j,
                 nonlin_f_cf, p0, w_actual):
        self.exp_ct = exp_ct
        self.exp_id_np = None
        self.series_ct = series_ct
        self.nonlin_f_j = nonlin_f_j
        self.nonlin_f_cf = nonlin_f_cf
        self.p0 = p0
        self.p_ct = len(p0)
        self.w_actual = w_actual
        self.series_l: AbstractSpectroscopySeries | None = None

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
            self.series_l[i].get_series_avg(attrname)
            for i in range(self.exp_ct)
        ]

    def get_survey_stddev(self, attrname):
        return [
            self.series_l[i].get_series_stddev(attrname)
            for i in range(self.exp_ct)
        ]

    def get_attr_survey_l(self, attrname):
        attr_l = [
            getattr(self.series_l[i], attrname)
            for i in range(self.exp_ct)
        ]
        return attr_l

    def get_attr_survey_npa(self, attrname):
        attr_l = self.get_attr_survey_l(attrname)
        attr_npa = np.stack(attr_l)
        return attr_npa

    def get_stats(self):
        self.perf_avg_l = self.get_survey_avg('perf_np')

    def _get_w_actual(self):
        return self.w_actual

    def get_stats_cf(self):
        popt = self.get_attr_survey_npa('popt_np')
        self.popt_avg = np.nanmean(popt, axis=1)
        self.popt_stddev = np.nanstd(popt, axis=1)
        w_actual = self._get_w_actual()
        popt_error = popt - w_actual
        self.popt_error_avg = np.nanmean(popt_error, axis=1)
        self.popt_error_stddev = np.nanstd(popt_error, axis=1)
        popt_error_abs = np.abs(popt_error)
        self.popt_error_abs_avg = np.nanmean(popt_error_abs, axis=1)
        self.popt_error_abs_stddev = np.nanstd(popt_error_abs, axis=1)
        pcov = self.get_attr_survey_npa('pcov_np')
        pcov_stddev = np.sqrt(np.abs(pcov))
        self.pcov_stddev_avg = np.nanmean(pcov_stddev, axis=1)
        self.pcov_stddev_stddev = np.nanstd(pcov_stddev, axis=1)

    def save(self, save_dir, survey_name="exp"):
        for i, series in enumerate(self.series_l):
            exp_name = get_exp_name(survey_name, i)
            series.save_spectroscopy_series(save_dir, spectr_name=exp_name,
                                            min_data=True)

    def load(self, save_dir, survey_name="exp"):
        for i, series in enumerate(self.series_l):
            exp_name = get_exp_name(survey_name, i)
            series.load_spectroscopy_series(save_dir, spectr_name=exp_name,
                                            min_data=True)


class AbstractSampleSurvey(AbstractSurvey):

    def __init__(self, series_ct, sample_ct_max, w_actual,
                 sigma_f, t_noise_np,
                 nonlin_f_j, nonlin_f_cf, p0):
        exp_ct = sample_ct_max + 1
        super().__init__(exp_ct, series_ct,
                         nonlin_f_j, nonlin_f_cf,
                         p0, w_actual)
        self.nonlin_f_j_w = partial(nonlin_f_j, w=w_actual)
        self.sigma_f = sigma_f
        self.t_noise_np = t_noise_np
        self.exp_id_np = np.array([i for i in range(self.exp_ct)])

    def _get_sampler(self):
        t_sampler = \
            PrecomputedNoiseVectorizedJAXFunctionDomainSampler(
                self.nonlin_f_j_w, self.t_noise_np)
        return t_sampler


def sample_param_mv_normal(w_actual, w_actual_stddev, param_sample_ct):
    w_actual_cov = w_actual_stddev**2
    w_rv = multivariate_normal(w_actual, w_actual_cov)
    param_sample_np = w_rv.rvs(param_sample_ct)
    return param_sample_np


def sample_param_uniform(w_actual, w_delta, param_sample_ct):
    lb_l = w_actual - w_delta
    hb_l = w_actual + w_delta
    param_sample_np = np.hstack([
        np.random.uniform(lb, hb, (param_sample_ct, 1))
        for lb, hb in zip(lb_l, hb_l)
        ])
    return param_sample_np


class AbstractParameterSurvey(AbstractSurvey):

    def __init__(self, series_ct, sample_ct, param_sample_ct,
                 w_actual, param_sample_np,
                 sigma_f, t_noise_np,
                 nonlin_f_j, nonlin_f_cf, p0):
        super().__init__(param_sample_ct, series_ct,
                         nonlin_f_j, nonlin_f_cf,
                         p0, w_actual)
        self.sample_ct = sample_ct
        self.param_sample_np = param_sample_np
        self.sigma_f = sigma_f
        self.t_noise_np = t_noise_np
        self.exp_id_np = np.array([i for i in range(self.exp_ct)])

    def _get_sampler(self, exp_i):
        nonlin_f_j_w_i = partial(self.nonlin_f_j,
                                 w=self.param_sample_np[exp_i])
        t_sampler = \
            PrecomputedNoiseVectorizedJAXFunctionDomainSampler(
                nonlin_f_j_w_i, self.t_noise_np)
        return t_sampler

    def _get_w_actual(self):
        return self.param_sample_np[:, np.newaxis, :]


def sample_noise_survey(sigma_f_min, sigma_f_max, noise_sample_ct,
                        series_ct, max_sample_ct):
    sigma_f_np = np.linspace(sigma_f_min, sigma_f_max, noise_sample_ct)
    t_noise_np_l = [
        get_t_noise_np(sigma_f, series_ct, max_sample_ct)
        for sigma_f in sigma_f_np
    ]
    return sigma_f_np, t_noise_np_l


class AbstractNoiseSurvey(AbstractSurvey):

    def __init__(self, series_ct, sample_ct, noise_sample_ct,
                 w_actual,
                 sigma_f_np, t_noise_np_l,
                 nonlin_f_j, nonlin_f_cf, p0):
        super().__init__(noise_sample_ct, series_ct,
                         nonlin_f_j, nonlin_f_cf,
                         p0, w_actual)
        self.sample_ct = sample_ct
        self.nonlin_f_j_w = partial(nonlin_f_j, w=w_actual)
        self.sigma_f_np = sigma_f_np
        self.t_noise_np_l = t_noise_np_l
        self.exp_id_np = sigma_f_np

    def _get_sampler(self, i: int):
        t_sampler = \
            PrecomputedNoiseVectorizedJAXFunctionDomainSampler(
                self.nonlin_f_j_w, self.t_noise_np_l[i])
        return t_sampler


class SampleSurveyNLR(AbstractSampleSurvey):

    def __init__(self, series_ct, sample_ct_max, w_actual,
                 sigma_f, t_noise_np,
                 nonlin_f_j, nonlin_f_cf, p0,
                 acq_domain_min, acq_domain_max):
        super().__init__(series_ct, sample_ct_max, w_actual,
                         sigma_f, t_noise_np,
                         nonlin_f_j, nonlin_f_cf, p0)
        self.series_l = []
        for i in range(self.exp_ct):
            t_sampler = self._get_sampler()
            self.series_l.append(
                SpectroscopySeriesPredet(t_sampler, series_ct, nonlin_f_j,
                                         i, acq_domain_min, acq_domain_max)
            )


class ParameterSurveyNLR(AbstractParameterSurvey):

    def __init__(self, series_ct, sample_ct, param_sample_ct,
                 w_actual, param_sample_np,
                 sigma_f, t_noise_np,
                 nonlin_f_j, nonlin_f_cf, p0,
                 acq_domain_min, acq_domain_max):
        super().__init__(series_ct, sample_ct, param_sample_ct,
                         w_actual, param_sample_np,
                         sigma_f, t_noise_np,
                         nonlin_f_j, nonlin_f_cf, p0)
        self.series_l = []
        for i in range(self.exp_ct):
            t_sampler = self._get_sampler(i)
            self.series_l.append(
                SpectroscopySeriesPredet(t_sampler, series_ct,
                                         nonlin_f_j, sample_ct,
                                         acq_domain_min, acq_domain_max)
            )


class NoiseSurveyNLR(AbstractNoiseSurvey):

    def __init__(self, series_ct, sample_ct, noise_sample_ct,
                 w_actual,
                 sigma_f_np, t_noise_np_l,
                 nonlin_f_j, nonlin_f_cf, p0,
                 acq_domain_min, acq_domain_max):
        super().__init__(series_ct, sample_ct, noise_sample_ct,
                         w_actual,
                         sigma_f_np, t_noise_np_l,
                         nonlin_f_j, nonlin_f_cf, p0)
        self.series_l = []
        for i in range(self.exp_ct):
            t_sampler = self._get_sampler(i)
            self.series_l.append(
                SpectroscopySeriesPredet(t_sampler, series_ct,
                                         nonlin_f_j, sample_ct,
                                         acq_domain_min, acq_domain_max)
            )


class SurveyAPFMixIn:

    def init_apf(self, acq_domain, m_0, S_0, nonlin_f_w):
        self.series_init_l = None
        self.acq_domain = acq_domain
        self.var_f = self.sigma_f**2
        self.beta = 1. / self.var_f
        self.m_0 = m_0
        self.S_0 = S_0
        self.nonlin_f_w = nonlin_f_w
        self.series_l = []
        for i in range(self.exp_ct):
            series = self._get_series(i, self.series_ct)
            self.series_l.append(series)

    def init_run(self):
        for series in self.series_init_l:
            series.run()

    def run(self):
        super().run()
        for series in self.series_l:
            series.init_spectroscopy_series_np()

    def get_stats(self):
        super().get_stats()
        m_prior_l = self.get_attr_survey_l('m_prior_series_np')
        m_best_l = [m_prior[:, -1] for m_prior in m_prior_l]
        m_best = np.stack(m_best_l)
        self.m_best_avg = np.mean(m_best, axis=1)
        self.m_best_stddev = np.std(m_best, axis=1)
        w_actual = self._get_w_actual()
        m_error = m_best - w_actual
        self.m_error_avg = np.mean(m_error, axis=1)
        self.m_error_stddev = np.std(m_error, axis=1)
        m_error_abs = np.abs(m_error)
        self.m_error_abs_avg = np.mean(m_error_abs, axis=1)
        self.m_error_abs_stddev = np.std(m_error_abs, axis=1)
        m_cov_ML = np.empty((self.exp_ct, self.series_ct,
                            self.p_ct, self.p_ct))
        for i, series in enumerate(self.series_l):
            for j in range(self.series_ct):
                if len(series.x_n_series_np[j]) < 1:
                    m_cov_ML[i, j] = np.full((self.p_ct, self.p_ct), np.nan)
                else:
                    m_cov_ML[i, j] \
                        = get_ML_cov_sp(self.nonlin_f_w,
                                        series.x_n_series_np[j],
                                        m_best[i, j],
                                        t_n=series.t_n_series_np[j],
                                        absolute_sigma=False)
        m_stddev_ML = np.sqrt(np.abs(m_cov_ML))
        self.m_stddev_ML_avg = np.mean(m_stddev_ML, axis=1)
        self.m_stddev_ML_stddev = np.std(m_stddev_ML, axis=1)
        var_prior_l = self.get_attr_survey_l('var_prior_series_np')
        var_best_l = [var_prior[:, -1] for var_prior in var_prior_l]
        var_best = np.stack(var_best_l)
        m_stddev_best = np.sqrt(np.abs(var_best))
        self.m_stddev_avg = np.mean(m_stddev_best, axis=1)
        self.m_stddev_stddev = np.std(m_stddev_best, axis=1)


class SurveyAPFRPMixIn(SurveyAPFMixIn):

    def init_apf(self, acq_domain, m_0, S_0, nonlin_f_w,
                 magnitude_rp, scale_rp):
        self.magnitude_rp = magnitude_rp
        self.scale_rp = scale_rp
        super().init_apf(acq_domain, m_0, S_0, nonlin_f_w)


class SampleSurveyAPFSSPRP(SurveyAPFRPMixIn, AbstractSampleSurvey):

    def __init__(self, series_ct, sample_ct_max, w_actual,
                 sigma_f, t_noise_np,
                 nonlin_f_j, nonlin_f_cf, nonlin_f_w,
                 acq_domain, m_0, S_0,
                 magnitude_rp, scale_rp):
        super().__init__(series_ct, sample_ct_max, w_actual,
                         sigma_f, t_noise_np,
                         nonlin_f_j, nonlin_f_cf, m_0)
        self.init_apf(acq_domain, m_0, S_0, nonlin_f_w,
                      magnitude_rp, scale_rp)
        self.series_init_l = []
        for i in range(self.exp_ct):
            series_init = self._get_series(i, 1)
            self.series_init_l.append(series_init)

    def _get_series(self, exp_i, series_ct):
        t_sampler = self._get_sampler()
        series = SpectroscopySeriesSSPRP(
            t_sampler, series_ct,
            self.nonlin_f_j,
            self.acq_domain, self.beta, self.m_0, self.S_0,
            exp_i, self.magnitude_rp, self.scale_rp
        )
        return series


class ParameterSurveyAPFSSPRP(SurveyAPFRPMixIn, AbstractParameterSurvey):

    def __init__(self, series_ct, sample_ct, param_sample_ct,
                 w_actual, param_sample_np,
                 sigma_f, t_noise_np,
                 nonlin_f_j, nonlin_f_cf, nonlin_f_w,
                 acq_domain, m_0, S_0,
                 magnitude_rp, scale_rp):
        super().__init__(series_ct, sample_ct, param_sample_ct,
                         w_actual, param_sample_np,
                         sigma_f, t_noise_np,
                         nonlin_f_j, nonlin_f_cf, m_0)
        self.init_apf(acq_domain, m_0, S_0, nonlin_f_w,
                      magnitude_rp, scale_rp)
        self.series_init_l = [self._get_series(0, 1)]

    def _get_series(self, exp_i, series_ct):
        t_sampler = self._get_sampler(exp_i)
        series = SpectroscopySeriesSSPRP(
            t_sampler, series_ct,
            self.nonlin_f_j,
            self.acq_domain, self.beta, self.m_0, self.S_0,
            self.sample_ct, self.magnitude_rp, self.scale_rp
        )
        return series


class NoiseSurveyAPFSSPRP(SurveyAPFRPMixIn, AbstractNoiseSurvey):

    def __init__(self, series_ct, sample_ct, noise_sample_ct,
                 w_actual,
                 sigma_f_np, t_noise_np_l,
                 nonlin_f_j, nonlin_f_cf, nonlin_f_w,
                 acq_domain, m_0, S_0,
                 magnitude_rp, scale_rp):
        super().__init__(series_ct, sample_ct, noise_sample_ct,
                         w_actual,
                         sigma_f_np, t_noise_np_l,
                         nonlin_f_j, nonlin_f_cf, m_0)
        self.init_apf(acq_domain, m_0, S_0, nonlin_f_w,
                      magnitude_rp, scale_rp)
        self.series_init_l = [self._get_series(0, 1)]

    def init_apf(self, acq_domain, m_0, S_0, nonlin_f_w,
                 magnitude_rp, scale_rp):
        self.series_init_l = None
        self.acq_domain = acq_domain
        self.var_f_np = self.sigma_f_np**2
        self.beta_np = 1. / self.var_f_np
        self.m_0 = m_0
        self.S_0 = S_0
        self.nonlin_f_w = nonlin_f_w
        self.magnitude_rp = magnitude_rp
        self.scale_rp = scale_rp
        self.series_l = []
        for i in range(self.exp_ct):
            series = self._get_series(i, self.series_ct)
            self.series_l.append(series)

    def _get_series(self, exp_i, series_ct):
        t_sampler = self._get_sampler(exp_i)
        series = SpectroscopySeriesSSPRP(
            t_sampler, series_ct,
            self.nonlin_f_j,
            self.acq_domain, self.beta_np[exp_i], self.m_0, self.S_0,
            self.sample_ct, self.magnitude_rp, self.scale_rp
        )
        return series
