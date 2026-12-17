from .plot_lib import plot_function_targets, plot_predictive_train, \
    plot_predictive_train_i, plot_predictive_train_iter, \
    plot_acq_train_i, plot_acq_train_iter, plot_predictive_acq_train, \
    plot_predictive_acq_train_i, plot_predictive_acq_train_iter, \
    plot_w_rmse, plot_w_i_err, plot_predictive_rmse, plot_hist_series, \
    plot_spectrum_series, plot_spectrum_series_sort, \
    plot_spectrum_series_fit, plot_spectrum_series_fit_sort, \
    plot_posterior_train_iter, plot_posterior_train_i, \
    plot_perf_std_survey, plot_perf_all_survey, \
    plot_p_error_survey, plot_p_stddev_survey, \
    plot_p_error_ML_survey, plot_p_error_ML_survey_all, \
    plot_p_error_survey_all, plot_p_stddev_survey_all, \
    plot_p_post_stddev_survey, plot_p_post_stddev_survey_all

from .matplotlibrc import set_rc_journal, set_rc_journal_const_wh, \
    set_rc_journal_const_wh_x2, set_rc_journal_no_wh, \
    set_rc_journal_wide

__all__ = ['plot_function_targets', 'plot_predictive_train',
           'plot_predictive_train_i', 'plot_predictive_train_iter',
           'plot_acq_train_i', 'plot_acq_train_iter',
           'plot_predictive_acq_train', 'plot_predictive_acq_train_i',
           'plot_predictive_acq_train_iter', 'plot_w_rmse', 'plot_w_i_err',
           'plot_predictive_rmse', 'plot_hist_series', 'plot_spectrum_series',
           'plot_spectrum_series_sort',
           'plot_spectrum_series_fit', 'plot_spectrum_series_fit_sort',
           'set_rc_journal', 'set_rc_journal_const_wh',
           'set_rc_journal_const_wh_x2', 'set_rc_journal_no_wh',
           'set_rc_journal_wide',
           'plot_posterior_train_iter', 'plot_posterior_train_i',
           'plot_perf_std_survey', 'plot_perf_all_survey',
           'plot_p_error_survey', 'plot_p_stddev_survey',
           'plot_p_error_ML_survey', 'plot_p_error_ML_survey_all',
           'plot_p_error_survey_all', 'plot_p_stddev_survey_all',
           'plot_p_post_stddev_survey', 'plot_p_post_stddev_survey_all']
