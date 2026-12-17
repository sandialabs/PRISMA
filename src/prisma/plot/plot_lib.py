from collections.abc import Sequence
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
from os.path import splitext
from scipy.stats import multivariate_normal
from typing import Callable

from prisma.apf.util.active_parameter_fit_jax_lib import get_nonlin_f_x_j, \
    get_sigma_sq_predictive_N_j
from prisma.calc.metric import get_rmse_l
from prisma.calc.dim_analysis import rescale_bounds_inv
from prisma.format import format_float_l


def plot_function_targets(x, y, t,
                          function_label="function $y$"):
    plt.plot(x, y, color='C1', label=function_label)
    plt.scatter(x, t, color='C0', label="targets $t$")
    plt.legend()
    plt.xlabel("$x$")
    plt.ylabel("$y$")
    plt.title("Target values $t$ as a function of inputs $x$")


def plot_predictive_train(ax: Axes, x, m_predictive, sigma_sq_predictive,
                          y=None,
                          x_n=None, pts_train=None, y_ML=None, title=True,
                          xlabel="$x$", ylabel="$y$",
                          actual=True, title_samples=False):
    if pts_train is not None:
        ax.scatter(pts_train[:, 0], pts_train[:, 1], label="samples",
                   zorder=1)
    if y_ML is not None:
        ax.plot(x, y_ML, color='r', label="$y_{ML}$", zorder=3)
    ax.plot(x, m_predictive, color='C1', label=r"predictive $\mu$", zorder=4)
    ax.fill_between(x,
                    m_predictive - np.sqrt(sigma_sq_predictive),
                    m_predictive + np.sqrt(sigma_sq_predictive),
                    color='C1', label=r"predictive $\sigma$",
                    zorder=0, alpha=.2)
    if y is not None:  # actual
        ax.plot(x, y, color='g', label="actual", zorder=2)
        handles, labels = ax.get_legend_handles_labels()
        if pts_train is not None and y_ML is not None:
            legend_order = [1, 2, 3, 4, 0]
        elif pts_train is not None and y_ML is None or not actual:
            legend_order = [1, 2, 3, 0]
        else:
            legend_order = [0, 1, 2]
        ax.legend([handles[idx] for idx in legend_order],
                  [labels[idx] for idx in legend_order],
                  loc='upper left')
    else:
        ax.legend(bbox_to_anchor=(1.04, .5), loc="center left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if x_n is not None and title_samples and title:
        ax.set_title(f"Predictive Distribution of Training Samples "
                     f"{format_float_l(x_n)}")
    elif title:
        ax.set_title("Predictive Distribution of Training")


def plot_predictive_train_i(ax, nonlin_f_N, x, beta, m_prior,
                            var_prior_l,
                            i,
                            y=None,
                            x_n=None, t_n=None, y_ML=None, title=True,
                            xlabel="$x$", ylabel="$y$",
                            actual=True, title_samples=False):
    m_predictive = nonlin_f_N(m_prior[i])
    sigma_sq_predictive \
        = get_sigma_sq_predictive_N_j(nonlin_f_N, m_prior[i],
                                      var_prior_l[i], beta)
    if x_n is not None and t_n is not None and i != 0:
        x_i = x_n[:i-1+1]  # no sample first run, slice to end
        t_i = t_n[:i-1+1]  # no sample first run, slice to end
        pts_train_i = np.column_stack((x_i, t_i))
    else:
        x_i = None
        pts_train_i = None
    plot_predictive_train(ax, x, m_predictive,
                          sigma_sq_predictive,
                          y=y,
                          x_n=x_i, pts_train=pts_train_i, y_ML=y_ML,
                          title=title, xlabel=xlabel, ylabel=ylabel,
                          actual=actual, title_samples=title_samples)


def save_figure_i(fig, f_save, i):
    if f_save is not None:
        name, ext = splitext(f_save)
        name_i = name + f"_{i}"
        f_i = name_i + ext
        save_figure(fig, f_save=f_i)


def plot_predictive_train_iter(nonlin_f, x, beta, m_prior,
                               var_prior_l,
                               y=None,
                               x_n=None, t_n=None, y_ML=None, title=True,
                               xlabel="$x$", ylabel="$y$",
                               actual=True, title_samples=False,
                               f_save=None):
    nonlin_f_N = get_nonlin_f_x_j(nonlin_f, x)
    for i in range(len(m_prior)):
        fig, ax = plt.subplots()
        plot_predictive_train_i(ax, nonlin_f_N, x, beta, m_prior,
                                var_prior_l,
                                i,
                                y=y,
                                x_n=x_n, t_n=t_n, y_ML=y_ML, title=title,
                                xlabel=xlabel, ylabel=ylabel,
                                actual=actual, title_samples=title_samples)
        save_figure_i(fig, f_save, i)


def plot_pdf(ax, rv,
             bounds=(-1., 1., -1., 1.), res=(.01, .01)):
    x, y = np.mgrid[bounds[0]:bounds[1]:res[0], bounds[2]:bounds[3]:res[1]]
    pos = np.dstack((x, y))
    ax.contourf(x, y, rv.pdf(pos), cmap='viridis')


def plot_posterior_train_i(ax: Axes, m_prior, var_prior,
                           i,
                           bounds=(-1., 1., -1., 1.), res=(.01, .01),
                           m_actual=None,
                           p1_name="parameter 1", p2_name="parameter 2"):
    rv = multivariate_normal(mean=m_prior[i, 1:],
                             cov=var_prior[i, 1:, 1:])
    plot_pdf(ax, rv, bounds=bounds, res=res)
    if m_actual is not None:
        ax.scatter(m_actual[1], m_actual[2], color='r', label="actual")
        ax.legend(loc='upper left')
    ax.set_xlabel(p1_name)
    ax.set_ylabel(p2_name)
    ax.set_title("Posterior Distribution of Training")


def plot_posterior_train_iter(m_prior, var_prior,
                              bounds=(-1., 1., -1., 1.), res=(.01, .01),
                              m_actual=None,
                              p1_name="parameter 1", p2_name="parameter 2",
                              f_save=None):
    for i in range(len(m_prior)):
        fig, ax = plt.subplots()
        plot_posterior_train_i(ax, m_prior, var_prior, i,
                               bounds=bounds, res=res,
                               m_actual=m_actual,
                               p1_name=p1_name, p2_name=p2_name)
        save_figure_i(fig, f_save, i)


def plot_acq_train_i(ax: Axes, x, acq):
    ax.plot(x, acq)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$a$")
    ax.set_title("Acquisition Function of Training")


def plot_acq_train_iter(x, acq_l):
    for i in range(len(acq_l)):
        plt.figure()
        ax = plt.gca()
        plot_acq_train_i(ax, x, acq_l[i])


def plot_predictive_acq_train(x, m_predictive, sigma_sq_predictive,
                              acq,
                              y=None,
                              x_n=None, pts_train=None, y_ML=None, title=True,
                              xlabel="$x$", ylabel="$y$",
                              actual=True, title_samples=False):
    f, (a0, a1) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]},
                               figsize=(8, 6), layout='constrained')
    plot_predictive_train(a0, x, m_predictive,
                          sigma_sq_predictive,
                          y=y,
                          x_n=x_n, pts_train=pts_train, y_ML=y_ML,
                          title=title, xlabel=xlabel, ylabel=ylabel,
                          actual=actual, title_samples=title_samples)
    plot_acq_train_i(a1, x, acq)


def plot_predictive_acq_train_i(nonlin_f_N, x, beta, m_prior,
                                var_prior_l,
                                acq_l,
                                i,
                                y=None,
                                x_n=None, t_n=None, y_ML=None, title=True,
                                xlabel="$x$", ylabel="$y$",
                                actual=True, title_samples=False,
                                figsize=(8., 6.), f_save=None):
    if figsize is not None:
        f, (a0, a1) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]},
                                   figsize=figsize, layout='constrained')
    else:
        f, (a0, a1) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]},
                                   layout='constrained')
    plot_predictive_train_i(a0, nonlin_f_N, x, beta, m_prior, var_prior_l, i,
                            y=y, x_n=x_n, t_n=t_n, y_ML=y_ML, title=title,
                            xlabel=xlabel, ylabel=ylabel, actual=actual,
                            title_samples=title_samples)
    plot_acq_train_i(a1, x, acq_l[i])
    save_figure_i(f, f_save, i)


def plot_predictive_acq_train_iter(nonlin_f, x, beta, m_prior,
                                   var_prior_l,
                                   acq_l,
                                   y=None,
                                   x_n=None, t_n=None, y_ML=None, title=True,
                                   xlabel="$x$", ylabel="$y$",
                                   figsize=(8., 6.),
                                   actual=True, title_samples=False,
                                   f_save=None):
    nonlin_f_N = get_nonlin_f_x_j(nonlin_f, x)
    for i in range(len(m_prior)):
        plot_predictive_acq_train_i(nonlin_f_N, x, beta, m_prior,
                                    var_prior_l,
                                    acq_l,
                                    i,
                                    y=y,
                                    x_n=x_n, t_n=t_n, y_ML=y_ML, title=title,
                                    xlabel=xlabel, ylabel=ylabel,
                                    figsize=figsize,
                                    actual=actual, title_samples=title_samples,
                                    f_save=f_save)


def plot_w_rmse(w_act, m_N_l=None, w_ML_l=None, x_n=None):
    plt.figure()
    w_est_iter = np.arange(len(m_N_l))
    if w_ML_l is not None:
        w_ML_rmse = get_rmse_l(w_ML_l, w_act)
        plt.plot(w_est_iter, w_ML_rmse, label="$w_{ML}$")
    if m_N_l is not None:
        m_N_rmse = get_rmse_l(m_N_l, w_act)
        plt.plot(w_est_iter, m_N_rmse, label=r"post $\mu$")
    if m_N_l is not None and w_ML_l is not None:
        plt.yscale('symlog')
        plt.ylabel(r"symlog $\mathbf{w}$ RMSE")
    else:
        plt.ylabel(r"$\mathbf{w}$ RMSE")
    plt.legend()
    plt.xlabel("iter")
    if x_n is not None:
        plt.title(r"$\mathbf{w}$ estimation RMSE "
                  f"per iteration with samples {format_float_l(x_n)}")
    else:
        plt.title(r"$\mathbf{w}$ Estimation RMSE per Iteration")


def plot_w_i_err(w_act, i,
                 m_N_l=None, w_ML_l=None,
                 x_n=None, w_i_name=None):
    plt.figure()
    w_est_iter = np.arange(len(m_N_l))
    w_i_act = w_act[i]
    if w_ML_l is not None:
        w_i_ML_l = np.array([wi[i] for wi in w_ML_l])
        w_i_ML_err = w_i_ML_l - w_i_act
        plt.plot(w_est_iter, w_i_ML_err, label="$w_{ML}$")
    if m_N_l is not None:
        m_i_N_l = np.array([wi[i] for wi in m_N_l])
        m_i_N_err = m_i_N_l - w_i_act
        plt.plot(w_est_iter, m_i_N_err, label=r"post $\mu$")
    if w_ML_l is not None and m_N_l is not None:
        plt.yscale('symlog')
        if w_i_name is not None:
            plt.ylabel(f"symlog {w_i_name} error")
        else:
            plt.ylabel("symlog $w_i$ error")
    else:
        if w_i_name is not None:
            plt.ylabel(f"{w_i_name} error")
        else:
            plt.ylabel("$w_i$ error")
    plt.legend()
    plt.xlabel("iter")
    if x_n is not None:
        if w_i_name is not None:
            plt.title(f"{w_i_name} estimation error per iteration "
                      f"with samples {format_float_l(x_n)}")
        else:
            plt.title(f"$w_i$ estimation error per iteration "
                      f"with samples {format_float_l(x_n)}")
    else:
        plt.title("Estimation Error per Iteration")


def plot_predictive_rmse(nonlin_f, x, t, y,
                         m_N_l=None, w_ML_l=None,
                         x_n=None):
    nonlin_f_N = get_nonlin_f_x_j(nonlin_f, x)
    plt.show()
    if w_ML_l is not None:
        y_ML_l = [nonlin_f_N(w_ML_i) for w_ML_i in w_ML_l]
        mle_rmse_t = get_rmse_l(y_ML_l, t)
        mle_rmse_y = get_rmse_l(y_ML_l, y)
        plt.plot(np.arange(len(mle_rmse_t)), mle_rmse_t, color='C0',
                 label="$y_{ML}$, $t$", zorder=0)
        plt.plot(np.arange(len(mle_rmse_y)), mle_rmse_y, color='green',
                 label="$y_{ML}$, $y$", zorder=2)
    if m_N_l is not None:
        y_pred_l = np.array([nonlin_f_N(m_n_i) for m_n_i in m_N_l])
        predictive_rmse_t = get_rmse_l(y_pred_l, t)
        predictive_rmse_y = get_rmse_l(y_pred_l, y)
        plt.plot(np.arange(len(predictive_rmse_t)), predictive_rmse_t,
                 color='C1', label=r"pred $\mu$, $t$", zorder=1)
        plt.plot(np.arange(len(predictive_rmse_y)), predictive_rmse_y,
                 color='red', label=r"pred $\mu$, $y$", zorder=3)
    if w_ML_l is not None and m_N_l is not None:
        plt.yscale('symlog')
        plt.ylabel("symlog RMSE")
    else:
        plt.ylabel("RMSE")
    plt.legend()
    plt.xlabel("iter")
    if x_n is not None:
        plt.title("Estimation RMSE per iteration "
                  f"with samples {format_float_l(x_n)}")
    else:
        plt.title("Estimation Predictive RMSE per Iteration")


def label_id(id: str, ax: plt.Axes):
    if id is not None:
        ax.text(-.01, 1.1, id, va="top", ha="right",
                transform=ax.transAxes)


def save_figure(fig: plt.Figure, f_save: str | None = None):
    if f_save is not None:
        fig.savefig(f_save, bbox_inches='tight')


def plot_hist_series(x, bins=None, range=None, xlabel=None, title=None,
                     f_save=None,
                     label_font_size=None,
                     x_label_scinot=False,
                     title_font_size=None,
                     id=None):
    fig, ax = plt.subplots()
    ax.hist(x, bins=bins, range=range, histtype='stepfilled')
    if label_font_size is not None:
        ax.set_xlabel(xlabel, fontsize=label_font_size)
        ax.set_ylabel("count", fontsize=label_font_size)
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel("count")
    if x_label_scinot:
        ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    if title_font_size is not None:
        ax.set_title(title, fontsize=title_font_size)
    else:
        ax.set_title(title)
    label_id(id, ax)
    save_figure(fig, f_save=f_save)


def sort_spectrum_series(x_spect, y_spect):
    idx_sort = np.argsort(x_spect)
    x_spect_sort = np.empty_like(x_spect)
    y_spect_sort = np.empty_like(y_spect)
    for i in range(len(x_spect)):
        x_spect_sort[i] = x_spect[i, idx_sort[i]]
        y_spect_sort[i] = y_spect[i, idx_sort[i]]
    return x_spect_sort, y_spect_sort


def draw_spectrum(x_spect, y_spect, ax: plt.Axes,
                  color=None, alpha=.1, legend=None):
    if color is not None:
        scatter = ax.scatter(x_spect, y_spect,
                             marker='o',
                             color=color, alpha=alpha)
    else:
        scatter = ax.scatter(x_spect, y_spect,
                             marker='o', alpha=alpha)
    # if i == 0 and legend is not None:
    scatter.set_label(legend)


def plot_spectrum(x_spect, y_spect,
                  color=None, alpha=.1, legend=None):
    fig, ax = plt.subplots()
    draw_spectrum(x_spect, y_spect, ax,
                  color=color, alpha=alpha, legend=legend)


def draw_spectrum_series(x_spect, y_spect, ax: plt.Axes,
                         color=None, alpha=.1,
                         legend=None):
    for i in range(len(x_spect)):
        draw_spectrum(x_spect[i], y_spect[i], ax,
                      color=color, alpha=alpha, legend=legend)


def label_spectrum_series(ax: plt.Axes, xlabel=None, ylabel=None,
                          title=None,
                          label_font_size=None, title_font_size=None,
                          id=None,
                          xlim=None, ylim=None):
    if label_font_size is not None:
        ax.set_xlabel(xlabel, fontsize=label_font_size)
        ax.set_ylabel(ylabel, fontsize=label_font_size)
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    if title_font_size is not None:
        ax.set_title(title, fontsize=title_font_size)
    else:
        ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    label_id(id, ax)
    ax.legend()


def plot_spectrum_series(x_spect, y_spect,
                         color=None, alpha=.1,
                         legend="spectrum",
                         f_save=None, **kwargs):
    fig, ax = plt.subplots()
    draw_spectrum_series(x_spect, y_spect, ax,
                         color=color, alpha=alpha,
                         legend=legend)
    label_spectrum_series(ax, **kwargs)
    save_figure(fig, f_save=f_save)


def draw_spectrum_fit(x_domain: ArrayLike, w_l: Sequence,
                      fun: Callable, ax: plt.Axes,
                      scale_bounds: tuple[float, float, float, float] = None,
                      color=None, legend="fit"):
    for i, w in enumerate(w_l):
        y = fun(x_domain, w)
        if scale_bounds is not None:
            in_min, in_max, out_min, out_max = scale_bounds
            y = rescale_bounds_inv(y,
                                   in_min, in_max,
                                   out_min, out_max)
        if color is not None:
            line, = ax.plot(x_domain, y, zorder=1, color=color)
        else:
            line, = ax.plot(x_domain, y, zorder=1)
        if i == 0 and legend is not None:
            line.set_label(legend)


def plot_spectrum_series_fit(x_spect, y_spect, x_domain, w_l, fun,
                             f_save=None, scale_bounds=None,
                             color_fit=None, color_series=None,
                             alpha=.1,
                             fit_legend="fit", series_legend="spectrum",
                             **kwargs):
    fig, ax = plt.subplots()
    draw_spectrum_fit(x_domain, w_l, fun, ax,
                      scale_bounds=scale_bounds,
                      color=color_fit,
                      legend=fit_legend)
    draw_spectrum_series(x_spect, y_spect, ax,
                         color=color_series, alpha=alpha,
                         legend=series_legend)
    label_spectrum_series(ax, **kwargs)
    save_figure(fig, f_save=f_save)


def plot_spectrum_series_sort(x_spect, y_spect,
                              alpha=.1, **kwargs):
    x_spect_sort, y_spect_sort = sort_spectrum_series(x_spect, y_spect)
    plot_spectrum_series(x_spect_sort, y_spect_sort,
                         alpha=alpha, **kwargs)


def plot_spectrum_series_fit_sort(x_spect, y_spect, x_domain, w_l, fun,
                                  alpha=.1, **kwargs):
    x_spect_sort, y_spect_sort = sort_spectrum_series(x_spect, y_spect)
    plot_spectrum_series_fit(x_spect_sort, y_spect_sort, x_domain, w_l, fun,
                             alpha=alpha, **kwargs)


def plot_spectrum_quad(sample_series, t_series, barrier_fit, barrier_stddev_ML,
                       f_save=None):
    plt.figure(figsize=(30, 5), layout='constrained')
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": 16})
    plt.subplot(1, 4, 1)
    plot_hist_series(sample_series.flatten(), bins=100, xlabel="bias (V)",
                     title="Sample Location",
                     title_font_size=30, label_font_size=30)
    plt.subplot(1, 4, 2)
    plot_spectrum_series_sort(sample_series, t_series, xlabel="bias (V)",
                              ylabel="current", title="Spectrum Series",
                              title_font_size=30, label_font_size=30)
    plt.subplot(1, 4, 3)
    plot_hist_series(barrier_fit, bins=100, range=(.7, 1.),
                     xlabel="barrier fit (V)", title="Barrier",
                     label_font_size=30, title_font_size=30)
    plt.subplot(1, 4, 4)
    plot_hist_series(barrier_stddev_ML, bins=100, xlabel="barrier fit stddev",
                     title="Confidences",
                     label_font_size=30, title_font_size=30)
    if f_save is not None:
        plt.savefig(f_save, bbox_inches='tight')  # TODO: constrained layout


def plot_ts_compare(x, y_l, labels, xlabel, ylabel, title,
                    iter_skip=None, iter_skip_title=False,
                    stddev_map=None, leg_loc=None,
                    display_skip=True, color_list=None, leg_ord=None,
                    f_save=None):
    stddev_z = 0
    if iter_skip:
        x = x[iter_skip:]
        y_l = [y[iter_skip:] for y in y_l]
        if stddev_map is not None:
            stddev_map = {k: v[iter_skip:] for k, v in stddev_map.items()}
        if display_skip and iter_skip_title:
            title = title + f" (Skip First {iter_skip})"
    plt.show()
    for i in range(len(y_l)):
        if stddev_map is not None:
            plt.plot(x, y_l[i], label=labels[i], zorder=len(stddev_map)+i)
        else:
            if color_list is None:
                plt.plot(x, y_l[i], label=labels[i])
            else:
                plt.plot(x, y_l[i], label=labels[i], color=color_list[i])
        if stddev_map is not None and i in stddev_map:
            plt.fill_between(x,
                             y_l[i] - stddev_map[i],
                             y_l[i] + stddev_map[i],
                             color=f'C{i}', zorder=stddev_z, alpha=.2)
            stddev_z += 1
    if leg_loc is not None:
        plt.legend(loc=leg_loc[0], bbox_to_anchor=leg_loc[1:])
    else:
        if leg_ord is None:
            plt.legend()
        else:
            handles, labels = plt.gca().get_legend_handles_labels()
            plt.legend([handles[idx] for idx in leg_ord],
                       [labels[idx] for idx in leg_ord])
            # plt.legend([handles[idx] for idx in leg_ord],
            #            [labels[idx] for idx in leg_ord], loc='upper left')
    # plt.ylim(top=0.8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    if f_save is not None:
        plt.savefig(f_save)


def plot_perf_std(sample_ct, rt0, ct1, st1, alg0, alg1, xlabel, ylabel, title,
                  display_skip=True, color_list=None, leg_ord=None,
                  f_save=None):
    rt1 = ct1 + st1
    plot_ts_compare(sample_ct,
                    [rt0, ct1, st1, rt1],
                    [alg0 + " total",
                     alg1 + " compute", alg1 + " sample",
                     alg1 + " total"],
                    xlabel, ylabel, title,
                    display_skip=display_skip, color_list=color_list,
                    leg_ord=leg_ord, leg_loc=['center left', 1.04, .5],
                    f_save=f_save)


def plot_perf_std_survey(sample_ct_predet_std, samp_dur,
                         sample_survey_nlr,
                         sample_survey_apf,
                         f_save=None):
    std_series = sample_survey_nlr.series_l[sample_ct_predet_std]
    predet_std_t_avg = std_series.get_series_avg('perf_np')
    predet_std_run_time \
        = [predet_std_t_avg
           + sample_ct_predet_std
           * samp_dur] * sample_survey_nlr.exp_ct
    apf_sample_time = sample_survey_apf.exp_id_np * samp_dur
    plot_perf_std(
        sample_survey_apf.exp_id_np,
        predet_std_run_time,
        sample_survey_apf.perf_avg_l,
        apf_sample_time,
        "predet.", "PRISMA",
        "PRISMA sample count", "time (s)",
        f"Runtime Comparison PRISMA vs {sample_ct_predet_std} Predet. Samples",
        f_save=f_save
    )


def plot_perf_all(sample_ct, ct0, ct1, st0, st1, alg0, alg1,
                  xlabel, ylabel, title,
                  show_sample_time=True, show_compute_time=True,
                  color_list=None, f_save=None):
    rt0 = ct0 + st0
    rt1 = ct1 + st1
    if show_sample_time and show_compute_time:
        plot_ts_compare(sample_ct,
                        [ct0, ct1, st0, st1, rt0, rt1],
                        [alg0 + " compute", alg1 + " compute",
                         alg0 + " sample", alg1 + " sample",
                         alg0 + " total", alg1 + " runtime"],
                        xlabel, ylabel, title, color_list=color_list,
                        f_save=f_save)
    elif show_compute_time:
        plot_ts_compare(sample_ct,
                        [ct0, ct1, rt0, rt1],
                        [alg0 + " compute", alg1 + " compute",
                         alg0 + " total", alg1 + " total"],
                        xlabel, ylabel, title, color_list=color_list,
                        leg_loc=['center left', 1.04, .5],
                        f_save=f_save)
    else:
        plot_ts_compare(sample_ct,
                        [ct0, ct1],
                        [alg0 + " compute", alg1 + " compute"],
                        xlabel, ylabel, title, color_list=color_list,
                        f_save=f_save)


def plot_perf_all_survey(sample_survey_nlr,
                         sample_survey_apf,
                         samp_dur,
                         f_save=None):
    sample_time = sample_survey_apf.exp_id_np * samp_dur
    plot_perf_all(sample_survey_apf.exp_id_np,
                  sample_survey_nlr.perf_avg_l,
                  sample_survey_apf.perf_avg_l,
                  sample_time, sample_time,
                  "predet.", "PRISMA",
                  "sample count", "time (s)",
                  "Runtime Comparison PRISMA vs Predet.",
                  show_sample_time=False,
                  f_save=f_save
                  )


def get_err(p_err_abs_survey, p: int | None = None):
    if p is None:
        return np.mean(p_err_abs_survey, axis=1)
    else:
        return p_err_abs_survey[:, p]


def get_stddev(p_stddev_survey, p: int | None = None):
    if p is None:
        exp_ct = len(p_stddev_survey)
        avg_diag_np = np.empty(exp_ct)
        for i in range(exp_ct):
            avg_diag_np[i] = np.mean(np.diag(p_stddev_survey[i]))
        return avg_diag_np
    else:
        return p_stddev_survey[:, p, p]


def plot_p_error_survey(
        survey_predet, survey_apf,
        x_label, y_param,
        p: int | None = 1,
        leg_labels=["predet.", "PRISMA"],
        iter_skip=None, f_save=None):
    predet_p_err_abs_avg = get_err(survey_predet.popt_error_abs_avg, p=p)
    predet_p_err_abs_stddev = get_err(survey_predet.popt_error_abs_stddev, p=p)
    apf_p_err_abs_avg = get_err(survey_apf.m_error_abs_avg, p=p)
    apf_p_err_abs_stddev = get_err(survey_apf.m_error_abs_stddev, p=p)
    plot_ts_compare(
        survey_apf.exp_id_np,
        [predet_p_err_abs_avg,
         apf_p_err_abs_avg],
        leg_labels,
        x_label, f"{y_param} error",
        f"{y_param} Error Magnitude Comparison",
        stddev_map={0: predet_p_err_abs_stddev,
                    1: apf_p_err_abs_stddev},
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_error_ML_survey(
        survey_predet, survey_apf,
        x_label, y_param,
        p: int | None = 1,
        leg_labels=["predet.", "PRISMA"],
        iter_skip=None, f_save=None):
    predet_p_err_abs_avg = get_err(survey_predet.popt_error_abs_avg, p=p)
    predet_p_err_abs_stddev = get_err(survey_predet.popt_error_abs_stddev, p=p)
    apf_p_err_abs_avg = get_err(survey_apf.popt_error_abs_avg, p=p)
    apf_p_err_abs_stddev = get_err(survey_apf.popt_error_abs_stddev, p=p)
    plot_ts_compare(
        survey_apf.exp_id_np,
        [predet_p_err_abs_avg,
         apf_p_err_abs_avg],
        leg_labels,
        x_label, f"{y_param} ML error",
        f"{y_param} ML Error Magnitude",
        stddev_map={0: predet_p_err_abs_stddev,
                    1: apf_p_err_abs_stddev},
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_error_survey_all(
        survey_predet_10, survey_predet_33,
        survey_apf_10, survey_apf_33,
        x_label, y_param,
        p: int | None = 1,
        iter_skip=None, f_save=None):
    predet_10_p_err_abs_avg = get_err(survey_predet_10.popt_error_abs_avg, p=p)
    predet_33_p_err_abs_avg = get_err(survey_predet_33.popt_error_abs_avg, p=p)
    predet_10_p_err_abs_stddev \
        = get_err(survey_predet_10.popt_error_abs_stddev, p=p)
    predet_33_p_err_abs_stddev \
        = get_err(survey_predet_33.popt_error_abs_stddev, p=p)
    apf_10_p_err_abs_avg = get_err(survey_apf_10.m_error_abs_avg, p=p)
    apf_33_p_err_abs_avg = get_err(survey_apf_33.m_error_abs_avg, p=p)
    apf_10_p_err_abs_stddev = get_err(survey_apf_10.m_error_abs_stddev, p=p)
    apf_33_p_err_abs_stddev = get_err(survey_apf_33.m_error_abs_stddev, p=p)
    plot_ts_compare(
        survey_predet_10.exp_id_np,
        [predet_10_p_err_abs_avg, predet_33_p_err_abs_avg,
         apf_10_p_err_abs_avg, apf_33_p_err_abs_avg],
        ["predet. 10", "predet. 33", "PRISMA 10", "PRISMA 33"],
        x_label, f"{y_param} error",
        f"{y_param} Error Magnitude Comparison",
        stddev_map={0: predet_10_p_err_abs_stddev,
                    1: predet_33_p_err_abs_stddev,
                    2: apf_10_p_err_abs_stddev,
                    3: apf_33_p_err_abs_stddev},
        leg_loc=['center left', 1.04, .5],
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_error_ML_survey_all(
        survey_predet_10, survey_predet_33,
        survey_apf_10, survey_apf_33,
        x_label, y_param,
        p: int | None = 1,
        iter_skip=None, f_save=None):
    predet_10_p_err_abs_avg = get_err(survey_predet_10.popt_error_abs_avg, p=p)
    predet_33_p_err_abs_avg = get_err(survey_predet_33.popt_error_abs_avg, p=p)
    predet_10_p_err_abs_stddev \
        = get_err(survey_predet_10.popt_error_abs_stddev, p=p)
    predet_33_p_err_abs_stddev \
        = get_err(survey_predet_33.popt_error_abs_stddev, p=p)
    apf_10_p_err_abs_avg = get_err(survey_apf_10.popt_error_abs_avg, p=p)
    apf_33_p_err_abs_avg = get_err(survey_apf_33.popt_error_abs_avg, p=p)
    apf_10_p_err_abs_stddev = get_err(survey_apf_10.popt_error_abs_stddev, p=p)
    apf_33_p_err_abs_stddev = get_err(survey_apf_33.popt_error_abs_stddev, p=p)
    plot_ts_compare(
        survey_predet_10.exp_id_np,
        [predet_10_p_err_abs_avg, predet_33_p_err_abs_avg,
         apf_10_p_err_abs_avg, apf_33_p_err_abs_avg],
        ["predet. 10", "predet. 33", "PRISMA 10", "PRISMA 33"],
        x_label, f"{y_param} error",
        f"{y_param} Error Magnitude Comparison",
        stddev_map={0: predet_10_p_err_abs_stddev,
                    1: predet_33_p_err_abs_stddev,
                    2: apf_10_p_err_abs_stddev,
                    3: apf_33_p_err_abs_stddev},
        leg_loc=['center left', 1.04, .5],
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_stddev_survey(
        survey_predet, survey_apf,
        x_label, y_param,
        p: int | None = 1,
        leg_labels=["predet.", "PRISMA"],
        iter_skip=None, f_save=None):
    predet_p_stddev_avg = get_stddev(survey_predet.pcov_stddev_avg, p=p)
    predet_p_stddev_stddev = get_stddev(survey_predet.pcov_stddev_stddev, p=p)
    apf_p_stddev_avg = get_stddev(survey_apf.m_stddev_ML_avg, p=p)
    apf_p_stddev_stddev = get_stddev(survey_apf.m_stddev_ML_stddev, p=p)
    plot_ts_compare(
        survey_apf.exp_id_np,
        [predet_p_stddev_avg,
         apf_p_stddev_avg],
        leg_labels,
        x_label, f"{y_param} confidence" r" (1$\sigma$)",
        f"{y_param} Confidence PRISMA FIM",
        stddev_map={0: predet_p_stddev_stddev,
                    1: apf_p_stddev_stddev},
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_post_stddev_survey(
        survey_predet, survey_apf,
        x_label, y_param,
        p: int | None = 1,
        leg_labels=["predet.", "PRISMA"],
        iter_skip=None, f_save=None):
    predet_p_stddev_avg = get_stddev(survey_predet.pcov_stddev_avg, p=p)
    predet_p_stddev_stddev = get_stddev(survey_predet.pcov_stddev_stddev, p=p)
    apf_p_stddev_avg = get_stddev(survey_apf.m_stddev_avg, p=p)
    apf_p_stddev_stddev = get_stddev(survey_apf.m_stddev_stddev, p=p)
    plot_ts_compare(
        survey_apf.exp_id_np,
        [predet_p_stddev_avg,
         apf_p_stddev_avg],
        leg_labels,
        x_label, f"{y_param} confidence" r" (1$\sigma$)",
        f"{y_param} Confidence PRISMA Posterior",
        stddev_map={0: predet_p_stddev_stddev,
                    1: apf_p_stddev_stddev},
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_stddev_survey_all(
        survey_predet_10, survey_predet_33,
        survey_apf_10, survey_apf_33,
        x_label, y_param,
        p: int | None = 1,
        iter_skip=None, f_save=None):
    predet_10_p_stddev_avg = get_stddev(survey_predet_10.pcov_stddev_avg, p=p)
    predet_33_p_stddev_avg = get_stddev(survey_predet_33.pcov_stddev_avg, p=p)
    predet_10_p_stddev_stddev \
        = get_stddev(survey_predet_10.pcov_stddev_stddev, p=p)
    predet_33_p_stddev_stddev \
        = get_stddev(survey_predet_33.pcov_stddev_stddev, p=p)
    apf_10_p_stddev_avg = get_stddev(survey_apf_10.m_stddev_ML_avg, p=p)
    apf_33_p_stddev_avg = get_stddev(survey_apf_33.m_stddev_ML_avg, p=p)
    apf_10_p_stddev_stddev = get_stddev(survey_apf_10.m_stddev_ML_stddev, p=p)
    apf_33_p_stddev_stddev = get_stddev(survey_apf_33.m_stddev_ML_stddev, p=p)
    plot_ts_compare(
        survey_predet_10.exp_id_np,
        [predet_10_p_stddev_avg, predet_33_p_stddev_avg,
         apf_10_p_stddev_avg, apf_33_p_stddev_avg],
        ["predet. 10", "predet. 33", "PRISMA 10", "PRISMA 33"],
        x_label, f"{y_param} confidence" r" (1$\sigma$)",
        f"{y_param} Confidence PRISMA FIM",
        stddev_map={0: predet_10_p_stddev_stddev,
                    1: predet_33_p_stddev_stddev,
                    2: apf_10_p_stddev_stddev,
                    3: apf_33_p_stddev_stddev},
        leg_loc=['center left', 1.04, .5],
        iter_skip=iter_skip,
        f_save=f_save
    )


def plot_p_post_stddev_survey_all(
        survey_predet_10, survey_predet_33,
        survey_apf_10, survey_apf_33,
        x_label, y_param,
        p: int | None = 1,
        iter_skip=None, f_save=None):
    predet_10_p_stddev_avg = get_stddev(survey_predet_10.pcov_stddev_avg, p=p)
    predet_33_p_stddev_avg = get_stddev(survey_predet_33.pcov_stddev_avg, p=p)
    predet_10_p_stddev_stddev \
        = get_stddev(survey_predet_10.pcov_stddev_stddev, p=p)
    predet_33_p_stddev_stddev \
        = get_stddev(survey_predet_33.pcov_stddev_stddev, p=p)
    apf_10_p_stddev_avg = get_stddev(survey_apf_10.m_stddev_avg, p=p)
    apf_33_p_stddev_avg = get_stddev(survey_apf_33.m_stddev_avg, p=p)
    apf_10_p_stddev_stddev = get_stddev(survey_apf_10.m_stddev_stddev, p=p)
    apf_33_p_stddev_stddev = get_stddev(survey_apf_33.m_stddev_stddev, p=p)
    plot_ts_compare(
        survey_predet_10.exp_id_np,
        [predet_10_p_stddev_avg, predet_33_p_stddev_avg,
         apf_10_p_stddev_avg, apf_33_p_stddev_avg],
        ["predet. 10", "predet. 33", "PRISMA 10", "PRISMA 33"],
        x_label, f"{y_param} confidence" r" (1$\sigma$)",
        f"{y_param} Confidence PRISMA Posterior",
        stddev_map={0: predet_10_p_stddev_stddev,
                    1: predet_33_p_stddev_stddev,
                    2: apf_10_p_stddev_stddev,
                    3: apf_33_p_stddev_stddev},
        leg_loc=['center left', 1.04, .5],
        iter_skip=iter_skip,
        f_save=f_save
    )
