import numpy as np
from os.path import join, exists

# TODO: use pathlib instead of os.path?


def get_savedir_fpath(save_dir, fname):
    return join(save_dir, fname)


def check_savedir_fpath(save_dir, fname):
    return exists(get_savedir_fpath(save_dir, fname))


def save_np_val(save_dir, fname, x):
    np.save(get_savedir_fpath(save_dir, fname), x)


def load_np_val(save_dir, fname):
    return np.load(get_savedir_fpath(save_dir, fname))
