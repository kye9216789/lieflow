import math

import numpy as np


def poses():
    angles = np.array([0, 1e-12, 1e-7, 1e-4, 1.2, math.pi - 1e-4])
    q = np.zeros((len(angles), 7))
    q[:, 0] = np.cos(angles / 2)
    q[:, 1:4] = np.sin(angles[:, None] / 2) * np.array([2, -1, 2]) / 3
    q[:, 4:] = [0.4, 0.2, -0.3]
    q[:, :4] *= 2.3
    return np.vstack([q, q * [-1, -1, -1, -1, 1, 1, 1]])


def flow(lf, split, k, b, target, u):
    minus = lf.split_se3_rminus if split else lf.se3_rminus
    plus = lf.split_se3_rplus if split else lf.se3_rplus
    jets = lf.chronopath_split_se3_jets if split else lf.chronopath_se3_jets
    velocity = minus(target, b)
    truth = plus(b, 0.6 * velocity)
    predicted = b
    for _ in range(4):
        predicted = plus(predicted, 0.2 * minus(target, predicted))
    error = minus(predicted, truth)
    y = jets(3, k, predicted, s_query=u, frame="world", return_jerk=True)
    return (error * error).sum() + sum((a * a).sum() * 1e-5 for a in y)
