from collections import OrderedDict
import numpy as np


def laws():
    """Only the offline compiler and the reference tests may call these."""
    return OrderedDict(
        product=lambda x: x[:, 0]*x[:, 1],
        schur=lambda x: x[:, 0]**2/(1+.2*x[:, 1]),
        diffusion=lambda x: x[:, 0]*np.exp(-.4*x[:, 0]**2*(1+.4*x[:, 1])+.2*x[:, 1]),
        phase=lambda x: np.sin(1.5*x[:, 0])*np.exp(-.25*(x[:, 0]-.6*x[:, 1])**2),
        heat=lambda x: np.exp(-.6*(x[:, 0]**2+x[:, 1]**2)+.32*x[:, 0]*x[:, 1]),
        wave=lambda x: np.cos(1.2*x[:, 0]*x[:, 1]+.25*x[:, 1])*np.exp(-.35*(x*x).sum(1)),
        log_survival=lambda x: np.log1p(-.2*x[:, 0]*x[:, 1]),
        flux=lambda x: np.sin(x[:, 0]*(1+.4*x[:, 1])),
    )


def pivot_laws():
    return OrderedDict(
        elimination=lambda v: v[:, 0] - v[:, 1]*v[:, 2]/(1+.2*v[:, 3]),
        coupled=lambda v: v[:, 0] - v[:, 1]*v[:, 2]*(1+.1*v[:, 0]*v[:, 3]) + .05*v[:, 3]**3,
    )
