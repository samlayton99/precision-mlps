"""Default v1 installation. Offline names and callables do not run in forward."""

import numpy as np

from src.quill_machine import Instruction as I

from .catalog import frozen_machine, resident
from .laws import ExtendedMachine
from .recurrent import RecurrentCPU


def pair_laws():
    return {
        "log_cauchy": lambda x: -np.log1p(0.16 * (x[:, 0] - x[:, 1]) ** 2),
        "log_rbf": lambda x: -0.2 * (x[:, 0] - x[:, 1]) ** 2,
        "exp": lambda x: np.exp(x[:, 0]),
        "failure_complement": lambda x: -np.expm1(x[:, 0]),
    }


def pair_programs():
    return {
        name: [I("mxm", 2, 0, 1, first), I("zip", 3, 2, 2, second)]
        for name, first, second in (
            ("two_hop", "log_survival", "failure_complement"),
            ("product_cauchy", "log_cauchy", "exp"),
            ("gaussian", "log_rbf", "exp"),
            ("exponential_dot", "product", "exp"),
        )
    }


def programs():
    return {**resident(), **pair_programs()}


def build_cpu():
    return RecurrentCPU(
        ExtendedMachine(frozen_machine(), pair_laws()), programs()
    ).eval()
