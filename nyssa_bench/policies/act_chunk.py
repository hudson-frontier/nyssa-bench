"""Temporal ensembling over decoded ACT commands."""

from collections import deque

import numpy as np

from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.loaders import close_model, reset_model


class ACTEnsemble(Policy):
    def __init__(self, predictor, *, chunk_size, low, high, coefficient=0.01):
        self.predictor = predictor
        self.low, self.high = (np.asarray(v, dtype=float).copy() for v in (low, high))
        if (
            self.low.ndim != 1
            or not self.low.size
            or self.low.shape != self.high.shape
            or not np.isfinite([self.low, self.high]).all()
            or np.any(self.low > self.high)
        ):
            raise ValueError("invalid actuator bounds")
        if (
            type(chunk_size) is not int
            or chunk_size < 1
            or type(coefficient) not in (int, float)
            or not np.isfinite(coefficient)
        ):
            raise ValueError("invalid ACT horizon or coefficient")
        self.coefficient = coefficient
        self.plans = deque(maxlen=chunk_size)
        self.ready = self.closed = False

    def reset(self, task=None, seed=None):
        if self.closed:
            raise RuntimeError("closed")
        self.ready = False
        self.plans.clear()
        reset_model(self.predictor, task=task, seed=seed)
        self.ready = True

    def act(self, observation):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        plan = np.asarray(self.predictor.predict_action_chunk(observation))
        if (
            plan.shape != (self.plans.maxlen, len(self.low))
            or plan.dtype.kind not in "iuf"
            or not np.isfinite(plan).all()
            or np.any(plan < self.low)
            or np.any(plan > self.high)
        ):
            raise ValueError("invalid ACT chunk")
        self.plans.append(plan.copy())
        aligned = np.stack(
            [p[len(self.plans) - 1 - i] for i, p in enumerate(self.plans)]
        )
        age = np.arange(len(self.plans), dtype=float)
        if self.coefficient < 0:
            age = age[::-1]
        with np.errstate(over="ignore"):
            weights = np.exp(-abs(self.coefficient) * age)
        command = np.average(aligned, axis=0, weights=weights)
        if not np.isfinite(command).all():
            raise ValueError("ensemble overflow")
        self.ready = True
        return command

    def close(self):
        if not self.closed:
            self.closed = True
            self.ready = False
            self.plans.clear()
            close_model(self.predictor)
