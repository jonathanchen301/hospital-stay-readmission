"""Stable losses built from the public Value API."""

from __future__ import annotations

from hospital_stay_readmission.autograd.value import Value


def log_loss_from_logits(logits: Value, labels: Value) -> Value:
    if not isinstance(logits, Value) or not isinstance(labels, Value):
        raise TypeError("log_loss_from_logits requires both arguments to be Value")
    return (logits.softplus() - labels * logits).mean()
