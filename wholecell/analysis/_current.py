"""
_current.py
-----------
Shared helpers for reading injected current out of a sweep's current trace.

The trace comes from ``Recording.get_current_trace`` (or the third array of
``get_sweep_arrays``), which honours the recording's current source: the
protocol waveform by default, or a recorded ADC channel.
"""

from __future__ import annotations

import numpy as np


def epoch_mean_current(
    current: np.ndarray,
    start_sample: int,
    end_sample: int,
) -> float:
    """Return mean current over a sample window, ignoring NaN."""
    segment = current[start_sample:end_sample]
    valid = segment[~np.isnan(segment)]
    return float(np.mean(valid)) if len(valid) > 0 else float("nan")


def holding_current(
    rec,
    current: np.ndarray,
    sweep_index: int,
    step_epoch_index: int,
) -> float:
    """Mean current just before the step (the holding/bias level).

    Uses the epoch before the step. For the first epoch, uses the pre-epoch
    holding segment that every ABF sweep starts with; 0.0 if there is none.
    """
    try:
        if step_epoch_index > 0:
            ep = rec.get_epoch(sweep_index, step_epoch_index - 1)
            return epoch_mean_current(current, ep.start_sample, ep.end_sample)
        ep = rec.get_epoch(sweep_index, step_epoch_index)
    except (IndexError, RuntimeError):
        return 0.0
    if ep.start_sample <= 0:
        return 0.0
    value = epoch_mean_current(current, 0, ep.start_sample)
    return 0.0 if np.isnan(value) else value


def step_delta_current(
    rec,
    current: np.ndarray,
    sweep_index: int,
    step_epoch_index: int,
) -> tuple[float, float, float]:
    """Return ``(step_pA, holding_pA, delta_pA)`` for one step epoch.

    ``delta_pA = step_pA - holding_pA`` is the current the step adds on top
    of any bias, which is what Rin and depolarising-step checks need.
    """
    ep = rec.get_epoch(sweep_index, step_epoch_index)
    step = epoch_mean_current(current, ep.start_sample, ep.end_sample)
    hold = holding_current(rec, current, sweep_index, step_epoch_index)
    return step, hold, step - hold


def mean_step_delta_current(recordings: dict, refs, step_epoch_index: int) -> float:
    """Mean step-minus-holding current (pA) across sweeps.

    Used by averaged passive analysis, where one ΔI pairs with the averaged
    voltage trace. Each sweep's current comes from its recording's active
    current source.
    """
    deltas = []
    for ref in refs:
        rec = recordings[ref.filename]
        current = rec.get_current_trace(ref.sweep_index)
        deltas.append(
            step_delta_current(rec, current, ref.sweep_index, step_epoch_index)[2]
        )
    return float(np.nanmean(deltas)) if deltas else float("nan")
