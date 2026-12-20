import copy
from math import comb

import numpy as np

from signals.base import SampledSignal


def _parameters(signal_obj, bits, v_min, v_max):
    # float64 must represent the half-step at each code.
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or not 1 <= bits <= 52:
        raise ValueError("Разрядность должна быть целым числом от 1 до 52")
    x = np.asarray(signal_obj.data, dtype=float)
    if not x.size or x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("Нужен непустой сигнал с конечными значениями")
    automatic = v_min is None and v_max is None
    low = float(x.min() if v_min is None else v_min)
    high = float(x.max() if v_max is None else v_max)
    levels = 1 << int(bits)
    step = (high - low) / levels
    if not np.isfinite(step) or step < 0 or (step == 0 and not (automatic and low == high)):
        raise ValueError("Недопустимый диапазон АЦП")
    return x, low, high, levels, step


def _with_data(signal_obj, data):
    result = copy.deepcopy(signal_obj)
    result.data = data
    return result


def adc_any_bit(signal_obj: SampledSignal, bits: int, v_min=None, v_max=None):
    """Mid-rise ADC. A constant auto-ranged signal uses code zero."""
    x, low, high, levels, step = _parameters(signal_obj, bits, v_min, v_max)
    if step == 0:
        codes = np.zeros_like(x, dtype=np.int64)
    else:
        codes = ((np.clip(x, low, high) - low) / step).astype(np.int64)
        np.minimum(codes, levels - 1, out=codes)
    return _with_data(signal_obj, codes), _with_data(signal_obj, low + (codes + 0.5) * step)


def adc_any_bit_ns(signal_obj: SampledSignal, bits: int, v_min=None, v_max=None, order: int = 1):
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("Порядок должен быть неотрицательным целым числом")
    x, low, high, levels, step = _parameters(signal_obj, bits, v_min, v_max)
    if not step or not order:
        return adc_any_bit(signal_obj, bits, v_min, v_max)

    coefficients = [(-1) ** k * comb(order, k) for k in range(1, order + 1)]
    errors = [0.0] * order
    codes = np.empty_like(x, dtype=np.int64)
    restored = np.empty_like(x)
    for n, sample in enumerate(x):
        # Feedback for NTF = (1 - z^-1)^order, independently per channel.
        value = sample + sum(c * e for c, e in zip(coefficients, errors))
        code = ((np.clip(value, low, high) - low) / step).astype(np.int64)
        codes[n] = np.minimum(code, levels - 1)
        restored[n] = low + (codes[n] + 0.5) * step
        errors = [np.clip(restored[n] - value, -step, step)] + errors[:-1]
    return _with_data(signal_obj, codes), _with_data(signal_obj, restored)


def dithering(bits: int, signal_obj: SampledSignal, v_min=None, v_max=None, seed: int = 0):
    x, low, high, _, step = _parameters(signal_obj, bits, v_min, v_max)
    rng = np.random.default_rng(seed)
    dither = rng.uniform(-step / 2, step / 2, x.shape) + rng.uniform(-step / 2, step / 2, x.shape)
    return _with_data(signal_obj, x + dither), low, high
