import numpy as np
import copy
from math import comb


def adc_any_bit(signal_obj, bits: int, v_min: float = None, v_max: float = None):
    analog_signal = np.asarray(signal_obj.data, dtype=float)

    if v_min is None:
        v_min = analog_signal.min()
    if v_max is None:
        v_max = analog_signal.max()

    num_levels = 2 ** bits
    step = (v_max - v_min) / num_levels

    clipped = np.clip(analog_signal, v_min, v_max)

    codes = np.minimum(((clipped - v_min) / step).astype(int), num_levels - 1)

    restored_voltage = v_min + (codes + 0.5) * step

    digital_signal = copy.deepcopy(signal_obj)
    restored_signal = copy.deepcopy(signal_obj)
    digital_signal.data = codes
    restored_signal.data = restored_voltage

    return digital_signal, restored_signal

def adc_any_bit_ns(signal_obj, bits: int, v_min: float = None, v_max: float = None, order: int = 1):
    x = np.asarray(signal_obj.data, dtype=float)

    if v_min is None:
        v_min = x.min()
    if v_max is None:
        v_max = x.max()

    num_levels = 2 ** bits
    step = (v_max - v_min) / num_levels

    # коэффициенты обратной связи: для order=3 -> [3, -3, 1]
    coef = [(-1) ** (k + 1) * comb(order, k) for k in range(1, order + 1)]

    codes = np.empty(len(x), dtype=np.int64)
    restored_voltage = np.empty(len(x), dtype=float)
    errs = [0.0] * order          # errs[0] = e[n-1], errs[1] = e[n-2], ...

    for n in range(len(x)):
        v = x[n]
        for k in range(order):
            v += coef[k] * errs[k]       # даёт -3e1 + 3e2 - e3 для order=3

        c = int((min(max(v, v_min), v_max) - v_min) / step)
        c = min(c, num_levels - 1)
        q = v_min + (c + 0.5) * step

        errs = [q - v] + errs[:-1]       # сдвиг истории ошибок

        codes[n] = c
        restored_voltage[n] = q

    digital_signal = copy.deepcopy(signal_obj)
    restored_signal = copy.deepcopy(signal_obj)
    digital_signal.data = codes
    restored_signal.data = restored_voltage
    return digital_signal, restored_signal


def dithering(bits: int, signal_obj: object, v_min: float = None, v_max: float = None, seed: int = 0):
    x = np.asarray(signal_obj.data, dtype=float)

    if v_min is None:
        v_min = x.min()
    if v_max is None:
        v_max = x.max()
    step = (v_max - v_min) / 2 ** bits

    rng = np.random.default_rng(seed)
    # TPDF: сумма двух равномерных шумов, форма совпадает с x
    dither = (rng.uniform(-step / 2, step / 2, x.shape)
              + rng.uniform(-step / 2, step / 2, x.shape))

    sig_d = copy.deepcopy(signal_obj)
    sig_d.data = x + dither
    return sig_d, v_min, v_max
