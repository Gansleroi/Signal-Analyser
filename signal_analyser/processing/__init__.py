"""Signal processing algorithms."""

from .adc import adc_any_bit, adc_any_bit_ns, dithering
from .filters import FIRFilter, IIRFilter

__all__ = ["FIRFilter", "IIRFilter", "adc_any_bit", "adc_any_bit_ns", "dithering"]
