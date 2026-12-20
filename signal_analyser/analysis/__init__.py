"""Frequency-domain and decomposition analysis."""

from .emd import EMDAnalyzer
from .psd import PSD
from .spectrum import Spectr, Spectrum

__all__ = ["EMDAnalyzer", "PSD", "Spectr", "Spectrum"]
