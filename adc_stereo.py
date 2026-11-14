import numpy as np
from import_file import imp
from adc import adc_any_bit, dithering
import soundfile as sf
from signals import ImportSignal

brams = "import/Symphony3_fixed.flac"
crimson = "import/Crimson_faces.flac"
info = sf.info(crimson)

print(info.subtype)
print(info.subtype_info)
print(info.format, info.samplerate, info.channels, info.duration)

data, fs, t = imp(file_name=crimson)
v_min, v_max = data.min(), data.max()

BITS = 8
restored = []
for ch in [0, 1]:
    signal = ImportSignal(data=data[:, ch], fs=fs, t=t)
    sig_d, _, _ = dithering(signal_obj=signal, v_min=v_min, v_max=v_max, bits=BITS)
    _, restore = adc_any_bit(signal_obj=sig_d, v_min=v_min, v_max=v_max, bits=BITS)
    restored.append(restore.data)

restore_data = np.column_stack(restored)

sf.write(f"audio/Crimson_{BITS}bit_dithering.flac", restore_data, fs, subtype="PCM_24")

