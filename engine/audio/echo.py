"""Stage 7 echo / room-reverb reduction filter chain (DSP baseline, offline)."""

from __future__ import annotations

from typing import List


def build_echo_reduction_af(strength: float = 0.0) -> List[str]:
    """Build FFmpeg DSP echo/reverb tail attenuation filter chain.

    Note: This is a classical gate + spectral denoise baseline. Neural dereverb
    requires a licence-reviewed ONNX model weight.
    """
    s = max(0.0, min(1.0, float(strength)))
    if s < 1e-4:
        return []
    gate_thresh = round(0.015 + s * 0.045, 4)
    gate_range = round(0.5 - s * 0.35, 3)  # attenuate reverb tails
    nr = round(6.0 + s * 14.0, 1)
    return [
        "highpass=f=85",
        f"agate=threshold={gate_thresh}:ratio=2.5:attack=10:release=180:range={gate_range}",
        f"afftdn=nr={nr}:nf=-28",
    ]
