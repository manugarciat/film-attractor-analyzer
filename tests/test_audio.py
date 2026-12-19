import numpy as np
import pytest

from src.audio import BLOCK, RATE, measure


def tone(hz):
    x = np.sin(2*np.pi*hz*np.arange(BLOCK)/RATE)
    return np.column_stack([x,-x])


def test_audio_antiphase_and_spectrum():
    m, spec = measure(tone(1000))
    assert m['audio_dbfs'] == pytest.approx(-3.0103,abs=.001)
    assert m['centroid_hz'] == pytest.approx(1000,abs=1)
    assert m['spectral_flux'] is None
    assert measure(tone(1000),spec)[0]['spectral_flux'] == pytest.approx(0)
    assert measure(tone(2000),spec)[0]['spectral_flux'] > .99


def test_silence():
    m, spec = measure(np.zeros((BLOCK,2)))
    assert m['audio_dbfs'] == -120
    assert spec is None and m['centroid_hz'] is None
