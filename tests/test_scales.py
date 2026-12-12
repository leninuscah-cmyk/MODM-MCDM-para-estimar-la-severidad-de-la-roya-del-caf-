import numpy as np
from cafemmf.scales import oirsa_level, esgario_level


def test_oirsa_limits():
    assert oirsa_level(0) == 0
    assert oirsa_level(0.5) == 1 and oirsa_level(5) == 1
    assert oirsa_level(5.01) == 2 and oirsa_level(20) == 2
    assert oirsa_level(20.01) == 3 and oirsa_level(50) == 3
    assert oirsa_level(50.01) == 4


def test_esgario_limits():
    assert esgario_level(0.05) == 0
    assert esgario_level(0.1) == 1 and esgario_level(5) == 1
    assert esgario_level(7) == 2 and esgario_level(12) == 3 and esgario_level(30) == 4


def test_vectorized():
    np.testing.assert_array_equal(oirsa_level([0, 3, 10, 30, 60]), [0, 1, 2, 3, 4])
