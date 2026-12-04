"""Pruebas de src/metrics.py con máscaras cuyo Dice se calcula a mano."""
import numpy as np
import pytest

from src.metrics import DiceAccumulator, dice


def cuadro(x0: int, x1: int, n: int = 10) -> np.ndarray:
    m = np.zeros((n, n), bool)
    m[:, x0:x1] = True
    return m


def test_dice_identicas_es_1():
    assert dice(cuadro(2, 6), cuadro(2, 6)) == 1.0


def test_dice_sin_solape_es_0():
    assert dice(cuadro(0, 3), cuadro(5, 8)) == 0.0


def test_dice_solape_parcial():
    # 40 y 40 píxeles, 20 en común: 2*20 / 80 = 0,5
    assert dice(cuadro(0, 4), cuadro(2, 6)) == pytest.approx(0.5)


def test_dice_ambas_vacias_es_1():
    vacia = np.zeros((10, 10), bool)
    assert dice(vacia, vacia) == 1.0


def test_dice_una_vacia_es_0():
    assert dice(np.zeros((10, 10), bool), cuadro(2, 6)) == 0.0


def test_acumulador_promedia_por_imagen():
    acc = DiceAccumulator()
    gt = np.stack([cuadro(0, 4), cuadro(2, 6), cuadro(4, 8)]).astype(np.uint8)
    acc.update(gt, gt)                                                  # Dice 1 en las tres estructuras
    pred = np.stack([cuadro(2, 6), cuadro(2, 6), cuadro(4, 8)]).astype(np.uint8)
    acc.update(pred, gt)                                                # pulmón der. 0,5; resto 1
    s = acc.summary()
    assert s["n"] == 2
    assert s["dice_pulmon_der"] == pytest.approx(0.75)
    assert s["dice_pulmon_izq"] == pytest.approx(1.0)
    assert s["dice_corazon"] == pytest.approx(1.0)
    assert s["dice_medio"] == pytest.approx((0.75 + 1 + 1) / 3)
