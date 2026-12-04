"""Pruebas de src/ctr.py con máscaras artificiales cuyo índice cardiotorácico se conoce de antemano."""
import numpy as np
import pytest

from src.ctr import mayor_componente, medir


def torax(corazon_x0: int, corazon_x1: int) -> np.ndarray:
    """Pulmones fijos (borde externo en x=48 y x=207) y un corazón de corazon_x0 a corazon_x1 (excluido)."""
    m = np.zeros((3, 256, 256), np.uint8)
    m[0, 60:200, 48:120] = 1     # pulmón derecho (izquierda de la imagen)
    m[1, 60:200, 136:208] = 1    # pulmón izquierdo (derecha de la imagen)
    m[2, 120:190, corazon_x0:corazon_x1] = 1
    return m


def test_corazon_centrado():
    r = medir(torax(88, 168))
    assert r["ID"] == pytest.approx(159)
    assert r["linea_media"] == pytest.approx(127.5)
    assert r["MRD"] == pytest.approx(39.5)
    assert r["MLD"] == pytest.approx(39.5)
    assert r["ICT"] == pytest.approx(79 / 159)


def test_cardiomegalia_supera_0_5():
    # Corazón de x=60 a x=199: más ancho que la mitad del tórax.
    r = medir(torax(60, 200))
    assert r["ICT"] == pytest.approx((67.5 + 71.5) / 159)
    assert r["ICT"] > 0.5


def test_corazon_desplazado_no_cruza_la_linea_media():
    # Todo el corazón a la derecha de la línea media (127,5): MRD se recorta a 0.
    r = medir(torax(140, 180))
    assert r["MRD"] == 0.0
    assert r["MLD"] == pytest.approx(179 - 127.5)
    assert r["ICT"] == pytest.approx((179 - 127.5) / 159)


def test_conversion_a_cm():
    r = medir(torax(88, 168), mm_por_px=0.5)
    assert r["ID_cm"] == pytest.approx(159 * 0.5 / 10)
    assert r["MRD_cm"] == pytest.approx(39.5 * 0.5 / 10)
    assert r["MLD_cm"] == pytest.approx(39.5 * 0.5 / 10)


def test_isla_suelta_no_infla_el_corazon():
    m = torax(88, 168)
    m[2, 10:13, 230:233] = 1     # 9 píxeles sueltos lejos del corazón
    assert medir(m)["ICT"] == pytest.approx(79 / 159)


@pytest.mark.parametrize("falta", [0, 1, 2])
def test_falta_una_estructura_devuelve_nan(falta):
    m = torax(88, 168)
    m[falta] = 0
    assert np.isnan(medir(m)["ICT"])


def test_pulmones_sin_filas_en_comun_devuelve_nan():
    m = torax(88, 168)
    m[1] = 0
    m[1, 205:250, 136:208] = 1   # pulmón izquierdo debajo del derecho, sin filas compartidas
    assert np.isnan(medir(m)["ICT"])


def test_mayor_componente_se_queda_con_la_region_grande():
    m = np.zeros((20, 20), np.uint8)
    m[2:10, 2:10] = 1            # 64 píxeles
    m[15:17, 15:17] = 1          # 4 píxeles
    out = mayor_componente(m)
    assert out.sum() == 64
    assert out[16, 16] == 0
