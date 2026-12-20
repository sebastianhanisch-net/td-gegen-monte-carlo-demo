"""Orakel (DEMO-PLAYBOOK §12): ein anderer Rechenweg als der getestete Kern.

* Mini-Instanz exakt in Brüchen (`fractions`, eigene Aktualisierungsregeln in `tgm_exakt.py`) gegen den vektorisierten Kern je Bahnfolge (bitgleich bis 1e-13).
* MSE = Verzerrung² + Varianz exakt in Brüchen; Handformel für Monte Carlo nach einer Episode.
* Spielerruin-Formel exakt in Brüchen gegen die Gleitkomma-Formel und gegen das lineare System des Kerns.
* Simulation (SplitMix64) gegen die exakte Verteilung der Pfadlängen auf zwei Zuständen.
Testfassung gekürzt: Wege bis Länge 14 (1 Episode) bzw. 9 (2 Episoden) mit ausgewiesener Restmasse 2^-L; die volle Fassung (Länge 60 / 40) steht in `tgm_tabelle.json` (Teil `exakt`)."""

from fractions import Fraction as F

import numpy as np
import pytest

import tgm_exakt as X
import tgm_lerner as L
import tgm_tabelle as T
from tgm_welt import Pfadwelt, vstar_spielerruin

U = L.UNENDLICH
LMAX1, LMAX2 = 14, 9


def _kern_je_folge(name, episoden, lmax):
    """Kernwerte (V_A, V_B) je Folge von Pfadlängen, in derselben Reihenfolge wie `X.verteilung`."""
    env = Pfadwelt(2)
    bahnen = [X.bahn2(laenge) for laenge in range(1, lmax + 1)]
    if episoden == 1:
        idx, R = None, lmax
    else:
        idx, R = (lambda r, e: (r // lmax) if e == 0 else (r % lmax)), lmax * lmax
    envf = L.FesteBahnen(env, [b[0] for b in bahnen], [float(b[1]) for b in bahnen], idx)
    n = 1 if name == "TD(0)" else U
    _, _, V = L.lerne_online_n(envf, 0, R, episoden, [n], [0.5])
    return V[0]


@pytest.mark.parametrize("name", ["TD(0)", "MC"])
@pytest.mark.parametrize("episoden,lmax", [(1, LMAX1), (2, LMAX2)])
def test_kern_gegen_bruchrechnung_je_bahnfolge(name, episoden, lmax):
    res = X.verteilung(X.VERFAHREN[name], F(1, 2), lmax, episoden)
    Vk = _kern_je_folge(name, episoden, lmax)
    assert len(res) == len(Vk)
    for i, (w, a, b) in enumerate(res):
        assert abs(float(a) - Vk[i, 1]) < 1e-13 and abs(float(b) - Vk[i, 2]) < 1e-13, (name, i)


@pytest.mark.parametrize("name", ["TD(0)", "MC"])
@pytest.mark.parametrize("episoden,lmax", [(1, LMAX1), (2, LMAX2)])
def test_mse_ist_verzerrung_im_quadrat_plus_varianz_exakt(name, episoden, lmax):
    k = X.kennzahlen(X.verteilung(X.VERFAHREN[name], F(1, 2), lmax, episoden))
    assert k["mse"] == k["bias2"] + k["var"]                     # exakt in Brüchen
    assert float(1 - k["masse"]) < episoden * 2.0 ** -(lmax - 1)     # erfasste Masse: Rest höchstens 2 * 2^-lmax je Episode


def test_handformel_monte_carlo_nach_einer_episode():
    """E[V_A] = -(1/3 - b/(4 - b)), E[V_B] = -1/3 + (2 - b)/(4 - b) mit b = 1 - alpha; bei alpha = 1/2 also -4/21 und +2/21 (bis auf die Restmasse 2^-lmax)."""
    beta = F(1, 2)
    hand_a = -(F(1, 3) - beta / (4 - beta))
    hand_b = -F(1, 3) + (2 - beta) / (4 - beta)
    assert (hand_a, hand_b) == (F(-4, 21), F(2, 21))
    k = X.kennzahlen(X.verteilung(X.mc, F(1, 2), 24, 1))
    assert abs(k["E_A"] - hand_a) < F(1, 2 ** 20) and abs(k["E_B"] - hand_b) < F(1, 2 ** 20)


def test_handinstanz_in_bruechen_gegen_die_tabelle_des_plans():
    assert X.handinstanz(X.td0) == [(F(0), F(1, 2)), (F(1, 4), F(3, 4)), (F(-1, 4), F(5, 8))]
    assert X.handinstanz(X.mc) == [(F(1, 2), F(1, 2)), (F(3, 4), F(3, 4)), (F(-9, 16), F(-1, 8))]
    # Abstand zum wahren Wert (-1/3, +1/3) nach Episode 2: TD(0) (7/12, 5/12), MC (13/12, 5/12)
    a, b = X.handinstanz(X.td0)[1]
    assert (a - X.V_STERN[1], b - X.V_STERN[2]) == (F(7, 12), F(5, 12))
    a, b = X.handinstanz(X.mc)[1]
    assert (a - X.V_STERN[1], b - X.V_STERN[2]) == (F(13, 12), F(5, 12))


def test_erstbesuch_in_bruechen_gegen_jeder_besuch():
    pos, rend = X.bahn2(3)                      # A -> B -> A -> -1
    Vj, Ve = {1: F(0), 2: F(0)}, {1: F(0), 2: F(0)}
    X.mc(Vj, pos, rend, F(1, 2))
    X.mc_erst(Ve, pos, rend, F(1, 2))
    assert (Vj[1], Vj[2]) == (F(-3, 4), F(-1, 2)) and (Ve[1], Ve[2]) == (F(-1, 2), F(-1, 2))


def test_gespeicherte_exakte_kennzahlen_gegen_gekuerzte_neuberechnung():
    """`tgm_tabelle.json` (Wege bis Länge 60 / 40) gegen die gekürzte Neuberechnung: Unterschied höchstens von der Größe der Restmasse."""
    gespeichert = {(k["episoden"], k["verfahren"]): k for k in T.laden()["exakt"]["kennzahlen"]}
    for (ep, name), k in X.tabelle(24, 14).items():
        g = gespeichert[(ep, name)]
        for feld in ("E_A", "E_B", "var_A", "var_B", "bias2", "var", "mse"):
            assert abs(float(k[feld]) - g[feld]) < 2e-3 * (1 + abs(g[feld])), (ep, name, feld)
        assert g["masse"] == pytest.approx(1.0, abs=1e-11)


@pytest.mark.parametrize("p", [F(1, 2), F(11, 20), F(3, 5), F(13, 20), F(7, 10), F(9, 10)])
def test_spielerruin_in_bruechen_gegen_gleitkomma_formel(p):
    N = 19
    q = (1 - p) / p
    exakt = [2 * ((F(s, N + 1)) if p == F(1, 2) else (1 - q ** s) / (1 - q ** (N + 1))) - 1 for s in range(1, N + 1)]
    assert np.abs(np.array([float(x) for x in exakt]) - vstar_spielerruin(N, float(p))).max() < 1e-13
    # Rekursion V(s) = p V(s+1) + (1-p) V(s-1) mit V(0) = -1, V(N+1) = +1, exakt in Brüchen
    v = [F(-1)] + exakt + [F(1)]
    assert all(v[s] == p * v[s + 1] + (1 - p) * v[s - 1] for s in range(1, N + 1))


def test_simulation_gegen_die_exakte_laengenverteilung_auf_zwei_zustaenden():
    R = 12000
    b = Pfadwelt(2).episoden(7, np.arange(R), 0)
    for laenge in range(1, 6):
        p = 2.0 ** -laenge
        anteil = (b.L == laenge).mean()
        assert abs(anteil - p) < 4.5 * np.sqrt(p * (1 - p) / R), laenge
    # Ausgang: ungerade Länge endet links (-1), gerade rechts (+1)
    assert (np.where(b.L % 2 == 1, b.traj[np.arange(R), b.L] == 0, b.traj[np.arange(R), b.L] == 3)).all()


def test_simulation_gegen_exakte_erwartung_nach_einer_episode():
    R = 12000
    env = Pfadwelt(2)
    for name, n in (("TD(0)", 1), ("MC", U)):
        _, _, V = L.lerne_online_n(env, 7, R, 1, [n], [0.5])
        k = X.kennzahlen(X.verteilung(X.VERFAHREN[name], F(1, 2), 30, 1))
        for zustand, erw in ((1, k["E_A"]), (2, k["E_B"])):
            x = V[0, :, zustand]
            assert abs(x.mean() - float(erw)) < 4.5 * x.std(ddof=1) / np.sqrt(R), (name, zustand)
