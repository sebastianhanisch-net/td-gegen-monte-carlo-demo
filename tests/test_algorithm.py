"""Kern gegen Handrechnung, geschlossene Formeln und Eigenschaften: V* des Gangs, TD(0) und Monte Carlo auf der Mini-Instanz, Bahnen, Zählungen."""

import numpy as np
import pytest

import tgm_constants as C
import tgm_evaluation as ev
import tgm_lerner as L
from tgm_welt import Pfadwelt, vstar_spielerruin

U = L.UNENDLICH


# --- V* (Spielerruin) ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("N", [3, 7, 19, 31])
@pytest.mark.parametrize("p", list(C.WINDE) + [0.8])
def test_spielerruin_formel_gegen_das_lineare_system_des_kerns(N, p):
    assert np.abs(vstar_spielerruin(N, p) - Pfadwelt(N, p).Vstar[1:N + 1]).max() < 1e-12


def test_vstar_bei_wind_0_5_ist_linear_von_minus_0_9_bis_plus_0_9():
    v = vstar_spielerruin(19, 0.5)
    assert np.allclose(v, (np.arange(1, 20) - 10) / 10, atol=1e-15)
    assert v[0] == pytest.approx(-0.9) and v[-1] == pytest.approx(0.9) and v[9] == 0.0


@pytest.mark.parametrize("p", C.WINDE)
def test_bellman_gleichung_bei_v_stern_ist_der_erwartete_td_schritt_null(p):
    """Bei V = V* ist die erwartete TD(0)-Änderung in jedem Fach null (Endzustände zählen als Wert 0, die Ziele geben -1 und +1)."""
    N = 19
    v = np.concatenate([[0.0], vstar_spielerruin(N, p), [0.0]])
    for s in range(1, N + 1):
        r_links = -1.0 if s == 1 else 0.0
        r_rechts = 1.0 if s == N else 0.0
        erwartet = p * (r_rechts + v[s + 1]) + (1 - p) * (r_links + v[s - 1]) - v[s]
        assert abs(erwartet) < 1e-12, (p, s)


def test_monte_carlo_ziel_ist_der_wahre_wert():
    """E[G | Start] = V*(Start): der mittlere Ausgang simulierter Fahrten (Wind 0,6) liegt bei V*(Start) bis 4,5 Standardfehler."""
    env = Pfadwelt(19, 0.6)
    b = env.episoden(31, np.arange(4000), 0)
    g = b.Gmc[:, 0]
    assert set(np.unique(g)) <= {-1.0, 1.0}
    se = g.std(ddof=1) / np.sqrt(len(g))
    assert abs(g.mean() - vstar_spielerruin(19, 0.6)[9]) < 4.5 * se


@pytest.mark.parametrize("p", C.WINDE)
def test_gleichmittel_und_streuung_des_ausgangs(p):
    N = 19
    v = vstar_spielerruin(N, p)
    assert ev.gleichmittel_vstar(N, p) == pytest.approx(v.mean(), abs=1e-15)
    assert ev.streuung_ausgang(N, p) == pytest.approx(np.mean(1 - v * v), abs=1e-15)
    assert 0.0 <= ev.streuung_ausgang(N, p) <= 1.0
    assert 0.0 <= ev.streuung_start(N, p) <= 1.0


def test_gleichmittel_ist_bei_wind_0_5_genau_null_und_sonst_wie_gemessen():
    assert abs(ev.gleichmittel_vstar(19, 0.5)) < 1e-15
    erwartet = {0.55: 0.5651, 0.6: 0.7901, 0.65: 0.8772, 0.7: 0.9211, 0.9: 0.9868}     # Werte der Vormessung (feste Bezugszahlen)
    for p, w in erwartet.items():
        assert ev.gleichmittel_vstar(19, p) == pytest.approx(w, abs=6e-5)


def test_streuung_am_start_ist_bei_wind_0_5_genau_eins():
    assert ev.streuung_start(19, 0.5) == pytest.approx(1.0, abs=1e-15)         # Var(G | Start) = 1 - V*(Start)^2, V*(Start) = 0
    assert ev.streuung_ausgang(19, 0.5) == pytest.approx(0.7, abs=1e-12)       # Hand: 1 - 2 * 0.01 * (1 + 4 + ... + 81) / 19 = 1 - 0.3


def test_rms_des_startwerts_null_bei_wind_0_5_ist_wurzel_aus_0_3():
    assert ev.rms_start(19, 0.5, 0.0) == pytest.approx(np.sqrt(0.3), abs=1e-12)    # Hand: Mittel der Quadrate (s - 10)^2 / 100 über s = 1..19 ist 0,3
    assert ev.anfangsabstand(19, 0.5, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert ev.anfangsabstand(19, 0.6, 0.0) == pytest.approx(ev.gleichmittel_vstar(19, 0.6))


def test_start_wert_mittel_liefert_abstand_null():
    for p in C.WINDE:
        assert ev.anfangsabstand(19, p, ev.start_wert("mittel", 19, p)) == pytest.approx(0.0, abs=1e-15)


def test_mittlere_laenge_ab_start_ist_s_mal_n_plus_1_minus_s():
    """Wind 0,5: Erwartete Fahrtlänge ab Fach s ist s (N + 1 - s) = 100 für s = 10, N = 19 (exakt aus dem linearen System, dann simuliert)."""
    N = 19
    P = np.zeros((N, N))
    for i in range(N):
        if i + 1 < N:
            P[i, i + 1] = 0.5
        if i - 1 >= 0:
            P[i, i - 1] = 0.5
    T = np.linalg.solve(np.eye(N) - P, np.ones(N))
    assert T[9] == pytest.approx(100.0, abs=1e-9)
    b = Pfadwelt(N, 0.5).episoden(77, np.arange(1500), 0)
    se = b.L.std(ddof=1) / np.sqrt(len(b.L))
    assert abs(b.L.mean() - 100.0) < 4.5 * se


# --- Mini-Instanz von Hand --------------------------------------------------------------------------------------------------------------------

def _mini(methode_n, alpha=0.5):
    """Zwei Zustände: Fahrten A -> B -> +1 (L = 2) zweimal, dann A -> B -> A -> -1 (L = 3); Werte (V_A, V_B) nach jeder Episode (Kern, vektorisiert)."""
    env = Pfadwelt(2)
    bahnen = [[1, 2, 3], [1, 2, 1, 0]]
    envf = L.FesteBahnen(env, bahnen, [1.0, -1.0], lambda r, e: [0, 0, 1][e])
    _, snaps, _ = L.lerne_online_n(envf, 0, 1, 3, [methode_n], [alpha], snap=(1, 2, 3))
    return [(snaps[e][0, 0, 1], snaps[e][0, 0, 2]) for e in (1, 2, 3)]


def test_mini_instanz_td0_gegen_handrechnung():
    erwartet = [(0.0, 1 / 2), (1 / 4, 3 / 4), (-1 / 4, 5 / 8)]          # Rechenweg Episode 3: V_A = 1/4 + 1/2 (0 + 3/4 - 1/4) = 1/2; V_B = 3/4 + 1/2 (0 + 1/2 - 3/4) = 5/8; V_A = 1/2 + 1/2 (-1 - 1/2) = -1/4
    for (a, b), (ea, eb) in zip(_mini(1), erwartet):
        assert (a, b) == (ea, eb)


def test_mini_instanz_monte_carlo_gegen_handrechnung():
    erwartet = [(1 / 2, 1 / 2), (3 / 4, 3 / 4), (-9 / 16, -1 / 8)]      # G = -1; V_A = 3/4 + 1/2 (-1 - 3/4) = -1/8; V_B = -1/8; V_A = -1/8 + 1/2 (-1 + 1/8) = -9/16
    for (a, b), (ea, eb) in zip(_mini(U), erwartet):
        assert (a, b) == (ea, eb)


def test_erstbesuch_gegen_jeder_besuch_auf_der_bahn_a_b_a_minus_1():
    """Bahn A -> B -> A -> -1, alpha = 1/2, Start 0: jeder Besuch V = (-3/4, -1/2) mit 3 Aktualisierungen, Erstbesuch V = (-1/2, -1/2) mit 2."""
    env = Pfadwelt(2)
    envf = L.FesteBahnen(env, [[1, 2, 1, 0]], [-1.0])
    for erst, v_a, n in ((False, -0.75, 3), (True, -0.5, 2)):
        _, nup, snaps, V = L.lerne_mc(envf, 0, 1, 1, [0.5], erstbesuch=erst)
        assert (V[0, 0, 1], V[0, 0, 2]) == (v_a, -0.5)
        assert nup[0, 0] == n


# --- Eigenschaften ----------------------------------------------------------------------------------------------------------------------------

def test_mc_mit_alpha_1_setzt_jedes_besuchte_fach_auf_den_ausgang_der_fahrt():
    env = Pfadwelt(19, 0.5)
    R = 30
    b = env.episoden(5, np.arange(R), 0)
    _, snaps, V = L.lerne_online_n(env, 5, R, 1, [U], [1.0], V0=0.25)
    for r in range(R):
        besucht = set(int(s) for s in b.traj[r, :b.L[r]])
        ausgang = 1.0 if b.traj[r, b.L[r]] == 20 else -1.0
        for s in range(1, 20):
            assert V[0, r, s] == (ausgang if s in besucht else 0.25)


def test_gleich_viele_aktualisierungen_fuer_td_und_mc_jeder_besuch_erstbesuch_hoechstens_so_viele():
    env = Pfadwelt(19, 0.6)
    R, E = 40, 3
    _, nup_jeder, _, _ = L.lerne_mc(env, 9, R, E, [0.1], erstbesuch=False)
    _, nup_erst, _, _ = L.lerne_mc(env, 9, R, E, [0.1], erstbesuch=True)
    for ep in range(E):
        laenge = env.episoden(9, np.arange(R), ep).L
        assert (nup_jeder[ep] == laenge).all()                 # TD(0) macht je Schritt eine Aktualisierung: dieselbe Zahl L
        assert (nup_erst[ep] <= laenge).all() and (nup_erst[ep] >= 1).all()


def test_td_und_mc_sehen_dieselben_bahnen_und_haengen_nicht_voneinander_ab():
    """Gemeinsam gerechnet = einzeln gerechnet (bitgleich): die Bahnen hängen nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab."""
    env = Pfadwelt(19, 0.55)
    z_td, _, _ = L.lerne_online_n(env, 3, 12, 6, [1], [0.1])
    z_mc, _, _ = L.lerne_online_n(env, 3, 12, 6, [U], [0.1])
    z_beide, _, _ = L.lerne_online_n(env, 3, 12, 6, [1, U], [0.1, 0.1])
    assert (z_beide[:, 0] == z_td[:, 0]).all() and (z_beide[:, 1] == z_mc[:, 0]).all()
    b1, b2 = env.episoden(3, np.arange(12), 4), env.episoden(3, np.arange(12), 4)
    assert (b1.traj == b2.traj).all() and (b1.L == b2.L).all()


def test_mc_jeder_besuch_ist_bitgleich_zu_lerne_online_n_mit_n_unendlich():
    env = Pfadwelt(19, 0.5)
    e1, _, _ = L.lerne_online_n(env, 11, 10, 8, [U], [0.07], V0=0.3)
    e2, _, _, _ = L.lerne_mc(env, 11, 10, 8, [0.07], erstbesuch=False, V0=0.3)
    assert (e1 == e2).all()


def test_fehler_null_bei_den_wahren_werten_und_nie_negativ():
    env = ev.neue_pfadwelt(19, 0.6)
    err, _, V = L.lerne_online_n(env, 1, 6, 5, [1, U], [0.3, 0.3], V0=env.Vstar)
    assert (err >= 0).all()
    assert L._rms(env, np.broadcast_to(env.Vstar, (1, 3, env.Sd)).copy()).max() == 0.0


def test_alpha_raster_aufsteigend_mit_16_werten():
    assert list(C.ALPHAS) == sorted(C.ALPHAS) and len(C.ALPHAS) == 16 and C.ALPHAS[-1] == 1.0


def test_der_fehler_sinkt_im_mittel_mit_den_episoden_bei_wind_0_5():
    env = Pfadwelt(19, 0.5)
    err, _, _ = L.lerne_online_n(env, 2002, 30, 60, [1], [0.15])
    m = err[:, 0, :].mean(1)
    assert m[0] > m[9] > m[59]
