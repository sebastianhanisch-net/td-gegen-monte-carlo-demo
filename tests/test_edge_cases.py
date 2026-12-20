"""Randfälle (DEMO-PLAYBOOK §12): kleinster Gang (N = 1, N = 2), Lernschritt 1, eine Episode, zwei Läufe, Gleichstand, inklusive Schwelle, Standardfehler 0."""

import numpy as np
import pytest

import tgm_constants as C
import tgm_evaluation as ev
import tgm_lerner as L
from tgm_welt import Pfadwelt, vstar_spielerruin

U = L.UNENDLICH


def test_ein_fach_ist_jede_fahrt_einen_schritt_lang_und_td_gleich_mc():
    """N = 1: der Start ist das einzige Fach, V* = 2p - 1; TD(0) und Monte Carlo ändern es identisch (Ausgang ±1 im ersten Schritt)."""
    env = Pfadwelt(1, 0.7)
    assert env.start == 1 and env.Vstar[1] == pytest.approx(0.4)
    b = env.episoden(1, np.arange(20), 0)
    assert (b.L == 1).all()
    e, _, V = L.lerne_online_n(env, 1, 20, 3, [1, U], [0.5, 0.5])
    assert (V[0] == V[1]).all() and (e[:, 0] == e[:, 1]).all()
    assert vstar_spielerruin(1, 0.7)[0] == pytest.approx(0.4)


def test_zwei_faecher_vstar_ist_minus_ein_drittel_und_plus_ein_drittel():
    v = vstar_spielerruin(2, 0.5)
    assert v == pytest.approx([-1 / 3, 1 / 3])


def test_eine_episode_zwei_laeufe_liefert_endliche_fehler_und_standardfehler():
    env = Pfadwelt(19, 0.5)
    err, _, _ = L.lerne_online_n(env, 4, 2, 1, [1, U], [0.3, 0.3])
    assert np.isfinite(err).all() and np.isfinite(L.se(err[0, 0]))


def test_alpha_eins_beim_td_uebernimmt_den_wert_des_naechsten_fachs():
    """alpha = 1: V(S_t) = R + V(S_{t+1}); nach einer Fahrt hängt der Wert des ersten Besuchs nur an der Ziel-Seite (rückwärts fortgepflanzt, in-place)."""
    env = Pfadwelt(19, 0.5)
    R = 8
    b = env.episoden(8, np.arange(R), 0)
    _, _, V = L.lerne_online_n(env, 8, R, 1, [1], [1.0])
    for r in range(R):
        letztes = int(b.traj[r, b.L[r] - 1])
        ausgang = 1.0 if b.traj[r, b.L[r]] == 20 else -1.0
        assert V[0, r, letztes] == ausgang                # das letzte Fach vor dem Ziel bekommt den Ausgang


def test_start_ausserhalb_der_optionen_wird_im_permalink_verworfen():
    import tgm_presets as P
    assert P.begrenze(P.SETTING_SPECS["start_wahl"], "+0.7") is None
    assert P.begrenze(P.SETTING_SPECS["start_wahl"], "-0.5") == "-0.5"
    assert P.begrenze(P.SETTING_SPECS["wind_wahl"], 0.55) == 0.55
    assert P.begrenze(P.SETTING_SPECS["wind_wahl"], 0.8) is None
    assert P.begrenze(P.SETTING_SPECS["seed_input"], 10 ** 9) == C.SEED_MAX
    assert P.begrenze(P.SETTING_SPECS["seed_input"], -5) == 0


def test_standardfehler_null_gibt_kein_nan_und_kein_urteil_aus_nichts():
    z = ev.zeitreihe_z([0.1, -0.1, 0.0], [0.0, 0.0, 0.0])
    assert (z == 0.0).all() and np.isfinite(z).all()
    assert ev.verdict_besser(-0.3, 0.0, 0.5, 0.2) == "offen"          # Gleichstand der Mittel oder se = 0: keine Division durch 0
    assert ev.verdict_besser(0.0, 0.0, 0.5, 0.5) == "offen"


def test_schwelle_ist_strikt_groesser_als_zwei():
    se = 0.001
    assert ev.verdict_besser(-2.0001 * se, se, 0.4, 0.4) == "MC"
    assert ev.verdict_besser(-2.0 * se, se, 0.4, 0.4) == "offen"
    assert ev.verdict_besser(2.0 * se, se, 0.4, 0.4) == "offen"
    assert ev.verdict_besser(2.0001 * se, se, 0.4, 0.4) == "TD(0)"


def test_boden_nur_wenn_beide_fehler_klein_und_der_standardfehler_winzig():
    assert ev.verdict_besser(-0.0007, 4.6e-6, 0.0493, 0.0486) == "Boden"
    assert ev.verdict_besser(-0.0007, 4.6e-6, 0.0501, 0.0486) == "MC"            # Fehler knapp über der Grenze: kein Boden
    assert ev.verdict_besser(-0.0007, 1.1e-4, 0.0493, 0.0486) == "MC"            # Standardfehler nicht winzig: kein Boden
    assert ev.verdict_besser(-0.0007, 9.9e-5, 0.0500, 0.0486) == "Boden"         # Grenzen sind inklusiv (Fehler höchstens 0,05) bzw. strikt (Standardfehler unter 1e-4)


def test_huellkurve_zaehlt_jede_episode_genau_einmal():
    z = np.array([-5.0, -2.0001, -2.0, 0.0, 2.0, 2.0001, 7.0])
    assert ev.huellkurve_zaehlung(z) == (2, 2, 3)
    assert sum(ev.huellkurve_zaehlung(z)) == len(z)


def test_alle_winde_und_starts_laufen_ohne_ausnahme_durch_den_einzellauf():
    for p in C.WINDE:
        for s in C.START_OPTIONEN:
            vstar, werte, verlauf = ev.einzellauf(p, s, 5, episoden=(1, 3))
            assert len(vstar) == 19 and set(werte) == {1, 3} and verlauf.shape == (3, 2)
            assert np.isfinite(verlauf).all()


def test_wind_0_9_hat_kurze_fahrten_und_laeuft_in_endlicher_zeit():
    b = Pfadwelt(19, 0.9).episoden(3, np.arange(50), 0)
    assert b.L.max() < 200 and b.L.min() >= 10
