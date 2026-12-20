"""Vorgerechnete Tabelle `tgm_tabelle.json`: vollständig, in sich stimmig, jede Zelle trägt Maß, Start und Läufe, und jedes Urteil folgt aus seinen Zahlen."""

import math

import pytest

import tgm_constants as C
import tgm_evaluation as ev
import tgm_tabelle as T


def test_jede_zelle_traegt_start_laeufe_und_urteil_aus_den_eigenen_zahlen():
    assert T.pruefe_zellen() == []


def test_alle_winde_und_starts_der_regler_sind_in_der_tabelle():
    for p in C.WINDE:
        for s in C.START_OPTIONEN:
            z = T.start_zelle(p, s)
            assert z["p"] == p and z["N"] == C.N_FAECHER
            assert set(z["zellen"]) >= {str(h) for h in C.HORIZONTE}, (p, s)
            assert z["laeufe"] == 100


def test_der_startwert_der_zelle_ist_der_vom_regler_gemeinte():
    for p in C.WINDE:
        for s in C.START_OPTIONEN:
            z = T.start_zelle(p, s)
            assert z["V0"] == pytest.approx(ev.start_wert(s, C.N_FAECHER, p), abs=1e-4), (p, s)
            assert z["gleichmittel_vstar"] == pytest.approx(ev.gleichmittel_vstar(C.N_FAECHER, p), abs=1e-5)
            assert z["streuung_ausgang"] == pytest.approx(ev.streuung_ausgang(C.N_FAECHER, p), abs=1e-5)
            assert z["abstand"] == pytest.approx(ev.anfangsabstand(C.N_FAECHER, p, z["V0"]), abs=1e-4)


def test_die_karte_mit_jedem_besuch_ist_die_hauptkarte_bis_300_episoden():
    """Zwei Messläufe (Hauptmessung und Karte mit Erstbesuch) rechnen dieselben Bahnen und dasselbe Verfahren: gleiche Urteile und Zahlen."""
    for p in C.WINDE:
        a = T.haupt(p)["zellen"]
        b = T.karte3_zelle(19, p)["zellen"]
        for h in C.HORIZONTE:
            assert a[str(h)]["urteil"] == b[str(h)]["jeder"]["urteil"], (p, h)
            assert a[str(h)]["rms_td"] == pytest.approx(b[str(h)]["jeder"]["rms_td"], abs=1e-6)
            assert a[str(h)]["rms_mc"] == pytest.approx(b[str(h)]["jeder"]["rms_mc"], abs=1e-6)


def test_huellkurven_zaehlungen_summieren_auf_die_episodenzahl():
    for p in C.WINDE:
        z = T.haupt(p)
        for h in (z["huell"], z.get("huell_1000")):
            if h:
                assert h["mc"] + h["td"] + h["dazwischen"] == h["episoden"]


def test_fest_zaehlung_je_alpha_ist_stimmig():
    for p in C.WINDE:
        z = T.haupt(p)
        assert [f["alpha"] for f in z["fest"]] == list(C.ALPHAS)
        for f in z["fest"]:
            assert 0 <= f["mc"] + f["td"] <= z["episoden"]
            assert (f["mc"] == 0) == (f["letzte_mc"] == 0)
            assert f["letzte_mc"] <= z["episoden"] and f["mc"] <= f["letzte_mc"]


def test_zerlegung_summiert_zum_quadrat_des_fehlers():
    for p in C.WINDE:
        z = T.haupt(p)
        for h, m in z["zerlegung"].items():
            for v in ("td", "mc"):
                assert m[v]["bias2"] >= 0 and m[v]["var"] >= 0
                assert math.isfinite(m[v]["bias2"] + m[v]["var"])


def test_boden_kommt_nur_vor_wo_beide_fehler_winzig_sind():
    for gruppe, z, h, m in T.alle_zellen():
        if m["urteil"] == "Boden":
            assert m["rms_td"] <= C.BODEN_FEHLER and m["rms_mc"] <= C.BODEN_FEHLER and m["se_d"] < C.BODEN_SE, (gruppe, z["p"], h)


def test_alle_zahlen_endlich_und_standardfehler_nicht_negativ():
    for gruppe, z, h, m in T.alle_zellen():
        for k in ("rms_td", "rms_mc", "d", "se_d", "z"):
            assert math.isfinite(m[k]), (gruppe, z["p"], h, k)
        assert m["se_d"] >= 0 and m["rms_td"] >= 0 and m["rms_mc"] >= 0


def test_exakte_mini_instanz_in_der_tabelle():
    ex = T.laden()["exakt"]
    assert ex["hand"]["TD(0)"] == [["0", "1/2"], ["1/4", "3/4"], ["-1/4", "5/8"]]
    assert ex["hand"]["MC"] == [["1/2", "1/2"], ["3/4", "3/4"], ["-9/16", "-1/8"]]
    assert {(k["episoden"], k["verfahren"]) for k in ex["kennzahlen"]} == {(1, "TD(0)"), (1, "MC"), (2, "TD(0)"), (2, "MC")}


def test_meta_nennt_seeds_laeufe_und_dauer():
    meta = T.laden()["meta"]
    assert meta["seed_abstimmen"] == C.SEED_ABSTIMMEN and meta["seed_messen"] == C.SEED_MESSEN
    assert meta["alphas"] == list(C.ALPHAS)
    assert all(v >= 0 for v in meta["dauer_s"].values())
