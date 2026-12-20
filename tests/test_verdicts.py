"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Text steht hier. Verdikte sind reine Funktionen (Art, Text)."""

import tgm_constants as C
import tgm_evaluation as ev


def test_komma_und_liste():
    assert ev.komma(0.55) == "0,55" and ev.komma(0.5, 1) == "0,5" and ev.komma(-0.0445, 4) == "-0,0445"
    assert ev.liste_deutsch([3]) == "3" and ev.liste_deutsch([3, 10]) == "3 und 10" and ev.liste_deutsch([3, 10, 30]) == "3, 10 und 30"


def test_verdikt_td_vorn_in_allen_zellen_ist_success():
    kind, text = ev.verdict_zeile(0.5, "0", {3: "TD(0)", 10: "TD(0)", 30: "TD(0)", 100: "TD(0)", 300: "TD(0)"})
    assert kind == "success"
    assert "Bei Wind 0,50 und Start 0" in text and "nach 3, 10, 30, 100 und 300 Episoden TD(0) klar vorn" in text
    assert C.MASS_KURZ in text and "|z| > 2" in text


def test_verdikt_mc_vorn_in_allen_zellen_ist_info():
    kind, text = ev.verdict_zeile(0.9, "0", {3: "MC", 10: "MC", 30: "MC", 100: "MC", 300: "MC"})
    assert kind == "info" and "Monte Carlo klar vorn" in text and "TD(0) klar vorn" not in text


def test_verdikt_kreuzung_mc_dann_td_ist_warning_mit_hinweis():
    kind, text = ev.verdict_zeile(0.55, "0", {3: "MC", 10: "MC", 30: "TD(0)", 100: "TD(0)", 300: "TD(0)"})
    assert kind == "warning"
    assert "nach 3 und 10 Episoden Monte Carlo klar vorn; nach 30, 100 und 300 Episoden TD(0) klar vorn" in text
    assert "kreuzen sich" in text


def test_verdikt_td_dann_mc_ist_warning_ohne_kreuzungssatz():
    kind, text = ev.verdict_zeile(0.6, "mittel", {3: "TD(0)", 10: "MC", 30: "MC"})
    assert kind == "warning" and "kreuzen sich" not in text and "Start im Mittel der wahren Werte" in text


def test_verdikt_offen_und_boden_werden_benannt():
    kind, text = ev.verdict_zeile(0.9, "mittel", {3: "Boden", 10: "Boden"})
    assert kind == "info" and "am Fehlerboden" in text
    kind, text = ev.verdict_zeile(0.55, "+0.5", {3: "offen", 10: "TD(0)"})
    assert kind == "info" and "kein klarer Unterschied" in text and "Start +0,5" in text


def test_verdikt_huelle_drei_zweige_und_zahlen():
    k, t = ev.verdict_huelle(0.5, 1000, 0, 1000, 0)
    assert k == "success" and "in 0 von 1000 Episoden Monte Carlo klar vorn, in 1000 TD(0), in 0 ist" in t
    k, t = ev.verdict_huelle(0.65, 3000, 3000, 0, 0)
    assert k == "info" and "in 3000 von 3000 Episoden Monte Carlo" in t
    k, t = ev.verdict_huelle(0.6, 1000, 344, 149, 507)
    assert k == "warning" and "344 von 1000" in t and "in 149 TD(0)" in t and "in 507" in t and "Wind 0,60" in t
    k, t = ev.verdict_huelle(0.5, 10, 0, 0, 10)
    assert k == "warning"            # weder Monte Carlo noch TD(0) klar vorn


def test_verdikt_fest_drei_zweige_und_zahlen():
    k, t = ev.verdict_fest(0.5, 0.03, 1000, 110, 98, 780)
    assert k == "warning" and "Lernschritt 0,03" in t and "98 von 1000" in t and "zuletzt in Episode 110" in t and "TD(0) in 780" in t
    k, t = ev.verdict_fest(0.5, 0.3, 1000, 0, 0, 1000)
    assert k == "success" and "Lernschritt 0,3" in t and "in keiner der 1000 Episoden" in t and "in 1000 Episoden klar vorn" in t
    k, t = ev.verdict_fest(0.9, 0.01, 1000, 1000, 1000, 0)
    assert k == "info" and "Lernschritt 0,01" in t and "(letzte Episode: 1000)" in t and "TD(0) in keiner" in t
