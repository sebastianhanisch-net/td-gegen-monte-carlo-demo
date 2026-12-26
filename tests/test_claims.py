"""Behauptungen: jede Zahl der README (und der Hilfetexte der Voreinstellungen) steht hier gegen `tgm_tabelle.json`; der Kurzlauf rechnet live nach.

Maß bei allen Zahlen: Fehler (RMS gegen das exakte V*) nach genau E Episoden, alle Fächer gleich gewichtet, 100 Läufe, bestes α je Verfahren (Abstimmen Zufalls-Seed 1001,
Messen 2002), Urteil nur bei |z| > 2; Start 0, wo nichts anderes steht. Die Tabelle trägt die Belege; die Tests lesen sie, sie rechnen keine Urteile neu."""

from pathlib import Path

import numpy as np
import pytest

import tgm_constants as C
import tgm_evaluation as ev
import tgm_tabelle as T
from tgm_lerner import UNENDLICH, lerne_online_n
from tgm_raster import Rasterwelt

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
HOR = C.HORIZONTE


def _u(p, start="0", horizonte=HOR):
    return [T.start_zelle(p, start)["zellen"][str(h)]["urteil"] for h in horizonte]


def _z(p, h, start="0"):
    return T.start_zelle(p, start)["zellen"][str(h)]["z"]


def _huell(p, lang=True):
    z = T.haupt(p)
    h = z.get("huell_1000", z["huell"]) if lang else z["huell"]
    return h["mc"], h["td"], h["dazwischen"], h["episoden"]


def _in_readme(*teile):
    for t in teile:
        assert t in README, t


# --- Hauptkarte ----------------------------------------------------------------------------------------------------------------------------

def test_wind_0_5_td_vorn_ueberall_und_zahlen():
    assert _u(0.5, "0", HOR + (1000,)) == ["TD(0)"] * 6
    zs = [_z(0.5, h) for h in HOR + (1000,)]
    assert (round(min(zs), 1), round(max(zs), 1)) == (14.2, 22.2)
    assert _huell(0.5) == (0, 1000, 0, 1000)
    _in_readme("von 14,2 bis 22,2", "MC klar vorn in 0 von 1000 Episoden, TD(0) in 1000")


def test_wind_0_55():
    assert _u(0.55, "0", HOR + (1000,)) == ["MC", "MC", "TD(0)", "TD(0)", "TD(0)", "TD(0)"]
    assert _huell(0.55) == (12, 983, 5, 1000)
    _in_readme("12 / 983 / 5 von 1000")


def test_wind_0_6():
    assert _u(0.6, "0", HOR + (1000,)) == ["MC"] * 5 + ["TD(0)"]
    assert round(_z(0.6, 1000), 1) == 3.6
    assert _huell(0.6) == (344, 149, 507, 1000)
    _in_readme("nach 1000 Episoden TD(0) (z = 3,6)", "344 / 149 / 507 von 1000")
    # drei andere Zufalls-Seed-Paare (Teil `seed_wdh`): die Zellen nach 300 und 1000 Episoden hängen vom Zufalls-Seed ab
    wd = T.seed_wdh(0.6, "0")
    assert len(wd) == 4 and [(c["seed_abstimmen"], c["seed_messen"]) for c in wd[1:]] == [(1101, 2102), (1103, 2104), (1105, 2106)]
    assert all(c["laeufe"] == 100 for c in wd)
    for h in ("3", "10", "30", "100"):
        assert {c["zellen"][h]["urteil"] for c in wd} == {"MC"}, h
    assert [c["zellen"]["300"]["urteil"] for c in wd] == ["MC", "MC", "MC", "offen"] and round(wd[3]["zellen"]["300"]["z"], 1) == -1.8
    assert [c["zellen"]["1000"]["urteil"] for c in wd] == ["TD(0)"] * 4
    assert sorted(round(c["zellen"]["1000"]["z"], 1) for c in wd[1:]) == [3.0, 3.2, 3.2]
    mc, td, dz = [[c["huell"][k] for c in wd] for k in ("mc", "td", "dazwischen")]
    assert (min(mc), max(mc), min(td), max(td), min(dz), max(dz)) == (341, 575, 60, 231, 365, 507)
    assert round(_z(0.6, 300), 1) == -2.6
    _in_readme("nach 300 Episoden MC, MC und offen (z = −1,8)", "nach 1000 Episoden TD(0) (z = 3,0 bis 3,2)", "MC 341 bis 575, TD(0) 60 bis 231, dazwischen 365 bis 507 von 1000", "TD(0) 39 bis 237")


def test_wind_0_55_mit_anderen_zufalls_seeds_gleich():
    wd = T.seed_wdh(0.55, "0")
    assert len(wd) == 4
    for c in wd:
        assert [c["zellen"][h]["urteil"] for h in ("3", "10", "30", "100", "300", "1000")] == ["MC", "MC", "TD(0)", "TD(0)", "TD(0)", "TD(0)"]
    assert [tuple(c["huell"][k] for k in ("mc", "td", "dazwischen")) for c in wd[1:]] == [(12, 983, 5), (13, 979, 8), (12, 984, 4)]


def test_wind_0_65_0_7_0_9_mc_vorn():
    for p in (0.65, 0.7):
        z = T.haupt(p)
        assert z["episoden"] == 3000 and (z["huell"]["mc"], z["huell"]["td"], z["huell"]["dazwischen"]) == (3000, 0, 0)
        assert set(_u(p, "0", HOR + (1000, 3000))) == {"MC"}
    assert round(_z(0.65, 3000), 1) == -4.3
    assert _huell(0.9) == (1000, 0, 0, 1000) and set(_u(0.9, "0", HOR + (1000,))) == {"MC"}
    h65 = T.haupt(0.65)["zellen"]
    assert [round(h65[k]["d"], 2) for k in ("100", "1000")] == [-0.16, -0.04] and round(h65["3000"]["d"], 3) == -0.018
    bz = {z["p"]: z for z in T.laden()["besuch"]}
    assert bz[0.65]["zellen"]["3000"]["urteil"] == "TD(0)" and round(bz[0.65]["zellen"]["3000"]["z"], 1) == 5.7 and set(m["urteil"] for m in bz[0.9]["zellen"].values()) == {"MC"}
    _in_readme("in allen 3000 von 3000 Episoden vorn", "auf −0,018 nach 3000 Episoden (z = −4,3)", "Ob TD(0) danach vorbeizieht, ist nicht gemessen", "nach 3000 Episoden vorn (z = 5,7)", "MC liegt in 1000 von 1000 Episoden vorn")


def test_wind_0_9_vorsprung_klein_und_fehler_in_den_unbesuchten_faechern():
    h = T.haupt(0.9)["zellen"]
    rel = {k: 100 * -m["d"] / m["rms_mc"] for k, m in h.items()}
    assert round(rel["3"]) == 37 and [round(rel[k], 1) for k in ("10", "30", "100", "300", "1000")] == [4.7, 5.5, 5.2, 5.0, 6.3]
    fehler = [x for k, m in h.items() if k != "3" for x in (m["rms_td"], m["rms_mc"])]
    assert (round(min(fehler), 2), round(max(fehler), 2)) == (0.54, 0.67)
    w = T.laden()["wind09"]
    assert w["episoden_gezaehlt"] == 10000 and w["besuche_zaehler"][:6] == [0] * 6 and 0 < w["besuche_zaehler"][6] < w["besuche_zaehler"][7] < w["besuche_zaehler"][8]
    assert round(w["besuche_je_episode"][8], 2) == 0.14 and all(1.24 <= x <= 1.26 for x in w["besuche_je_episode"][9:18])
    for hz in w["horizonte"].values():
        assert hz["anteil_1_9_td"] > 0.99999 and hz["anteil_1_9_mc"] > 0.99999
    _in_readme("nur um rund 5 % des Fehlers", "4,7 bis 6,3 %", "nach 3 Episoden 37 %", "zwischen 0,54 und 0,67", "Fächer 1 bis 6 nie betreten", "0,14 Besuchen je Episode")


def test_fester_gleicher_lernschritt_bei_wind_0_5():
    fest = {f["alpha"]: f for f in T.haupt(0.5)["fest"]}
    f = fest[0.03]
    assert (f["mc"], f["letzte_mc"], f["td"]) == (105, 108, 868)
    for a in (0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0):
        assert (fest[a]["mc"], fest[a]["td"]) == (0, 1000), a
    _in_readme("α = 0,03: MC klar vorn in 105 von 1000 Episoden, zuletzt in Episode 108, TD(0) in 868", "α ≥ 0,1: MC in keiner Episode, TD(0) in 1000")


def test_preset_hilfetexte_stimmen_mit_der_tabelle():
    p = C.PRESETS
    assert (_u(0.5), p["Fast Würfeln"]["alpha"]) == (["TD(0)"] * 5, "best")
    fest = {f["alpha"]: f for f in T.haupt(0.5)["fest"]}[0.03]
    assert fest["mc"] > 0 and fest["td"] > fest["mc"] and fest["letzte_mc"] < 300          # „Die Kreuzung“: MC am Anfang vorn, später TD(0)
    assert _u(0.6) == ["MC"] * 5 and _u(0.6, "0", (1000,)) == ["TD(0)"]                      # „Es kippt“
    assert _u(0.55, "-0.5") == ["MC"] * 5                                                    # „Start daneben“
    assert _u(0.6, "mittel") == ["MC", "TD(0)", "TD(0)", "TD(0)", "TD(0)"]                   # „Start im Mittel“
    assert set(_u(0.9, "0", HOR + (1000,))) == {"MC"}                                        # „Fast festgelegt“
    assert p["Start daneben"]["start"] == "-0.5" and p["Start im Mittel"]["start"] == "mittel"


# --- Start-Achse und Boden -----------------------------------------------------------------------------------------------------------------

def test_start_achse():
    assert _u(0.55, "-0.5") == ["MC"] * 5
    assert _u(0.55, "mittel") == ["TD(0)"] * 5 and round(_z(0.55, 3, "mittel"), 1) == 4.1
    assert _u(0.6, "-0.5") == ["MC"] * 5
    assert _u(0.6, "mittel")[:2] == ["MC", "TD(0)"]
    assert _u(0.55, "+0.5")[:2] == ["offen", "TD(0)"] and _u(0.6, "+0.5") == ["MC", "offen", "TD(0)", "TD(0)", "TD(0)"]
    _in_readme("Start −0,5: MC nach 3 bis 300 Episoden vorn", "bei Wind 0,55 TD(0) überall (z = 4,1 nach 3 Episoden)", "Unterschied 0,015 bei Fehlern um 0,33", "z = −3,2 / −0,3 / −2,2")
    m3 = T.start_zelle(0.6, "mittel")["zellen"]["3"]
    assert (round(m3["d"], 3), round(m3["rms_td"], 2), round(m3["rms_mc"], 2), round(m3["z"], 1)) == (-0.015, 0.34, 0.33, -11.4)
    wd = T.seed_wdh(0.6, "mittel")
    assert [c["zellen"]["3"]["urteil"] for c in wd] == ["MC", "MC", "offen", "MC"] and [round(c["zellen"]["3"]["z"], 1) for c in wd[1:]] == [-3.2, -0.3, -2.2]
    assert all(c["zellen"][h]["urteil"] == "TD(0)" for c in wd for h in ("10", "30", "100", "300"))
    assert T.urteile(0.65, "mittel")[30] == "TD(0)" and T.urteile(0.7, "mittel") == {3: "MC", 10: "MC", 30: "offen", 100: "offen", 300: "TD(0)"}


def test_boden_nur_bei_wind_0_9_mit_start_im_mittel():
    boden = {(g, z["p"], z["start"]) for g, z, h, m in T.alle_zellen() if m["urteil"] == "Boden"}
    assert {(p, s) for _, p, s in boden} == {(0.9, "mittel")}
    assert _u(0.9, "mittel") == ["Boden"] * 5
    _in_readme("Nur Wind 0,9 mit Start im Mittel der wahren Werte: alle 5 Horizonte „Boden“", "Fehler des Startwerts 0,0496", "höchstens 0,001", "z von −11 bis −151")
    z = T.start_zelle(0.9, "mittel")
    assert round(z["rms_start"], 4) == 0.0496 and max(abs(m["d"]) for m in z["zellen"].values()) <= 0.001
    assert (round(min(m["z"] for m in z["zellen"].values())), round(max(m["z"] for m in z["zellen"].values()))) == (-151, -11)
    assert max(max(m["rms_td"], m["rms_mc"]) for m in z["zellen"].values()) < 0.0494


# --- Erstbesuch, Länge, Rauschen, Dauerbetrieb, Mini-Instanz, Raster, Besuchsgewicht, Grenzfälle ----------------------------------------------

def test_erstbesuch_bei_wind_0_5():
    z = T.karte3_zelle(19, 0.5)
    assert (z["besuche_jeder"], z["besuche_erst"]) == (99.43, 13.36)
    e = T.karte_erst(19)[0.5]
    assert e[3] == ("TD(0)", "offen") and all(e[h] == ("TD(0)", "TD(0)") for h in (10, 30, 100, 300))
    _in_readme("13,36 statt 99,43 Aktualisierungen je Episode", "gegen TD(0) „offen“ nach 3 Episoden, TD(0) ab 10")


def test_laenge():
    t = T.laden()
    a = [(z["N"], h, m["urteil"]) for z in t["laenge_a"] for h, m in z["zellen"].items()] + [(19, h, u) for h, u in zip(HOR, _u(0.5))]
    assert len(a) == 30 and all(u == "TD(0)" for *_, u in a) and {n for n, *_ in a} == {3, 5, 7, 11, 19, 31}
    b = [(z["N"], h, m["urteil"]) for z in t["laenge_b"] for h, m in z["zellen"].items()]
    assert len(b) == 9 and sum(u == "TD(0)" for *_, u in b) == 8 and [x for x in b if x[2] != "TD(0)"] == [(61, "3", "offen")]
    _in_readme("TD(0) in 30 von 30 Zellen", "TD(0) in 8 von 9 Zellen (N = 61 nach 3 Episoden offen)")


def test_belohnungsrauschen():
    r = {(z["sigma"], z["p"]): z["zellen"] for z in T.laden()["rausch"] if z["p"] == 0.9}
    assert {m["urteil"] for m in r[(0.0, 0.9)].values()} == {"MC"}
    assert (r[(0.3, 0.9)]["100"]["urteil"], r[(0.3, 0.9)]["300"]["urteil"]) == ("offen", "TD(0)")
    lang = {z["sigma"]: z["zellen"] for z in T.laden()["rausch3"]}
    assert [r[(1.0, 0.9)][h]["urteil"] for h in ("3", "10", "30", "100", "300")] == ["MC"] * 5 and lang[1.0]["3000"]["urteil"] == "TD(0)"
    _in_readme("σ = 0,3: nach 100 Episoden offen, nach 300 TD(0)", "σ = 1,0: MC bis 300 Episoden (nach 300 Episoden 1,1 %), nach 3000 Episoden TD(0) um etwa 0,014 (2 %", "mit 0,004 Vorsprung bei Fehlern um 0,62 (0,7 %")
    m = r[(0.3, 0.9)]["300"]
    assert round(m["d"], 3) == 0.004 and round(100 * m["d"] / m["rms_mc"], 1) == 0.7 and round(m["rms_td"], 2) == 0.62
    m = r[(1.0, 0.9)]["300"]
    assert round(100 * -m["d"] / m["rms_td"], 1) == 1.1
    for sg in (0.5, 1.0):
        m = lang[sg]["3000"]
        assert round(m["d"], 2) == 0.01 and round(100 * m["d"] / m["rms_td"], 0) == 2.0


def test_dauerbetrieb():
    d = [x for x in T.laden()["dauer"] if x["p"] == 0.5 and x["gewicht"] == "gleich"][0]
    assert d["laeufe"] == 200 and d["alphas"] == [0.01, 0.03, 0.1, 0.3]
    assert [round(v, 2) for v in d["verhaeltnis"]] == [16.65, 12.14, 7.2, 3.79]
    d65 = [x for x in T.laden()["dauer"] if x["p"] == 0.65 and x["gewicht"] == "gleich"][0]
    assert [round(v) for v in d65["verhaeltnis"]] == [8, 7, 5, 4]
    assert [round(v, 1) for v in d["verhaeltnis"]] == [16.7, 12.1, 7.2, 3.8]
    _in_readme("rund 17 (α 0,01), 12 (0,03), 7,2 (0,1), 3,8 (0,3)", "Wind 0,65: rund 8 / 7 / 5 / 4")


def test_mini_instanz_exakt():
    k = {(x["episoden"], x["verfahren"]): x for x in T.laden()["exakt"]["kennzahlen"]}
    assert (round(k[(1, "MC")]["E_A"] * 21, 9), round(k[(1, "MC")]["E_B"] * 21, 9)) == (-4.0, 2.0)
    assert (round(k[(1, "MC")]["mse"], 4), round(k[(1, "TD(0)")]["mse"], 4)) == (0.2730, 0.0694)
    assert (round(k[(1, "MC")]["var"], 4), round(k[(1, "TD(0)")]["var"], 4)) == (0.2345, 0.0556)
    _in_readme("E[V_A] = −4/21, E[V_B] = 2/21", "MC 0,2730 gegen TD(0) 0,0694", "MC 0,2345 gegen TD(0) 0,0556")


def test_raster_zaehlung():
    r = {(x["belohnung"], x["start"]): {z["horizont"]: (z["MC"], z["TD(0)"], z["offen"]) for z in x["zaehlung"]} for x in T.laden()["raster_ziel"] + T.laden()["raster_schritt"]}
    assert all(sum(v) == 18 for x in r.values() for v in x.values())
    assert r[("ziel", "null")][300] == (17, 0, 1) and r[("ziel", "mittel")][300] == (1, 16, 1)
    assert r[("schritt", "null")][300] == (3, 12, 3) and r[("schritt", "mittel")][300] == (1, 15, 2)
    _in_readme("MC in 17, offen in 1, TD(0) in 0 von 18", "TD(0) in 16, MC in 1, offen in 1", "MC 3 / TD(0) 12 / offen 3", "1 / 15 / 2")


def test_die_belohnung_schritt_gibt_auch_plus_zehn_im_ziel():
    env = Rasterwelt(6, seed=3000, gamma=1.0, schritt=-1.0)
    w = env.welt
    ins_ziel = (w.bewegung == w.ziel) & (w.bewegung != np.arange(w.n)[:, None]) & ~w.endzustand[:, None]
    assert ins_ziel.any() and np.all(env.Rtab[ins_ziel] == 9.0)                      # -1 für den Schritt, +10 im Ziel
    assert np.all(env.Rtab[~ins_ziel & ~w.endzustand[:, None]] == -1.0)
    text = "„schritt“: -1 je Schritt und +10 im Ziel, γ = 1"
    assert text in README and text in (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")


def test_besuchsgewicht_aendert_vier_von_32_zellen():
    verschieden = gesamt = 0
    for z in T.laden()["besuch"]:
        ref = T.start_zelle(z["p"], "0")["zellen"]
        for h, m in z["zellen"].items():
            gesamt += 1
            verschieden += m["urteil"] != ref[h]["urteil"]
            assert "Besuchsverteilung" in z["mass"]
    assert (verschieden, gesamt) == (4, 32)
    _in_readme("4 von 32 Zellen der Hauptkarte (Wind 0,55 nach 30, Wind 0,6 nach 300, Wind 0,65 nach 1000 und 3000 Episoden)", "ein Wechsel zwischen MC und TD(0) ist nur Wind 0,65 nach 3000 Episoden")
    wechsel = [(z["p"], h) for z in T.laden()["besuch"] for h, m in z["zellen"].items()
               if {m["urteil"], T.start_zelle(z["p"], "0")["zellen"][h]["urteil"]} == {"MC", "TD(0)"}]
    assert wechsel == [(0.65, "3000")]


def test_grenzfaelle_zaehlung():
    z = [abs(m["z"]) for g, _, _, m in T.alle_zellen() if g != "seed_wdh"]
    assert (sum(1.5 <= x <= 3.0 for x in z), sum(1.5 <= x <= 2.5 for x in z), sum(2.5 < x <= 3.0 for x in z)) == (27, 11, 16)
    assert round(_z(0.6, 300), 1) == -2.6
    _in_readme("27 Zellen-Einträge der ganzen Tabelle haben \\|z\\| zwischen 1,5 und 3 (11 davon zwischen 1,5 und 2,5, 16 zwischen 2,5 und 3", "z = −2,6")
    gz = T.karte_grenz("0")
    assert gz[0.6][300] and not gz[0.5][3] and sum(v for p in gz.values() for v in p.values()) == sum(1.5 <= abs(T.haupt(p)["zellen"][str(h)]["z"]) <= 3.0 for p in C.WINDE for h in HOR)


def test_rechenzeit_in_der_readme_stimmt_mit_der_tabelle():
    dauer = T.laden()["meta"]["dauer_s"]
    assert len(dauer) == 16 and round(sum(dauer.values())) == 3018 and round(sum(v for k, v in dauer.items() if k not in ("seed_wdh", "wind09"))) == 2648
    assert round(dauer["haupt"]) == 504
    _in_readme("3018 s (rund 50 Minuten", "ohne die zwei Teile der Aussagenprüfung 2648 s, rund 44 Minuten", "| 504 s |", "rund 50 Minuten")


def test_jede_zelle_traegt_maß_und_laeufe():
    t = T.laden()
    for gruppe in ("haupt", "karte19", "karte7_31", "start_a", "start_b", "laenge_a", "laenge_b", "rausch", "rausch3", "besuch", "seed_wdh"):
        for z in t[gruppe]:
            assert "alle" in z["mass"] and "Läufe" in z["mass"] and "genau E Episoden" in z["mass"] and str(z["laeufe"]) in z["mass"], (gruppe, z["p"])
    for r in t["raster_ziel"] + t["raster_schritt"]:
        assert "Besuchsverteilung" in r["mass"] and r["laeufe"] == 100


# --- Kurzlauf (live) -----------------------------------------------------------------------------------------------------------------------

def test_kurzlauf_td0_liegt_bei_wind_0_5_nach_30_episoden_klar_vorn():
    """30 Läufe, 30 Episoden, 16 α, Abstimmen Zufalls-Seed 1001, Messen 2002 (Wind 0,5, Start 0): kein Test auf Zellen mit |z| < 3, nur auf den großen Abstand."""
    env = ev.neue_pfadwelt(19, 0.5)
    A = len(C.ALPHAS)
    ns, als = [1] * A + [UNENDLICH] * A, list(C.ALPHAS) * 2
    e_ab, _, _ = lerne_online_n(env, C.SEED_ABSTIMMEN, 30, 30, ns, als)
    e_me, _, _ = lerne_online_n(env, C.SEED_MESSEN, 30, 30, ns, als)
    m = e_ab.mean(2)[29]
    aT, aM = int(np.argmin(m[:A])), int(np.argmin(m[A:]))
    d = e_me[29, A + aM] - e_me[29, aT]
    z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert z > 5, z
    assert ev.verdict_besser(float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), float(e_me[29, aT].mean()), float(e_me[29, A + aM].mean())) == "TD(0)"


def test_lernschritt_beispiel_der_readme_und_der_app():
    m = T.haupt(0.5)["zellen"]["10"]
    assert (m["alpha_td"], m["alpha_mc"]) == (0.7, 0.03)
    _in_readme("Beispiel Wind 0,5 nach 10 Episoden: 0,7 für TD(0), 0,03 für MC")
    app = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert "bei Wind 0,5 nach 10 Episoden 0,7 für TD(0) und 0,03 für Monte Carlo" in app
    assert "denselben festen Lernschritt für die ganze Fahrt" not in app and "Gleicher konstanter Lernschritt" not in README
    assert "Rechenzeit" in README


def test_rms_des_startwerts_bei_wind_0_5():
    assert round(T.haupt(0.5)["rms_start"], 3) == 0.548
    _in_readme("(RMS 0,548)")
