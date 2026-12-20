"""Neuberechnung der vorgerechneten Messdaten (`tgm_tabelle.json`) der Demo.

Aufruf (mit dem Python des Test- oder Laufzeit-venv, aus dem Ordner der Demo):
    python tgm_messung.py teil <name> [--ziel ORDNER]     einen Teil rechnen, Ergebnis ORDNER/<name>.json
    python tgm_messung.py alle [--ziel ORDNER]            alle Teile nacheinander (vorhandene Teile werden übersprungen)
    python tgm_messung.py baue [--ziel ORDNER]            die Teile zu tgm_tabelle.json zusammenfügen
    python tgm_messung.py zeit                            Rechenzeit des Einzellaufs und des Ladens der Tabelle
Teile: haupt, karte19, karte7_31, start_a, start_b, laenge_a, laenge_b, rausch, rausch3, dauer, exakt, raster_ziel, raster_schritt, besuch, seed_wdh, wind09
Ein Prozess, ein BLAS-Thread; Dauer insgesamt rund eine Stunde (Windows, ein Rechner ohne andere Last: 40 bis 50 Minuten); jeder Teil unter 10 Minuten.

Protokoll (gemeinsam für die Reihe „Mehrschritt-Lernen“): TD(0) (n = 1) gegen Monte Carlo (n = unendlich, jeder Besuch), konstanter Lernschritt α aus 16 Werten, je Horizont E mit je eigenem
α, abgestimmt auf dem Zufalls-Seed 1001 (Mittel über Läufe bei genau E Episoden) und gemessen auf dem Zufalls-Seed 2002, gepaart (beide Verfahren sehen dieselben
Bahnen), 100 Läufe. Maß: RMS gegen das exakte V* nach genau E Episoden, alle Fächer gleich gewichtet (Raster: Besuchsverteilung)."""

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import tgm_constants as C  # noqa: E402
import tgm_evaluation as ev  # noqa: E402
import tgm_lerner as L  # noqa: E402
import tgm_rng as rng  # noqa: E402
from tgm_welt import Pfadwelt  # noqa: E402

A = len(C.ALPHAS)
ALPHAS = list(C.ALPHAS)
NS = [1] * A + [L.UNENDLICH] * A
ALS = ALPHAS * 2
PUNKTE_ALLE = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000)
HIER = os.path.dirname(os.path.abspath(__file__))


def rund(x, stellen=7):
    return None if x is None else round(float(x), stellen)


def stat(x_td, x_mc):
    """Mittel und Standardfehler beider Fehler und der gepaarten Differenz MC - TD(0) (Arrays über die Läufe)."""
    d = x_mc - x_td
    sd = float(L.se(d))
    z = float(d.mean()) / sd if sd > 0 else 0.0
    return {"rms_td": float(x_td.mean()), "se_td": float(L.se(x_td)), "rms_mc": float(x_mc.mean()), "se_mc": float(L.se(x_mc)),
            "d": float(d.mean()), "se_d": sd, "z": z}


def zeile_horizont(h, aT, aM, st):
    u = ev.verdict_besser(st["d"], st["se_d"], st["rms_td"], st["rms_mc"])
    return {"alpha_td": ALPHAS[aT], "alpha_mc": ALPHAS[aM], "rms_td": rund(st["rms_td"], 6), "se_td": rund(st["se_td"], 6), "rms_mc": rund(st["rms_mc"], 6),
            "se_mc": rund(st["se_mc"], 6), "d": rund(st["d"], 6), "se_d": rund(st["se_d"], 7), "z": rund(st["z"], 3), "urteil": u}


def zerlegung(env, snap_V, a, R):
    """Verzerrung^2 (korrigiert um Var/R) und Varianz über die Läufe, gewichtet mit env.gew: MSE = Verzerrung^2 + Varianz (Schnappschuss V (R, Sd) des Lernschritts a)."""
    V = snap_V[a]
    bias = V.mean(0) - env.Vstar
    var = V.var(axis=0, ddof=1)
    v = float((var * env.gew).sum())
    b2 = float((bias * bias * env.gew).sum()) - v / R
    return {"bias2": rund(b2, 6), "var": rund(v, 6)}


def vergleich_voll(env, R, E, horizonte, V0=0.0, kurven=False, zerlege=False, fest=False, seed_ab=C.SEED_ABSTIMMEN, seed_me=C.SEED_MESSEN):
    """TD(0) gegen MC je Horizont (wie `stueck1_lib.vergleich`), dazu optional Kurven (RMS über Episoden), Zerlegung und die Zählung bei festem α."""
    hor = [h for h in horizonte if h <= E]
    err_t, _, _ = L.lerne_online_n(env, seed_ab, R, E, NS, ALS, V0=V0)
    err_m, snaps, _ = L.lerne_online_n(env, seed_me, R, E, NS, ALS, V0=V0, snap=tuple(hor) if zerlege else ())
    mt = err_t.mean(2)
    zellen = {}
    zer = {}
    for h in hor:
        aT = int(np.argmin(mt[h - 1, :A]))
        aM = int(np.argmin(mt[h - 1, A:]))
        zellen[str(h)] = zeile_horizont(h, aT, aM, stat(err_m[h - 1, aT, :], err_m[h - 1, A + aM, :]))
        if zerlege:
            zer[str(h)] = {"td": zerlegung(env, snaps[h][:A], aT, R) | {"alpha": ALPHAS[aT]},
                           "mc": zerlegung(env, snaps[h][A:], aM, R) | {"alpha": ALPHAS[aM]}}
    aT_ep = np.argmin(mt[:, :A], axis=1)
    aM_ep = np.argmin(mt[:, A:], axis=1)
    dT = err_m[np.arange(E), aT_ep, :]
    dM = err_m[np.arange(E), A + aM_ep, :]
    dd = dM - dT
    se_dd = dd.std(axis=1, ddof=1) / np.sqrt(R)
    zz = ev.zeitreihe_z(dd.mean(1), se_dd)
    mc, td, dz = ev.huellkurve_zaehlung(zz)
    out = {"zellen": zellen, "huell": {"mc": mc, "td": td, "dazwischen": dz, "episoden": E}}
    if E > 1000:
        m1, t1, d1 = ev.huellkurve_zaehlung(zz[:1000])
        out["huell_1000"] = {"mc": m1, "td": t1, "dazwischen": d1, "episoden": 1000}
    if zerlege:
        out["zerlegung"] = zer
    if kurven:
        pts = [q for q in PUNKTE_ALLE if q <= E]
        ix = [q - 1 for q in pts]
        out["kurven"] = {
            "punkte": pts, "alphas": ALPHAS,
            "td_mittel": [[rund(err_m[i, a].mean(), 5) for i in ix] for a in range(A)],
            "td_se": [[rund(L.se(err_m[i, a]), 5) for i in ix] for a in range(A)],
            "mc_mittel": [[rund(err_m[i, A + a].mean(), 5) for i in ix] for a in range(A)],
            "mc_se": [[rund(L.se(err_m[i, A + a]), 5) for i in ix] for a in range(A)],
            "huell_td_mittel": [rund(dT[i].mean(), 5) for i in ix], "huell_td_se": [rund(L.se(dT[i]), 5) for i in ix],
            "huell_mc_mittel": [rund(dM[i].mean(), 5) for i in ix], "huell_mc_se": [rund(L.se(dM[i]), 5) for i in ix],
        }
    if fest:      # gleicher Lernschritt für beide Verfahren: letzte Episode mit MC klar besser, Zählungen
        fz = []
        for a in range(A):
            d = err_m[:, A + a, :] - err_m[:, a, :]
            sd = d.std(axis=1, ddof=1) / np.sqrt(R)
            zf = ev.zeitreihe_z(d.mean(1), sd)
            klar_mc = np.nonzero(zf < -C.SCHWELLE_Z)[0]
            mcn, tdn, dzn = ev.huellkurve_zaehlung(zf)
            vz = np.sign(zf[np.abs(zf) > C.SCHWELLE_Z])
            fz.append({"alpha": ALPHAS[a], "letzte_mc": int(klar_mc[-1]) + 1 if len(klar_mc) else 0, "mc": mcn, "td": tdn, "dazwischen": dzn,
                       "vorzeichenwechsel": int((np.diff(vz) != 0).sum()) if len(vz) > 1 else 0})
        out["fest"] = fz
    return out


def karte3(env, R, E, horizonte):
    """TD(0), MC jeder Besuch und MC Erstbesuch je Horizont (wie `stueck1_lib.vergleich3`)."""
    res = {}
    for seed in (C.SEED_ABSTIMMEN, C.SEED_MESSEN):
        eT, _, _ = L.lerne_online_n(env, seed, R, E, [1] * A, ALPHAS)
        eE, nE, _, _ = L.lerne_mc(env, seed, R, E, ALPHAS, erstbesuch=False)
        eF, nF, _, _ = L.lerne_mc(env, seed, R, E, ALPHAS, erstbesuch=True)
        res[seed] = (eT, eE, eF, nE, nF)
    mT, mE, mF = (res[C.SEED_ABSTIMMEN][i].mean(2) for i in range(3))
    eT, eE, eF, nE, nF = res[C.SEED_MESSEN]
    zeilen = {}
    for h in horizonte:
        aT, aE, aF = (int(np.argmin(m[h - 1])) for m in (mT, mE, mF))
        xT, xE, xF = eT[h - 1, aT], eE[h - 1, aE], eF[h - 1, aF]
        zeilen[str(h)] = {"jeder": zeile_horizont(h, aT, aE, stat(xT, xE)), "erst": zeile_horizont(h, aT, aF, stat(xT, xF))}
    return {"zellen": zeilen, "besuche_jeder": rund(nE.mean(), 2), "besuche_erst": rund(nF.mean(), 2)}


def kopf_zelle(N, p, V0, R, E, **zus):
    d = {"N": N, "p": p, "V0": rund(V0, 6), "laeufe": R, "episoden": E,
         "gleichmittel_vstar": rund(ev.gleichmittel_vstar(N, p), 6), "streuung_ausgang": rund(ev.streuung_ausgang(N, p), 6),
         "streuung_start": rund(ev.streuung_start(N, p), 6), "abstand": rund(ev.anfangsabstand(N, p, V0), 6), "rms_start": rund(ev.rms_start(N, p, V0), 6)}
    d.update(zus)
    return d


def pfad(N, p, sigma=0.0):
    if sigma:
        return L.RauschPfad(N, p, besuchsgewicht=False, sigma=sigma)
    return Pfadwelt(N, p, besuchsgewicht=False)


def mittel_vstar(env):
    return float((env.gew * env.Vstar).sum())     # wie die Vormessung (Vstar aus dem linearen System des Kerns)


# --- Teile -------------------------------------------------------------------------------------------------------------------------------------

def teil_haupt():
    """Hauptkarte: N = 19, Start 0 (Orakel-Start), p = 0,5 bis 0,9; 1000 Episoden (p = 0,65 und 0,7: 3000); mit Kurven, Zerlegung und fester α-Zählung."""
    zellen = []
    for p in C.WINDE:
        E = 3000 if p in (0.65, 0.7) else 1000
        t = time.time()
        env = pfad(19, p)
        r = vergleich_voll(env, 100, E, list(C.HORIZONTE) + list(C.HORIZONTE_LANG), V0=0.0, kurven=True, zerlege=True, fest=True)
        zellen.append(kopf_zelle(19, p, 0.0, 100, E, start="0") | r)
        print(f"haupt p = {p}, E = {E}: {time.time() - t:.0f} s", flush=True)
    return zellen


def teil_karte19():
    out = []
    for p in C.WINDE:
        t = time.time()
        out.append(kopf_zelle(19, p, 0.0, 100, 300, start="0") | karte3(pfad(19, p), 100, 300, C.HORIZONTE))
        print(f"karte19 p = {p}: {time.time() - t:.0f} s", flush=True)
    return out


def teil_karte7_31():
    out = []
    for p in (0.55, 0.6, 0.65, 0.7, 0.8):
        t = time.time()
        out.append(kopf_zelle(7, p, 0.0, 100, 300, start="0") | karte3(pfad(7, p), 100, 300, C.HORIZONTE))
        print(f"karte N = 7 p = {p}: {time.time() - t:.0f} s", flush=True)
    for p in (0.55, 0.6):
        t = time.time()
        out.append(kopf_zelle(31, p, 0.0, 50, 300, start="0") | karte3(pfad(31, p), 50, 300, C.HORIZONTE))
        print(f"karte N = 31 p = {p}: {time.time() - t:.0f} s", flush=True)
    return out


def _start(ps):
    out = []
    for p in ps:
        env = pfad(19, p)
        m = mittel_vstar(env)
        liste = [("-0.5", -0.5), ("+0.5", 0.5)] + ([("mittel", m)] if p != 0.5 else [])
        for name, V0 in liste:
            t = time.time()
            r = vergleich_voll(env, 100, 300, C.HORIZONTE, V0=V0)
            out.append(kopf_zelle(19, p, V0, 100, 300, start=name) | r)
            print(f"start p = {p}, V0 = {V0:+.4f} ({name}): {time.time() - t:.0f} s", flush=True)
    return out


def teil_start_a():
    return _start((0.5, 0.55, 0.6))


def teil_start_b():
    return _start((0.65, 0.7, 0.9))


def _laenge(Ns, E, hor):
    out = []
    for N in Ns:
        t = time.time()
        out.append(kopf_zelle(N, 0.5, 0.0, 100, E, start="0") | vergleich_voll(pfad(N, 0.5), 100, E, hor, V0=0.0))
        print(f"laenge N = {N}: {time.time() - t:.0f} s", flush=True)
    return out


def teil_laenge_a():
    return _laenge((3, 5, 7, 11, 31), 300, C.HORIZONTE)


def teil_laenge_b():
    return _laenge((41, 51, 61), 30, (3, 10, 30))


def _rausch(liste, E, hor):
    out = []
    for p, sigmas in liste:
        for s in sigmas:
            t = time.time()
            env = pfad(19, p, sigma=s)
            out.append(kopf_zelle(19, p, 0.0, 100, E, start="0", sigma=s) | vergleich_voll(env, 100, E, hor, V0=0.0))
            print(f"rausch p = {p}, sigma = {s}: {time.time() - t:.0f} s", flush=True)
    return out


def teil_rausch():
    return _rausch(((0.9, (0.0, 0.1, 0.2, 0.3, 0.5, 1.0)), (0.65, (0.0, 0.1, 0.3, 1.0))), 300, C.HORIZONTE)


def teil_rausch3():
    return _rausch(((0.9, (0.5, 1.0)),), 3000, (100, 300, 1000, 3000))


def teil_dauer():
    """Dauerbetrieb ab V0 = V* (kein Anfangsfehler): RMS von MC und TD(0) bei gleichem α, Episoden 101 bis 200 gemittelt, 200 Läufe, Seed 2002."""
    als = [0.01, 0.03, 0.1, 0.3]
    out = []
    for p in (0.5, 0.65):
        for bg in (False, True):
            env = Pfadwelt(19, p, besuchsgewicht=bg)
            ns = [1] * len(als) + [L.UNENDLICH] * len(als)
            err, _, _ = L.lerne_online_n(env, C.SEED_MESSEN, 200, 200, ns, als * 2, V0=env.Vstar)
            m = err[100:].mean(axis=0).mean(1)
            rt, rm = m[:len(als)], m[len(als):]
            out.append({"p": p, "gewicht": "besuch" if bg else "gleich", "laeufe": 200, "alphas": als,
                        "rms_td": [rund(x, 5) for x in rt], "rms_mc": [rund(x, 5) for x in rm],
                        "verhaeltnis": [rund(b / a, 3) for a, b in zip(rt, rm)], "varianzverhaeltnis": [rund((b / a) ** 2, 2) for a, b in zip(rt, rm)]})
            print(f"dauer p = {p}, {'Besuchsgewicht' if bg else 'gleich'}", flush=True)
    return out


def teil_exakt():
    import tgm_exakt as X
    return X.messdaten()


def _raster(var):
    from tgm_raster import Rasterwelt
    gamma, schritt = (0.99, 0.0) if var == "ziel" else (1.0, -1.0)
    alphas = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    a = len(alphas)
    ns = [1] * a + [L.UNENDLICH] * a
    als = alphas * 2
    hor = list(C.HORIZONTE)
    ergebnis = []
    for modus in ("null", "mittel"):
        zeilen = []
        k = 0
        for p in (0.0, 0.1, 0.2):
            for eps in (0.05, 0.3):
                for m in range(3):
                    t = time.time()
                    zl = 6 + int(rng.ganzzahl(555, 41, k, 0, 7))
                    env = Rasterwelt(zl, seed=3000 + k, p=p, eps=eps, gamma=gamma, schritt=schritt)
                    skala = float(np.sqrt((env.gew * env.Vstar ** 2).sum()))
                    V0 = 0.0 if modus == "null" else float((env.gew * env.Vstar).sum())
                    et, _, _ = L.lerne_online_n(env, 1501, 100, 300, ns, als, V0=V0)
                    em, _, _ = L.lerne_online_n(env, 2602, 100, 300, ns, als, V0=V0)
                    et, em = et / skala, em / skala
                    mt = et.mean(2)
                    urteile, werte = [], []
                    for h in hor:
                        aT = int(np.argmin(mt[h - 1, :a]))
                        aM = int(np.argmin(mt[h - 1, a:]))
                        x, y = em[h - 1, aT], em[h - 1, a + aM]
                        st = stat(x, y)
                        u = "MC" if st["z"] < -2 else "TD(0)" if st["z"] > 2 else "offen"
                        urteile.append(u)
                        werte.append({"rel_td": rund(st["rms_td"], 4), "rel_mc": rund(st["rms_mc"], 4), "d": rund(st["d"], 4), "z": rund(st["z"], 2)})
                    zeilen.append({"zeilen": zl, "p": p, "eps": eps, "instanz": k, "erw_laenge": rund(env.erw_laenge, 1), "V0": rund(V0, 4), "skala": rund(skala, 4),
                                   "urteile": urteile, "werte": werte})
                    print(f"raster {var} {modus} Instanz {k}: {time.time() - t:.0f} s", flush=True)
                    k += 1
        zaehl = []
        for ih, h in enumerate(hor):
            zaehl.append({"horizont": h, **{u: sum(1 for z in zeilen if z["urteile"][ih] == u) for u in ("MC", "TD(0)", "offen")}, "von": len(zeilen)})
        ergebnis.append({"belohnung": var, "gamma": gamma, "schritt": schritt, "start": modus, "laeufe": 100, "episoden": 300, "seed_abstimmen": 1501, "seed_messen": 2602,
                         "zaehlung": zaehl, "instanzen": zeilen})
    return ergebnis


def teil_raster_ziel():
    return _raster("ziel")


def teil_raster_schritt():
    return _raster("schritt")


def teil_besuch():
    """Variante: Fehler mit der exakten Besuchsverteilung statt gleichem Gewicht (N = 19, Start 0, MC jeder Besuch): Karte bis 300 Episoden und p = 0,65 bis 3000."""
    out = []
    for p in C.WINDE:
        E = 3000 if p == 0.65 else 300
        t = time.time()
        env = Pfadwelt(19, p, besuchsgewicht=True)
        out.append(kopf_zelle(19, p, 0.0, 100, E, start="0", gewicht="besuch") | vergleich_voll(env, 100, E, list(C.HORIZONTE) + ([1000, 3000] if E == 3000 else []), V0=0.0))
        print(f"besuch p = {p}: {time.time() - t:.0f} s", flush=True)
    return out


SEED_PAARE_WDH = ((1101, 2102), (1103, 2104), (1105, 2106))      # andere Zufalls-Seed-Paare (Abstimmen, Messen) für die Wiederholung der knappen Zellen


def teil_seed_wdh():
    """Wiederholung mit anderen Zufalls-Seed-Paaren (unabhängige Nachprüfung): Wind 0,55 und 0,6 mit Start 0 (1000 Episoden, mit Hüllkurve), Wind 0,6 mit Start im Mittel (300 Episoden)."""
    out = []
    for sa, sm in SEED_PAARE_WDH:
        for p in (0.55, 0.6):
            t = time.time()
            r = vergleich_voll(pfad(19, p), 100, 1000, list(C.HORIZONTE) + [1000], V0=0.0, seed_ab=sa, seed_me=sm)
            out.append(kopf_zelle(19, p, 0.0, 100, 1000, start="0", seed_abstimmen=sa, seed_messen=sm) | r)
            print(f"seed_wdh Seeds {sa}/{sm} p = {p} Start 0: {time.time() - t:.0f} s", flush=True)
        t = time.time()
        env = pfad(19, 0.6)
        m = mittel_vstar(env)
        r = vergleich_voll(env, 100, 300, C.HORIZONTE, V0=m, seed_ab=sa, seed_me=sm)
        out.append(kopf_zelle(19, 0.6, m, 100, 300, start="mittel", seed_abstimmen=sa, seed_messen=sm) | r)
        print(f"seed_wdh Seeds {sa}/{sm} p = 0,6 Start im Mittel: {time.time() - t:.0f} s", flush=True)
    return out


def teil_wind09():
    """Wind 0,9, Start 0: wo der Fehler liegt und wie oft die Fächer betreten werden (unabhängige Nachprüfung). Anteil der Fächer 1 bis 9 am quadratischen Fehler (bestes α je Verfahren,
    Zufalls-Seed 2002, 100 Läufe) und Besuche je Fach und Episode (100 Läufe mal 100 Episoden = 10000 Episoden, Zufalls-Seed 2002)."""
    env = pfad(19, 0.9)
    hor = (300, 1000)
    err_t, _, _ = L.lerne_online_n(env, C.SEED_ABSTIMMEN, 100, 1000, NS, ALS)
    mt = err_t.mean(2)
    _, snaps, _ = L.lerne_online_n(env, C.SEED_MESSEN, 100, 1000, NS, ALS, snap=hor)
    je_horizont = {}
    for h in hor:
        aT, aM = int(np.argmin(mt[h - 1, :A])), int(np.argmin(mt[h - 1, A:]))
        row = {"alpha_td": ALPHAS[aT], "alpha_mc": ALPHAS[aM]}
        for name, V in (("td", snaps[h][aT]), ("mc", snaps[h][A + aM])):
            d2 = ((V - env.Vstar) ** 2).mean(0)[1:20]            # mittlerer quadratischer Fehler je Fach über die Läufe (Fächer 1 bis 19)
            row["anteil_1_9_" + name] = rund(d2[:9].sum() / d2.sum(), 6)
            row["fehler_je_fach_" + name] = [rund(np.sqrt(x), 4) for x in d2]
        je_horizont[str(h)] = row
    zaehl = np.zeros(21)
    for ep in range(100):
        b = env.episoden(C.SEED_MESSEN, np.arange(100), ep)
        mask = np.arange(b.traj.shape[1])[None, :] < b.L[:, None]          # nur Zeitpunkte, an denen der Roboter in einem Fach steht (nicht im Ziel)
        zaehl += np.bincount(b.traj[mask], minlength=21)
    return {"p": 0.9, "N": 19, "start": "0", "laeufe": 100, "episoden_gezaehlt": 10000, "horizonte": je_horizont,
            "besuche_je_episode": [rund(x / 10000, 4) for x in zaehl[1:20]], "besuche_zaehler": [int(x) for x in zaehl[1:20]]}


TEILE = {
    "haupt": teil_haupt, "karte19": teil_karte19, "karte7_31": teil_karte7_31, "start_a": teil_start_a, "start_b": teil_start_b,
    "laenge_a": teil_laenge_a, "laenge_b": teil_laenge_b, "rausch": teil_rausch, "rausch3": teil_rausch3, "dauer": teil_dauer, "exakt": teil_exakt,
    "raster_ziel": teil_raster_ziel, "raster_schritt": teil_raster_schritt, "besuch": teil_besuch,
    "seed_wdh": teil_seed_wdh, "wind09": teil_wind09,
}
REIHENFOLGE = ["exakt", "dauer", "haupt", "karte19", "start_a", "start_b", "karte7_31", "laenge_a", "laenge_b", "rausch", "rausch3", "raster_ziel", "raster_schritt", "besuch", "seed_wdh", "wind09"]


def lauf_teil(name, ziel):
    pfad_json = os.path.join(ziel, name + ".json")
    if os.path.exists(pfad_json):
        print(f"{name}: vorhanden, übersprungen", flush=True)
        return
    t = time.time()
    daten = TEILE[name]()
    with open(pfad_json, "w", encoding="utf-8") as f:
        json.dump({"teil": name, "dauer_s": round(time.time() - t, 1), "daten": daten}, f, ensure_ascii=False)
    print(f"== {name}: {time.time() - t:.0f} s", flush=True)


def baue(ziel):
    gesamt = {"meta": {"version": 1, "erzeugt_von": "tgm_messung.py", "laeufe": C.LAEUFE, "seed_abstimmen": C.SEED_ABSTIMMEN, "seed_messen": C.SEED_MESSEN,
                       "alphas": ALPHAS, "horizonte": list(C.HORIZONTE), "horizonte_lang": list(C.HORIZONTE_LANG), "schwelle_z": C.SCHWELLE_Z,
                       "boden_fehler": C.BODEN_FEHLER, "boden_se": C.BODEN_SE, "mass": C.MASS, "dauer_s": {}}}
    for name in REIHENFOLGE:
        pfad_json = os.path.join(ziel, name + ".json")
        if not os.path.exists(pfad_json):
            print(f"FEHLT: {name}")
            continue
        with open(pfad_json, encoding="utf-8") as f:
            teil = json.load(f)
        daten = teil["daten"]
        for z in daten if isinstance(daten, list) else []:
            if isinstance(z, dict) and "zellen" in z and "N" in z:          # jede Zelle trägt ihr Maß (Besuchsverteilung nur in der Variante und auf dem Raster)
                m = C.MASS.replace("alle 19 Fächer", f"alle {z['N']} Fächer").replace("über 100 Läufe", f"über {z.get('laeufe', 100)} Läufe")
                z["mass"] = m if (name != "besuch" and z.get("gewicht") != "besuch") else m.replace("alle {0} Fächer gleich gewichtet".format(z["N"]), "mit der exakten Besuchsverteilung gewichtet (statt alle {0} Fächer gleich)".format(z["N"]))
            if isinstance(z, dict) and "zaehlung" in z:
                z["mass"] = ("Fehler (RMS gegen das exakte V* der festen Politik) nach genau E Episoden, mit der exakten Besuchsverteilung gewichtet, geteilt durch die Skala "
                             "(Wurzel des gewichteten Mittels von V*²), Mittel über 100 Läufe, je Instanz; abgestimmt auf Zufalls-Seed 1501, gemessen auf 2602")
        gesamt[name] = daten
        gesamt["meta"]["dauer_s"][name] = teil["dauer_s"]
    with open(os.path.join(HIER, "tgm_tabelle.json"), "w", encoding="utf-8") as f:
        json.dump(gesamt, f, ensure_ascii=False, separators=(",", ":"))
    print("tgm_tabelle.json geschrieben,", os.path.getsize(os.path.join(HIER, "tgm_tabelle.json")), "Bytes")


def zeit():
    """Rechenzeit des Einzellaufs (live in der App) und des Ladens der Tabelle: je Wind 30 Läufe mit verschiedenen Zufalls-Seeds, 30 Episoden, beide Verfahren (Start 0)."""
    import tgm_tabelle as T
    ev.einzellauf(0.5, "0", 1)
    for p in (0.5, 0.6, 0.9):
        zs = []
        for seed in range(100, 130):
            t = time.perf_counter()
            ev.einzellauf(p, "0", seed)
            zs.append(time.perf_counter() - t)
        zs.sort()
        print(f"Einzellauf Wind {p}: Minimum {zs[0]:.3f} s, Median {zs[len(zs) // 2]:.3f} s, Maximum {zs[-1]:.3f} s ({len(zs)} Läufe)")
    T.laden.cache_clear()
    t = time.perf_counter()
    T.laden()
    print(f"Tabelle laden: {time.perf_counter() - t:.3f} s")


if __name__ == "__main__":
    args = sys.argv[1:]
    ziel = HIER if "--ziel" not in args else args[args.index("--ziel") + 1]
    os.makedirs(ziel, exist_ok=True)
    if args and args[0] == "teil":
        lauf_teil(args[1], ziel)
    elif args and args[0] == "alle":
        for n in REIHENFOLGE:
            lauf_teil(n, ziel)
    elif args and args[0] == "baue":
        baue(ziel)
    elif args and args[0] == "zeit":
        zeit()
    else:
        print(__doc__)
