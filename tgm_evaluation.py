"""Kennzahlen, Urteile und Verdikte der Demo (reine Funktionen; die App ruft `getattr(st, Art)(Text)`).

Urteil je Zelle: „MC“ oder „TD(0)“ nur bei |z| > 2 (z = Mittel der gepaarten Differenz RMS(MC) - RMS(TD(0)) durch ihren Standardfehler), sonst „offen“;
„Boden“, wenn beide Fehler höchstens BODEN_FEHLER betragen und der Standardfehler der Differenz unter BODEN_SE liegt (der Unterschied ist dann zu klein,
um ihn zu sehen, und z durch den fast verschwindenden Standardfehler aufgebläht). Die Urteile sind nicht für Mehrfachtests korrigiert.
"""

import numpy as np

import tgm_constants as C
from tgm_lerner import UNENDLICH, lerne_online_n
from tgm_welt import Pfadwelt, vstar_spielerruin


def neue_pfadwelt(N: int = C.N_FAECHER, p: float = 0.5) -> Pfadwelt:
    """Pfad mit gleichem Gewicht je Fach; V* aus der Spielerruin-Formel (reine Arithmetik) statt aus dem linearen System (LAPACK, plattformabhängig im letzten Bit)."""
    env = Pfadwelt(N, p, besuchsgewicht=False)
    env.Vstar[1:N + 1] = vstar_spielerruin(N, p)
    return env


def gleichmittel_vstar(N: int, p: float) -> float:
    """Mittel der wahren Werte über alle N Fächer (gleiches Gewicht). Bei p = 0,5 genau 0 (Symmetrie)."""
    v = vstar_spielerruin(N, p)
    return float(v.mean())


def streuung_ausgang(N: int, p: float) -> float:
    """„Streuung des Ausgangs, Mittel über alle Fächer“: Mittel von 1 - V*(s)^2 (die Rückgabe ist +1 oder -1; 1 heißt Münzwurf, 0 heißt: steht fest)."""
    v = vstar_spielerruin(N, p)
    return float(np.mean(1.0 - v * v))


def streuung_start(N: int, p: float) -> float:
    """Var(G | Start) = 1 - V*(Start)^2: die Streuung des Ausgangs am Start selbst (nicht das Mittel über alle Fächer)."""
    v = vstar_spielerruin(N, p)
    return float(1.0 - v[(N + 1) // 2 - 1] ** 2)


def start_wert(start: str, N: int, p: float) -> float:
    """Anfangswert V0 (für alle Fächer gleich) zur Auswahl der App."""
    if start == "mittel":
        return gleichmittel_vstar(N, p)
    return {"0": 0.0, "+0.5": 0.5, "-0.5": -0.5}[start]


def anfangsabstand(N: int, p: float, V0: float) -> float:
    """Abstand zum Mittel der wahren Werte, |V0 - Gleichmittel von V*|. Nicht der Fehler des Startwerts (dafür `rms_start`)."""
    return abs(V0 - gleichmittel_vstar(N, p))


def rms_start(N: int, p: float, V0: float) -> float:
    """Fehler des Startwerts selbst vor dem ersten Lernschritt: RMS von V0 gegen alle wahren Werte (gleiches Gewicht)."""
    v = vstar_spielerruin(N, p)
    return float(np.sqrt(np.mean((v - V0) ** 2)))


def verdict_besser(d: float, se_d: float, fehler_td: float, fehler_mc: float) -> str:
    """Urteil einer Zelle: 'MC', 'TD(0)', 'offen' oder 'Boden'. d = Mittel von RMS(MC) - RMS(TD(0)) (negativ: MC besser), se_d = Standardfehler von d."""
    if max(fehler_td, fehler_mc) <= C.BODEN_FEHLER and se_d < C.BODEN_SE:
        return "Boden"
    if se_d <= 0:
        return "offen"
    z = d / se_d
    if z < -C.SCHWELLE_Z:
        return "MC"
    if z > C.SCHWELLE_Z:
        return "TD(0)"
    return "offen"


def huellkurve_zaehlung(z) -> tuple[int, int, int]:
    """Hüllkurve: je Episode das beste α jedes Verfahrens; Zahl der Episoden mit MC klar besser (z < -2), TD(0) klar besser (z > 2), dazwischen.
    Eine Zählung der Dauer des Vorsprungs in Episoden derselben Läufe, kein Stichprobenumfang."""
    z = np.asarray(z, dtype=float)
    return int((z < -C.SCHWELLE_Z).sum()), int((z > C.SCHWELLE_Z).sum()), int(((z >= -C.SCHWELLE_Z) & (z <= C.SCHWELLE_Z)).sum())


def zeitreihe_z(d_mittel, d_se):
    """z je Episode aus Mittel und Standardfehler der gepaarten Differenz; bei Standardfehler 0 ist z = 0 (offen), nie eine Division durch 0."""
    d_mittel = np.asarray(d_mittel, dtype=float)
    d_se = np.asarray(d_se, dtype=float)
    return np.where(d_se > 0, d_mittel / np.where(d_se > 0, d_se, 1.0), 0.0)


# --- Anzeige -----------------------------------------------------------------------------------------------------------------------------------

def komma(x: float, stellen: int = 2) -> str:
    """Dezimalkomma statt Punkt (deutsche Anzeige)."""
    return f"{x:.{stellen}f}".replace(".", ",")


def liste_deutsch(zahlen) -> str:
    z = [str(int(x)) for x in zahlen]
    if len(z) == 1:
        return z[0]
    return ", ".join(z[:-1]) + " und " + z[-1]


_LABEL_TEXT = {
    "MC": "Monte Carlo klar vorn",
    "TD(0)": "TD(0) klar vorn",
    "offen": "kein klarer Unterschied (|z| höchstens 2)",
    "Boden": "beide Verfahren am Fehlerboden (Unterschied zu klein, um ihn zu sehen)",
}


def verdict_zeile(wind: float, start: str, urteile: dict) -> tuple[str, str]:
    """Verdikt zur gewählten Zeile der Karte als (Art, Text). `urteile`: {Episodenzahl: 'MC' | 'TD(0)' | 'offen' | 'Boden'} (in aufsteigender Reihenfolge der Episoden)."""
    gruppen: list[tuple[str, list[int]]] = []
    for ep, u in sorted(urteile.items()):
        if gruppen and gruppen[-1][0] == u:
            gruppen[-1][1].append(ep)
        else:
            gruppen.append((u, [ep]))
    teile = [f"nach {liste_deutsch(eps)} Episoden {_LABEL_TEXT[u]}" for u, eps in gruppen]
    text = f"Bei Wind {komma(wind)} und {C.START_KURZ[start]}: " + "; ".join(teile) + f" (Maß: {C.MASS_KURZ}; Urteil nur bei |z| > 2, nicht für Mehrfachtests korrigiert)."
    labels = {u for u, _ in gruppen}
    if labels == {"TD(0)"}:
        return "success", text
    if len(labels) == 1:
        return "info", text
    if "MC" in labels and "TD(0)" in labels:
        return "warning", text + " Die Fehlerkurven kreuzen sich: Monte Carlo liegt anfangs vorn, später TD(0)." if gruppen[0][0] == "MC" else text
    return "info", text


def verdict_huelle(wind: float, E: int, mc: int, td: int, dazwischen: int) -> tuple[str, str]:
    """Verdikt zur Hüllkurve (bestes α je Episode): Dauer des Vorsprungs in Episoden derselben 100 Läufe."""
    text = (f"Bei Wind {komma(wind)} und Start 0, mit dem besten Lernschritt je Episodenzahl, liegt in {mc} von {E} Episoden Monte Carlo klar vorn, in {td} TD(0), "
            f"in {dazwischen} ist der Unterschied nicht klar (Zählung derselben 100 Läufe, kein Stichprobenumfang).")
    if mc == 0 and td > 0:
        return "success", text
    if td == 0 and mc > 0:
        return "info", text
    return "warning", text


def verdict_fest(wind: float, alpha: float, E: int, letzte_mc: int, mc: int, td: int) -> tuple[str, str]:
    """Verdikt zu festem α für beide Verfahren (Start 0): bis zu welcher Episode Monte Carlo noch klar vorn liegt."""
    a = komma(alpha, 3).rstrip("0").rstrip(",") if alpha < 0.1 else komma(alpha, 1)
    if mc == 0:
        return "success", (f"Mit festem Lernschritt {a} liegt bei Wind {komma(wind)} und Start 0 Monte Carlo in keiner der {E} Episoden klar vorn; "
                           f"TD(0) liegt in {td} Episoden klar vorn.")
    if td == 0:
        return "info", (f"Mit festem Lernschritt {a} liegt bei Wind {komma(wind)} und Start 0 Monte Carlo in {mc} von {E} Episoden klar vorn "
                        f"(letzte Episode: {letzte_mc}); TD(0) in keiner.")
    return "warning", (f"Mit festem Lernschritt {a} liegt bei Wind {komma(wind)} und Start 0 Monte Carlo in {mc} von {E} Episoden klar vorn "
                       f"(zuletzt in Episode {letzte_mc}), TD(0) in {td}: die Fehlerkurven kreuzen sich.")


# --- Einzellauf (live) -------------------------------------------------------------------------------------------------------------------------

def einzellauf(wind: float, start: str, seed: int, N: int = C.N_FAECHER, alpha: float = C.ALPHA_EINZELLAUF, episoden=C.EINZELLAUF_EPISODEN):
    """Ein Lauf (R = 1) von TD(0) und Monte Carlo (jeder Besuch) auf denselben Bahnen. Rückgabe: wahre Werte V*(1..N), {Episode: (V_TD, V_MC)} über die N Fächer,
    RMS-Verlauf (Episoden, 2) (Spalte 0 TD, Spalte 1 MC)."""
    env = neue_pfadwelt(N, wind)
    V0 = start_wert(start, N, wind)
    err, snaps, _ = lerne_online_n(env, seed, 1, max(episoden), [1, UNENDLICH], [alpha, alpha], snap=tuple(episoden), V0=V0)
    werte = {ep: (snaps[ep][0, 0, 1:N + 1].copy(), snaps[ep][1, 0, 1:N + 1].copy()) for ep in episoden}
    return env.Vstar[1:N + 1].copy(), werte, err[:, :, 0]
