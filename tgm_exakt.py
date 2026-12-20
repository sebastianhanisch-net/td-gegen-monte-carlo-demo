"""Die Mini-Instanz von Hand und exakt in Brüchen (Orakel): zwei Zustände A und B, Start A, Wind 0,5, Ziele -1 links und +1 rechts, gamma = 1.

Von A führt „links“ ins Ziel -1 und „rechts“ nach B, von B führt „links“ nach A und „rechts“ ins Ziel +1. Je Länge L gibt es genau einen Pfad mit Wahrscheinlichkeit 2^(-L):
ungerade L enden bei -1, gerade bei +1. Wahre Werte V*(A) = -1/3 und V*(B) = +1/3. Alles mit `fractions.Fraction`, ohne Zufall und ohne die Lerner der Demo
(eigene Aktualisierungsregeln): ein anderer Rechenweg als `tgm_lerner.py`.

Die Erwartung über alle Pfade ist unendlich lang; gerechnet wird bis zur Länge `lmax` je Episode, die Restmasse (2^-lmax je Episode) wird ausgewiesen.
"""

from fractions import Fraction as F

V_STERN = {1: F(-1, 3), 2: F(1, 3)}


def bahn2(laenge: int):
    """Positionsfolge und Endbelohnung des Pfades der Länge `laenge` (ungerade: links -1, gerade: rechts +1)."""
    pos = [1 if t % 2 == 0 else 2 for t in range(laenge)]
    if laenge % 2 == 1:
        return pos + [0], -1
    return pos + [3], +1


def td0(V, pos, rend, alpha):
    """TD(0), jede Aktualisierung sofort; der Endzustand hat den Wert 0, die Belohnung rend fällt im letzten Schritt."""
    n = len(pos) - 1
    for t in range(n):
        s, s2 = pos[t], pos[t + 1]
        r = rend if t == n - 1 else 0
        ziel = r + (V[s2] if s2 in (1, 2) else 0)
        V[s] = V[s] + alpha * (ziel - V[s])


def mc(V, pos, rend, alpha):
    """Monte Carlo mit jedem Besuch: Rückgabe = rend für alle Zeitschritte (gamma = 1, nur die Endbelohnung)."""
    n = len(pos) - 1
    for t in range(n):
        s = pos[t]
        V[s] = V[s] + alpha * (rend - V[s])


def mc_erst(V, pos, rend, alpha):
    """Monte Carlo mit Erstbesuch: nur der erste Besuch jedes Zustands in der Episode."""
    n = len(pos) - 1
    gesehen = set()
    for t in range(n):
        s = pos[t]
        if s not in gesehen:
            gesehen.add(s)
            V[s] = V[s] + alpha * (rend - V[s])


VERFAHREN = {"TD(0)": td0, "MC": mc, "MC Erstbesuch": mc_erst}


def verteilung(methode, alpha, lmax: int, episoden: int):
    """Liste (Wahrscheinlichkeit, V_A, V_B) über alle Folgen von Pfadlängen 1..lmax in `episoden` Episoden (1 oder 2), Start V0 = 0."""
    if episoden == 1:
        folgen = [(l1,) for l1 in range(1, lmax + 1)]
    else:
        folgen = [(l1, l2) for l1 in range(1, lmax + 1) for l2 in range(1, lmax + 1)]
    res = []
    for fo in folgen:
        V = {1: F(0), 2: F(0)}
        w = F(1)
        for laenge in fo:
            pos, rend = bahn2(laenge)
            methode(V, pos, rend, alpha)
            w *= F(1, 2 ** laenge)
        res.append((w, V[1], V[2]))
    return res


def kennzahlen(res):
    """Erfasste Masse, Erwartung und Varianz von V_A und V_B, Verzerrung^2 (Mittel über beide Zustände), Varianz (Mittel), MSE (Mittel über Pfade und Zustände)."""
    m = sum(w for w, _, _ in res)
    ea = sum(w * a for w, a, _ in res) / m
    eb = sum(w * b for w, _, b in res) / m
    va = sum(w * (a - ea) ** 2 for w, a, _ in res) / m
    vb = sum(w * (b - eb) ** 2 for w, _, b in res) / m
    bias2 = ((ea - V_STERN[1]) ** 2 + (eb - V_STERN[2]) ** 2) / 2
    var = (va + vb) / 2
    mse = sum(w * (((a - V_STERN[1]) ** 2 + (b - V_STERN[2]) ** 2) / 2) for w, a, b in res) / m
    return {"masse": m, "E_A": ea, "E_B": eb, "var_A": va, "var_B": vb, "bias2": bias2, "var": var, "mse": mse}


def handinstanz(methode, alpha=F(1, 2)):
    """Drei Bahnen: A -> B -> +1 (L = 2) zweimal, dann A -> B -> A -> -1 (L = 3); (V_A, V_B) nach jeder Episode."""
    V = {1: F(0), 2: F(0)}
    out = []
    for laenge in (2, 2, 3):
        pos, rend = bahn2(laenge)
        methode(V, pos, rend, alpha)
        out.append((V[1], V[2]))
    return out


def tabelle(lmax1: int = 60, lmax2: int = 40, alpha=F(1, 2)):
    """Kennzahlen nach 1 und 2 Episoden für TD(0) und MC (jeder Besuch), exakt in Brüchen (bis zur Länge lmax je Episode)."""
    return {(ep, name): kennzahlen(verteilung(VERFAHREN[name], alpha, lm, ep)) for ep, lm in ((1, lmax1), (2, lmax2)) for name in ("TD(0)", "MC")}


def messdaten():
    """Für `tgm_tabelle.json`: Hand-Tabelle (Brüche als Text) und Kennzahlen als Zahlen."""
    hand = {name: [[str(a), str(b)] for a, b in handinstanz(VERFAHREN[name])] for name in ("TD(0)", "MC")}
    kz = []
    for (ep, name), k in tabelle().items():
        kz.append({"episoden": ep, "verfahren": name, "E_A": float(k["E_A"]), "E_B": float(k["E_B"]), "var_A": float(k["var_A"]), "var_B": float(k["var_B"]),
                   "bias2": float(k["bias2"]), "var": float(k["var"]), "mse": float(k["mse"]), "masse": float(k["masse"]), "lmax": 60 if ep == 1 else 40})
    return {"alpha": "1/2", "V0": 0, "hand": hand, "kennzahlen": kz}
