"""Zugriff auf die vorgerechneten Messdaten `tgm_tabelle.json` (erzeugt von `tgm_messung.py`; 100 Läufe, Seeds 1001 / 2002, Urteil |z| > 2).

Die App rechnet keine Urteile neu: sie liest sie hier, damit keine Zelle mit |z| um 2 zwischen Plattformen kippt (Mittelbildung hängt im letzten Bit von numpy ab).
Jede Zelle trägt ihr Maß, ihren Start (`start`, `V0`) und ihre Läufe; `pruefe_zellen` verlangt das.
"""

import json
import os
from functools import lru_cache

import tgm_constants as C

PFAD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tgm_tabelle.json")


@lru_cache(maxsize=1)
def laden() -> dict:
    with open(PFAD, encoding="utf-8") as f:
        return json.load(f)


def _finde(zellen, **kw):
    for z in zellen:
        if all(z.get(k) == v for k, v in kw.items()):
            return z
    raise KeyError(kw)


def haupt(p: float) -> dict:
    """Hauptkarte: N = 19, Start 0 (Orakel-Start), 1000 Episoden (p = 0,65 und 0,7: 3000), mit Kurven, Zerlegung und fester α-Zählung."""
    return _finde(laden()["haupt"], p=p)


def start_zelle(p: float, start: str) -> dict:
    """Zelle zu Wind und Start (N = 19, bis 300 Episoden, bei Start 0 bis 1000 und mehr). Bei Wind 0,5 ist „im Mittel“ dasselbe wie Start 0."""
    if start == "0" or (start == "mittel" and p == 0.5):
        return haupt(p)
    t = laden()
    return _finde(t["start_a"] + t["start_b"], p=p, start=start)


def urteile(p: float, start: str, horizonte=C.HORIZONTE) -> dict:
    z = start_zelle(p, start)["zellen"]
    return {h: z[str(h)]["urteil"] for h in horizonte}


def karte(start: str, horizonte=C.HORIZONTE) -> dict:
    """{Wind: {Episoden: Urteil}} für alle sechs Winde bei gegebenem Start."""
    return {p: urteile(p, start, horizonte) for p in C.WINDE}


def karte_grenz(start: str, horizonte=C.HORIZONTE) -> dict:
    """{Wind: {Episoden: Grenzfall?}}: |z| zwischen GRENZ_UNTEN und GRENZ_OBEN (das Urteil kann mit anderen Zufalls-Seeds kippen)."""
    return {p: {h: C.GRENZ_UNTEN <= abs(start_zelle(p, start)["zellen"][str(h)]["z"]) <= C.GRENZ_OBEN for h in horizonte} for p in C.WINDE}


def seed_wdh(p: float, start: str = "0") -> list:
    """Die Zelle der Hauptmessung (Zufalls-Seeds 1001 / 2002) und die 3 Wiederholungen mit anderen Zufalls-Seed-Paaren (Wind 0,55 und 0,6 mit Start 0, Wind 0,6 mit Start im Mittel)."""
    return [start_zelle(p, start)] + [z for z in laden()["seed_wdh"] if z["p"] == p and z["start"] == start]


def karte3_zelle(N: int, p: float) -> dict:
    t = laden()
    return _finde(t["karte19"] + t["karte7_31"], N=N, p=p)


def karte_erst(N: int = 19) -> dict:
    """{Wind: {Episoden: (Urteil MC jeder Besuch, Urteil MC Erstbesuch)}} (Start 0, bis 300 Episoden)."""
    t = laden()
    zellen = [z for z in t["karte19"] + t["karte7_31"] if z["N"] == N]
    out = {}
    for z in zellen:
        out[z["p"]] = {h: (z["zellen"][str(h)]["jeder"]["urteil"], z["zellen"][str(h)]["erst"]["urteil"]) for h in C.HORIZONTE}
    return out


def alle_zellen():
    """Jede Zelle (Wind, Start, Horizont, ...) der Tabelle als flache Liste (Gruppe, Zelle-Kopf, Horizont, Messzeile); für Tests und Zählungen."""
    t = laden()
    for gruppe in ("haupt", "karte19", "karte7_31", "start_a", "start_b", "laenge_a", "laenge_b", "rausch", "rausch3", "besuch", "seed_wdh"):
        for z in t.get(gruppe, []):
            for h, m in z["zellen"].items():
                if "urteil" in m:
                    yield gruppe, z, int(h), m
                else:
                    for variante in ("jeder", "erst"):
                        yield gruppe + ":" + variante, z, int(h), m[variante]


def pruefe_zellen() -> list[str]:
    """Fehlermeldungen: jede Zelle trägt Start, V0, Läufe und Episoden; jedes Urteil stimmt mit der Regel aus den Zahlen überein."""
    import tgm_evaluation as ev
    fehler = []
    for gruppe, z, h, m in alle_zellen():
        for k in ("N", "p", "V0", "laeufe", "episoden"):
            if k not in z:
                fehler.append(f"{gruppe} p={z.get('p')}: Feld {k} fehlt")
        if "start" not in z:
            fehler.append(f"{gruppe} p={z.get('p')}: Feld start fehlt")
        erwartet = ev.verdict_besser(m["d"], m["se_d"], m["rms_td"], m["rms_mc"])
        if erwartet != m["urteil"]:
            fehler.append(f"{gruppe} N={z['N']} p={z['p']} h={h}: Urteil {m['urteil']}, aus den Zahlen {erwartet}")
    return fehler
