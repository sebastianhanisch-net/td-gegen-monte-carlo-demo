"""Kontrolle auf dem Lagerroboter-Raster (Fachteil): feste eps-weiche Politik, V* der festen Politik aus dem linearen System des Kerns
(`kern/rw_loeser.py`, nie aus Stichproben), fester Strom 31 und 32 für Aktion und Rutschen.

Die Klasse `Rasterwelt` ist ein wortgleicher Auszug aus `mc_kern.py`; `kern/rw_welt.py` und `kern/rw_loeser.py` sind wortgleiche Kopien der Kern-Dateien
(Prüfsummen in `tests/test_kern_kopien.py`). Sie kommen nur in der Messung (`tgm_messung.py teil raster_ziel`) und in den Tests vor, nicht in der App: das Modul wird dort nicht importiert."""

import importlib
import os
import sys

import numpy as np

import tgm_rng as rng

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kern"))
sys.modules.setdefault("rw_rng", rng)          # die Kern-Dateien importieren `rw_rng`; hier ist das dieselbe Datei wie `tgm_rng.py`
_loeser = importlib.import_module("rw_loeser")          # per importlib: die Kern-Dateien liegen in kern/ und sind keine Pakete der Demo
_welt = importlib.import_module("rw_welt")
besuche, wert_stationaer = _loeser.besuche, _loeser.wert_stationaer
Belohnung, kuerzeste_politik, neue_welt, rutsch_richtung = _welt.Belohnung, _welt.kuerzeste_politik, _welt.neue_welt, _welt.rutsch_richtung

from tgm_welt import TMAX, Batch, _gmc_aus_rew  # noqa: E402

STROM_AKTION = 31
STROM_RUTSCH = 32


class Rasterwelt:
    """Lagerroboter, feste Politik: eps-weiche kürzeste Politik; Belohnung nur Ziel (ziel) bei gamma, Schrittbelohnung `schritt`."""

    def __init__(self, zeilen: int = 8, seed: int = 0, p: float = 0.0, eps: float = 0.3, gamma: float = 0.99, ziel: float = 10.0, schritt: float = 0.0,
                 anteil: float = 0.22):
        self.welt = neue_welt(zeilen, seed=seed, p=p, anteil=anteil)
        w = self.welt
        self.bel = Belohnung(schritt=schritt, ziel=ziel, gamma=gamma)
        self.gamma = gamma
        pi0 = kuerzeste_politik(w)
        pm = np.full((w.n, 4), eps / 4)
        pm[np.arange(w.n), pi0] += 1.0 - eps
        self.pm = pm
        self.cum = np.cumsum(pm, axis=1)
        self.Sd = w.n
        self.term = w.endzustand.copy()
        self.start = w.start
        self.Rtab = self.bel.tabelle(w)
        self.Vstar = wert_stationaer(w, self.bel, pm)
        self.Vstar[self.term] = 0.0
        mu = besuche(w, pm, T=3000)
        mu = np.where(self.term, 0.0, mu)
        self.gew = mu / mu.sum()
        self.erw_laenge = float(mu.sum())
        self.name = f"Raster {zeilen}x{zeilen} seed={seed} p={p} eps={eps} gamma={gamma}"

    def episoden(self, seed: int, laeufe, ep: int) -> Batch:
        w = self.welt
        laeufe = np.asarray(laeufe, dtype=np.int64)
        R = len(laeufe)
        s = np.full(R, self.start, dtype=np.int64)
        tr, rw = [s.copy()], []
        for t in range(TMAX):
            z = ep * TMAX + t
            u = rng.uniform(seed, STROM_AKTION, laeufe, z)
            a = (u[:, None] >= self.cum[s, :3]).sum(axis=1)
            u2 = rng.uniform(seed, STROM_RUTSCH, laeufe, z)
            d = rutsch_richtung(a, u2, w.p, w.rutschen)
            rw.append(self.Rtab[s, d])
            s = w.bewegung[s, d]
            tr.append(s.copy())
            if self.term[s].all():
                break
        else:
            raise RuntimeError("Episode länger als TMAX")
        traj = np.stack(tr, axis=1)
        rew = np.stack(rw, axis=1)
        L = self.term[traj].argmax(axis=1)
        Lmax = int(L.max())
        return Batch(traj[:, :Lmax + 1], L, rew[:, :Lmax], _gmc_aus_rew(rew[:, :Lmax], self.gamma))
