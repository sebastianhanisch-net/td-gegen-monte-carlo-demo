"""Der Zufallspfad (Gang mit 19 Fächern) der Linie A: Zustände 1..N, Start in der Mitte, Endzustände 0 (links, -1) und N + 1 (rechts, +1).

Die Klassen `Batch` und `Pfadwelt` und die Hilfsfunktion `_gmc_aus_rew` sind wortgleiche Auszüge aus dem Messkern der Linie (`mc_kern.py`, Stück 1 bis 4);
`tests/test_kern_kopien.py` vergleicht ihren Quelltext mit festen Prüfsummen. Dazu kommt `vstar_spielerruin`, die geschlossene Formel für V*
(reine Arithmetik, auf jeder Plattform gleich), die die App statt des linearen Systems benutzt.

Zufall nur SplitMix64 (`tgm_rng.py`). Die Pfade hängen nicht von den gelernten Werten ab (feste Politik); sie werden aus (Zufalls-Seed, Strom, Lauf,
Zähler = Episode * TMAX + Schritt) gezogen. Alle Verfahren sehen je Lauf und Episode dieselben Bahnen (gepaart).
"""

import numpy as np

import tgm_rng as rng

STROM_PFAD = 30
STROM_AKTION = 31
STROM_RUTSCH = 32
TMAX = 1 << 13
UNENDLICH = 1 << 40            # n = unendlich (Monte Carlo)


class Batch:
    """Daten einer Episode für R Läufe: traj (R, Lmax+1), L (R,), rew (R, Lmax), Gmc (R, Lmax+1) (abgezinste Restsumme, Gmc[L] = 0)."""

    def __init__(self, traj, L, rew, Gmc):
        self.traj, self.L, self.rew, self.Gmc = traj, L, rew, Gmc


def _gmc_aus_rew(rew, gamma):
    R, Lmax = rew.shape
    G = np.zeros((R, Lmax + 1))
    for t in range(Lmax - 1, -1, -1):
        G[:, t] = rew[:, t] + gamma * G[:, t + 1]
    return G



class Pfadwelt:
    """Zufallspfad: Zustände 1..N, Start `start`, Endzustände 0 und N+1. p_rechts = Wahrscheinlichkeit des Schritts nach rechts."""

    def __init__(self, N: int = 19, p_rechts: float = 0.5, r_links: float = -1.0, r_rechts: float = 1.0, gamma: float = 1.0, start=None,
                 besuchsgewicht: bool = False):
        self.N, self.Sd, self.p, self.gamma = N, N + 2, p_rechts, gamma
        self.r_links, self.r_rechts = r_links, r_rechts
        self.start = (N + 1) // 2 if start is None else start
        self.term = np.zeros(self.Sd, bool)
        self.term[0] = self.term[N + 1] = True
        P = np.zeros((N, N))
        r = np.zeros(N)
        for i in range(N):                       # Zustand s = i + 1
            if i + 1 < N:
                P[i, i + 1] += p_rechts
            else:
                r[i] += p_rechts * r_rechts
            if i - 1 >= 0:
                P[i, i - 1] += 1 - p_rechts
            else:
                r[i] += (1 - p_rechts) * r_links
        self.Vstar = np.zeros(self.Sd)
        self.Vstar[1:N + 1] = np.linalg.solve(np.eye(N) - gamma * P, r)
        self.gew = np.zeros(self.Sd)
        self.gew[1:N + 1] = 1.0 / N
        if besuchsgewicht:       # Gewicht = erwartete Besuche ab dem Start (exakt, Fundamentalmatrix), statt gleich je Zustand
            e0 = np.zeros(N)
            e0[self.start - 1] = 1.0
            v = np.linalg.solve((np.eye(N) - P).T, e0)
            self.gew[1:N + 1] = v / v.sum()
        self.name = f"Pfad N={N} p_rechts={p_rechts} gamma={gamma}" + (" (Besuchsgewicht)" if besuchsgewicht else "")

    def episoden(self, seed: int, laeufe, ep: int) -> Batch:
        laeufe = np.asarray(laeufe, dtype=np.int64)
        R, N = len(laeufe), self.N
        B = 1024
        while True:
            z = ep * TMAX + np.arange(B)
            u = rng.uniform(seed, STROM_PFAD, laeufe[:, None], z[None, :])
            pos = self.start + np.cumsum(np.where(u < self.p, 1, -1), axis=1)
            hit = (pos <= 0) | (pos >= N + 1)
            if hit.any(axis=1).all():
                break
            B *= 2
            if B > TMAX:
                raise RuntimeError("Episode länger als TMAX")
        first = hit.argmax(axis=1)
        L = first + 1
        Lmax = int(L.max())
        ar = np.arange(R)
        traj = np.empty((R, Lmax + 1), dtype=np.int64)
        traj[:, 0] = self.start
        traj[:, 1:] = pos[:, :Lmax]
        endwert = pos[ar, first]
        t = np.arange(Lmax + 1)[None, :]
        traj = np.where(t > L[:, None], endwert[:, None], traj)
        rend = np.where(endwert == 0, self.r_links, self.r_rechts)
        rew = np.zeros((R, Lmax))
        rew[ar, L - 1] = rend
        expo = np.maximum(L[:, None] - 1 - t, 0)
        Gmc = np.where(t < L[:, None], rend[:, None] * (self.gamma ** expo), 0.0)
        return Batch(traj, L, rew, Gmc)


def vstar_spielerruin(N: int, p_rechts: float) -> np.ndarray:
    """Wahre Werte V*(1..N) des Zufallspfads (Ziele -1 links und +1 rechts, gamma = 1) nach der Spielerruin-Formel, ohne lineares System.

    P(rechts) = s / (N + 1) bei p = 0,5, sonst (1 - q^s) / (1 - q^(N+1)) mit q = (1 - p) / p; V* = 2 P - 1. Nur Produkte, Summen und
    ganzzahlige Potenzen: auf jeder Plattform dieselben Bits."""
    s = np.arange(1, N + 1)
    if abs(p_rechts - 0.5) < 1e-12:
        P = s / (N + 1)
    else:
        q = (1 - p_rechts) / p_rechts
        P = (1 - q ** s) / (1 - q ** (N + 1))
    return 2 * P - 1
