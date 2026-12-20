"""Die Lerner der Demo: Online-n-Schritt-TD (n = 1 ist TD(0), n = UNENDLICH ist Monte Carlo mit jedem Besuch), Monte Carlo mit Erstbesuch,
feste Bahnen (für das Orakel von Hand) und der Pfad mit Belohnungsrauschen (nur in der Messung).

`_prep`, `_rms`, `lerne_online_n` und `se` sind wortgleiche Auszüge aus dem Messkern der Linie (`mc_kern.py`); `lerne_mc`, `FesteBahnen` und
`RauschPfad` stammen aus der Messbibliothek von Stück 1 (`stueck1_lib.py`) und sind nur um das Namenskürzel `K.` gekürzt. Prüfsummen und
bitgleiche Gegenproben: `tests/test_kern_kopien.py`.

Zähleinheit: je besuchtem Zustand (Zeitschritt tau = 0..L-1 einer Episode) eine Aktualisierung, bei TD(0) und MC mit jedem Besuch also gleich viele.
Fehlermaß: RMS = sqrt(sum_s gew[s] (V[s] - V*[s])^2); auf dem Pfad ist das Gewicht gleich je Fach (1/N), auf dem Raster die Besuchsverteilung.
"""

import numpy as np

import tgm_rng as rng
from tgm_welt import STROM_PFAD, TMAX, UNENDLICH, Batch, Pfadwelt, _gmc_aus_rew  # noqa: F401  (Namen für Aufrufer)

STROM_RAUSCH = 33


def _prep(b: Batch):
    order = np.argsort(-b.L, kind="stable")
    Ls = b.L[order]
    Lmax = int(Ls[0])
    ks = (Ls[None, :] > np.arange(Lmax)[:, None]).sum(axis=1)
    return order, Ls, b.traj[order], b.Gmc[order], b.rew[order], ks, Lmax


def _rms(env, V3):
    d = V3 - env.Vstar
    return np.sqrt(np.einsum("crs,s->cr", d * d, env.gew))


def lerne_online_n(env, seed: int, R: int, E: int, n, alpha, snap=(), V0=0.0, lauf0=0):
    """Online-n-Schritt-TD (Sutton/Barto Kap. 7, in-place: V wird sofort geändert, das Ziel liest das aktuelle V). n = UNENDLICH ist MC (every-visit).
    Rückgabe err (E, C, R) nach jeder Episode, Schnappschüsse {ep: V (C,R,Sd)}, V am Ende."""
    n = np.asarray(n, dtype=np.int64)
    alpha = np.asarray(alpha, dtype=float)
    C, Sd, gamma = len(n), env.Sd, env.gamma
    V3 = np.zeros((C, R, Sd)) + np.asarray(V0, dtype=float)
    V3[:, :, env.term] = 0.0
    base = ((np.arange(C)[:, None] * R + np.arange(R)[None, :]) * Sd)
    rk = np.arange(R)
    err = np.zeros((E, C, R))
    snaps = {}
    laeufe = lauf0 + np.arange(R)
    for ep in range(E):
        b = env.episoden(seed, laeufe, ep)
        order, Ls, traj, Gmc, rew, ks, Lmax = _prep(b)
        Vs = V3[:, order, :].copy()
        Vf = Vs.reshape(-1)
        for tau in range(Lmax):
            k = int(ks[tau])
            m = np.minimum(n[:, None], (Ls[:k] - tau)[None, :])
            p = tau + m
            St = traj[:k, tau]
            Sp = traj[rk[:k][None, :], p]
            bs = base[:, :k]
            Gp = Gmc[rk[:k][None, :], p]
            if gamma == 1.0:
                G = Gmc[:k, tau][None, :] - Gp + Vf[bs + Sp]
            else:
                gm = gamma ** m
                G = Gmc[:k, tau][None, :] - gm * Gp + gm * Vf[bs + Sp]
            idx = bs + St[None, :]
            Vf[idx] += alpha[:, None] * (G - Vf[idx])
        V3[:, order, :] = Vs
        err[ep] = _rms(env, V3)
        if (ep + 1) in snap:
            snaps[ep + 1] = V3.copy()
    return err, snaps, V3


def se(x, axis=-1):
    """Standardfehler des Mittels."""
    x = np.asarray(x, dtype=float)
    return x.std(axis=axis, ddof=1) / np.sqrt(x.shape[axis])


class FesteBahnen:
    """Env mit vorgegebenen Pfaden (Orakel): bahnen = Liste von Positionsfolgen [s0, s1, ..., sL] (sL Endzustand), rend = Endbelohnung je Bahn.
    In Episode ep bekommt Lauf r die Bahn index_je_episode(r, ep) (Standard: Bahn r in jeder Episode)."""

    def __init__(self, welt: Pfadwelt, bahnen, rend, index_je_episode=None):
        self.w = welt
        self.Sd, self.gamma, self.term, self.Vstar, self.gew = welt.Sd, welt.gamma, welt.term, welt.Vstar, welt.gew
        self.bahnen = [list(b) for b in bahnen]
        self.rend = list(rend)
        self.idx = index_je_episode or (lambda r, ep: r)

    def episoden(self, seed, laeufe, ep):
        laeufe = np.asarray(laeufe, dtype=np.int64)
        R = len(laeufe)
        bi = [self.idx(int(r), ep) for r in laeufe]
        L = np.array([len(self.bahnen[b]) - 1 for b in bi])
        Lmax = int(L.max())
        traj = np.empty((R, Lmax + 1), dtype=np.int64)
        rew = np.zeros((R, Lmax))
        for i, b in enumerate(bi):
            pos = self.bahnen[b]
            traj[i, :len(pos)] = pos
            traj[i, len(pos):] = pos[-1]
            rew[i, L[i] - 1] = self.rend[b]
        Gmc = _gmc_aus_rew(rew, self.gamma)
        return Batch(traj, L, rew, Gmc)


class RauschPfad(Pfadwelt):
    """Zufallspfad mit mittelwertfreiem Belohnungsrauschen je Schritt (+sigma oder -sigma, je 1/2, Strom 33): V* bleibt gleich, die Rückgabe rauscht stärker."""

    def __init__(self, *a, sigma: float = 0.0, **kw):
        super().__init__(*a, **kw)
        self.sigma = sigma
        self.name += f" sigma={sigma}"

    def episoden(self, seed, laeufe, ep):
        b = super().episoden(seed, laeufe, ep)
        if self.sigma == 0.0:
            return b
        laeufe = np.asarray(laeufe, dtype=np.int64)
        Lmax = b.rew.shape[1]
        t = np.arange(Lmax)
        u = rng.uniform(seed, STROM_RAUSCH, laeufe[:, None], (ep * TMAX + t)[None, :])
        z = np.where(u < 0.5, -self.sigma, self.sigma)
        z = np.where(t[None, :] < b.L[:, None], z, 0.0)
        rew = b.rew + z
        return Batch(b.traj, b.L, rew, _gmc_aus_rew(rew, self.gamma))


def lerne_mc(env, seed, R, E, alpha, erstbesuch=False, V0=0.0, lauf0=0, snap=()):
    """Konstantes-alpha-Monte-Carlo; erstbesuch=False: jeder Besuch (every-visit, wie lerne_online_n mit n = UNENDLICH), True: nur der erste Besuch eines Zustands je Episode.
    Rückgabe err (E, C, R), Zahl der Aktualisierungen je Episode (E, R), Schnappschüsse, V."""
    alpha = np.asarray(alpha, dtype=float)
    C, Sd = len(alpha), env.Sd
    V3 = np.zeros((C, R, Sd)) + np.asarray(V0, dtype=float)
    V3[:, :, env.term] = 0.0
    base = ((np.arange(C)[:, None] * R + np.arange(R)[None, :]) * Sd)
    err = np.zeros((E, C, R))
    nup = np.zeros((E, R))
    snaps = {}
    laeufe = lauf0 + np.arange(R)
    for ep in range(E):
        b = env.episoden(seed, laeufe, ep)
        order, Ls, traj, Gmc, rew, ks, Lmax = _prep(b)
        Vs = V3[:, order, :].copy()
        Vf = Vs.reshape(-1)
        gesehen = np.zeros((R, Sd), dtype=bool)
        n_up = np.zeros(R)
        for tau in range(Lmax):
            k = int(ks[tau])
            St = traj[:k, tau]
            if erstbesuch:
                neu = ~gesehen[np.arange(k), St]
                gesehen[np.arange(k), St] = True
            else:
                neu = np.ones(k, dtype=bool)
            n_up[:k] += neu
            bs = base[:, :k]
            idx = bs + St[None, :]
            Vf[idx] += alpha[:, None] * (Gmc[:k, tau][None, :] - Vf[idx]) * neu[None, :]
        V3[:, order, :] = Vs
        nu = np.zeros(R)
        nu[order] = n_up
        nup[ep] = nu
        err[ep] = _rms(env, V3)
        if (ep + 1) in snap:
            snaps[ep + 1] = V3.copy()
    return err, nup, snaps, V3
