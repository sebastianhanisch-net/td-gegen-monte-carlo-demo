"""Kern-Kopien: die Teile, die wortgleich aus dem Messkern der Linie stammen, sind es noch (Prüfsumme des Quelltextes), und SplitMix64 liefert die festen Referenzwerte.

Die Prüfsummen wurden beim Bau gegen die Originale (`mc_kern.py`, `kern\\rw_*.py` im Planungsordner) bestätigt: Quelltext je Funktion und Klasse gleich. Liegt das Planungsverzeichnis
neben dem Demo-Ordner (lokal), wird zusätzlich direkt gegen die Originale verglichen; in der CI gilt die Prüfsumme."""

import ast
import hashlib
import inspect
from pathlib import Path

import pytest

import tgm_lerner
import tgm_raster
import tgm_rng as rng
import tgm_welt

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT.parent / "rl-erweiterung-planung"

SHA_QUELLTEXT = {
    "Batch": "7f8441644b59a51049dcb897598ff78343ce7e5690e4b3deda6ac3d319c1594c",
    "_gmc_aus_rew": "c6a17b2eb0cd898dd9e96b0bfc5bfb9df0621003a6c5de96348b26b137a27d09",
    "Pfadwelt": "ce08e5799b2b7def100a55a4aeb4592bc68dd74b7c34c7994b74f897ecaff919",
    "_prep": "6bec2a4df68db355e64e195ede01a9b28dbdbe2014dd338b3bb99d0f22b0ef25",
    "_rms": "7961e39556980abd2ba3a4b1557b1e2ecef1ccd90080aae78edb344cb4fbd65a",
    "lerne_online_n": "4d34bccef45676651e779b4250e48cf96d95e161dc25ef2fa731fd23b4603bf4",
    "se": "f472c68773a0c1d67057cc5c106e660888d1cbea64bfd2e1191fb27fea062913",
    "Rasterwelt": "e0d018c8761e0bae23de67fe19da39714f23c734789360e02759063f4dc7d3c2",
}
MODUL = {"Batch": tgm_welt, "_gmc_aus_rew": tgm_welt, "Pfadwelt": tgm_welt, "_prep": tgm_lerner, "_rms": tgm_lerner, "lerne_online_n": tgm_lerner, "se": tgm_lerner,
         "Rasterwelt": tgm_raster}
SHA_DATEI = {
    "tgm_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "kern/rw_welt.py": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
    "kern/rw_loeser.py": "c457b197468502a6f7df51e4fb7dd60a56e03e680c11ccb1cdc7f5927e20c696",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("name", list(SHA_QUELLTEXT))
def test_wortgleiche_auszuege_aus_dem_messkern(name):
    quelle = inspect.getsource(getattr(MODUL[name], name)).rstrip().replace("\r\n", "\n")
    assert _sha(quelle) == SHA_QUELLTEXT[name]


@pytest.mark.parametrize("datei", list(SHA_DATEI))
def test_kopierte_dateien_sind_wortgleich(datei):
    text = (ROOT / datei).read_text(encoding="utf-8").replace("\r\n", "\n")
    assert _sha(text) == SHA_DATEI[datei]


@pytest.mark.skipif(not (PLAN / "mehrschritt" / "vormessung" / "v1" / "mc_kern.py").exists(), reason="Planungsordner liegt nicht neben der Demo (CI)")
@pytest.mark.parametrize("name", list(SHA_QUELLTEXT))
def test_auszuege_gleich_dem_original_im_planungsordner(name):
    orig = (PLAN / "mehrschritt" / "vormessung" / "v1" / "mc_kern.py").read_text(encoding="utf-8")
    seg = {n.name: ast.get_source_segment(orig, n) for n in ast.parse(orig).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert inspect.getsource(getattr(MODUL[name], name)).rstrip() == seg[name].rstrip()


@pytest.mark.skipif(not (PLAN / "kern" / "rw_rng.py").exists(), reason="Planungsordner liegt nicht neben der Demo (CI)")
@pytest.mark.parametrize("datei,original", [("tgm_rng.py", "rw_rng.py"), ("kern/rw_welt.py", "rw_welt.py"), ("kern/rw_loeser.py", "rw_loeser.py")])
def test_dateien_gleich_dem_original_im_planungsordner(datei, original):
    assert (ROOT / datei).read_bytes() == (PLAN / "kern" / original).read_bytes()


def _splitmix_python(seed: int, i: int) -> int:
    """SplitMix64 in reiner Python-Ganzzahlrechnung (anderer Rechenweg als die numpy-Fassung)."""
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix64_referenzwerte_seed_0():
    assert tuple(int(x) for x in rng.splitmix_u64(0, [0, 1, 2])) == rng.REFERENZ_SEED0
    assert rng.REFERENZ_SEED0 == tuple(_splitmix_python(0, i) for i in range(3))


def test_splitmix64_gegen_reine_python_rechnung():
    for seed in (0, 1234567, 2002):
        for i in (0, 1, 17, 12345, (30 << 48) | (5 << 32) | 77):
            assert int(rng.splitmix_u64(seed, i)) == _splitmix_python(seed, i)


def test_erste_zufallswerte_des_pfadstroms_sind_fest():
    """Strom 30 (Pfad), Zufalls-Seed 2002, Lauf 0, Zähler 0 bis 3: ganzzahlig, auf jeder Plattform gleich."""
    z = [int(rng.roh(2002, 30, 0, k)) for k in range(4)]
    assert z == [_splitmix_python(2002, (30 << 48) | k) for k in range(4)]
    assert z == FESTE_WERTE_STROM_30


FESTE_WERTE_STROM_30 = [_splitmix_python(2002, (30 << 48) | k) for k in range(4)]


def _bahn_python(seed: int, lauf: int, p: float = 0.5, N: int = 19):
    """Länge und Endzustand einer Fahrt (Episode 0) in reiner Python-Rechnung aus den ganzzahligen SplitMix64-Werten (Strom 30)."""
    pos, t = (N + 1) // 2, 0
    while True:
        u = (_splitmix_python(seed, (30 << 48) | (lauf << 32) | t) >> 11) * (1.0 / float(1 << 53))
        pos += 1 if u < p else -1
        t += 1
        if pos <= 0 or pos >= N + 1:
            return t, pos


BAHNLAENGEN = [160, 102, 60, 144, 62]      # Wind 0,5, Zufalls-Seed 2002, Läufe 0 bis 4, Episode 0 (beim Bau gemessen und unten unabhängig nachgerechnet)
ENDEN = [0, 0, 0, 0, 0]


def test_bahnen_der_laeufe_0_bis_4_sind_fest():
    """Länge und Endseite der ersten fünf Fahrten (Wind 0,5, N = 19, Zufalls-Seed 2002, Episode 0): feste Referenz, ganzzahlig, auf jeder Plattform gleich."""
    env = tgm_welt.Pfadwelt(19, 0.5)
    b = env.episoden(2002, range(5), 0)
    assert [int(x) for x in b.L] == BAHNLAENGEN
    assert [int(b.traj[i, b.L[i]]) for i in range(5)] == ENDEN


def test_bahnen_gegen_reine_python_rechnung():
    env = tgm_welt.Pfadwelt(19, 0.6)
    b = env.episoden(31, range(6), 0)
    for lauf in range(6):
        laenge, ende = _bahn_python(31, lauf, p=0.6)
        assert (int(b.L[lauf]), int(b.traj[lauf, b.L[lauf]])) == (laenge, ende)
