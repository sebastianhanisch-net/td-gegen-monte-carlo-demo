"""Texte (DEMO-PLAYBOOK §11): echte Umlaute, „Zufalls-Seed“, keine Mutationszahlen, keine erfundenen Platzhalter; Maß und Start stehen bei den Zahlen."""

import re
from pathlib import Path

import pytest

import tgm_constants as C

ROOT = Path(__file__).resolve().parent.parent
TEXTDATEIEN = ["app.py", "README.md", "tgm_constants.py", "tgm_evaluation.py", "tgm_presets.py", "tgm_visualization.py", "tgm_tabelle.py", "tgm_messung.py"]
VERBOTEN = [r"\bZufallsseed\b", r"\brandom seed\b", r"TODO", r"\bTBD\b", r"lorem"]


def _text(name):
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("datei", TEXTDATEIEN)
def test_keine_ersatzschreibung_fuer_umlaute(datei):
    text = _text(datei)
    for wort in ("fuer ", "ueber ", "Faecher", "waehlen", "Loesung", "koennen", "muessen"):
        assert wort not in text, (datei, wort)


@pytest.mark.parametrize("datei", TEXTDATEIEN)
def test_keine_verbotenen_woerter(datei):
    text = _text(datei)
    for muster in VERBOTEN:
        assert not re.search(muster, text, re.I), (datei, muster)
    assert "Mutationstest" not in text and "Mutationsrate" not in text


def test_zufalls_seed_wird_geschrieben_wie_vorgesehen():
    text = _text("app.py") + _text("README.md")
    assert "Zufalls-Seed" in text
    assert not re.search(r"(?<!Zufalls-)\bSeeds?\b", re.sub(r"`[^`]*`", "", text)), "Seed steht nur als „Zufalls-Seed“"


def test_die_app_nennt_masz_und_start_bei_den_zahlen():
    app = _text("app.py")
    assert "START_KURZ" in app and "gleich gewichtet" in app
    assert "genau E Episoden" in C.MASS_KURZ and "gleich gewichtet" in C.MASS_KURZ
    assert "Mittel über" in app and "Läufe" in app


def test_readme_und_app_teilen_die_fusszeile_als_letzten_absatz():
    app = _text("app.py")
    readme = _text("README.md")
    letzter = readme.rstrip().split("\n\n")[-1]
    assert "sebastianhanisch.net" in letzter
    assert "https://sebastianhanisch.net/demos.html" in app and "https://sebastianhanisch.net/ueber-mich.html" in app


def test_readme_hat_live_link_direkt_nach_der_ueberschrift():
    zeilen = _text("README.md").split("\n")
    assert zeilen[0].startswith("# TD gegen Monte Carlo")
    assert zeilen[2].startswith("**[→ Demo live ausprobieren](https://sebastianhanisch-td-gegen-monte-carlo-demo.streamlit.app/)**")


def test_readme_kopf_hat_github_link_und_nennt_die_geschwister_der_reihe():
    kopf = "\n".join(_text("README.md").split("\n")[:12])
    assert "[GitHub](https://github.com/sebastianhanisch-net/td-gegen-monte-carlo-demo)" in kopf
    assert "Reihe „Mehrschritt-Lernen“" in kopf
    for repo in ("n-schritt-td-demo", "lambda-rueckgabe-demo", "sarsa-lambda-demo", "gae-demo", "mehrschritt-verfahrenswahl-demo"):
        assert f"](https://github.com/sebastianhanisch-net/{repo})" in kopf, repo


def test_keine_verweise_auf_unveroeffentlichte_planungsdateien():
    for datei in ("app.py", "README.md", "tgm_constants.py", "tgm_evaluation.py", "tgm_presets.py", "tgm_visualization.py", "tgm_tabelle.py", "tgm_messung.py"):
        text = _text(datei)
        for muster in (r"rl-erweiterung", r"AUSSAGEN-\d", r"BEGRIFFE", r"PLAN-\d", r"BAU-\d", r"entfallen", r"gegenüber dem Plan", r"\bder Plan\b", r"\bPlan:"):
            assert not re.search(muster, text), (datei, muster)


def test_readme_nennt_die_pflichtabschnitte():
    readme = _text("README.md")
    for titel in ("## Kernfrage", "## Modell", "## Methodik", "## Befunde (gemessen, keine Behauptungen)", "## Ehrliche Grenzen", "## Abweichungen und Hinweise zur Messung",
                  "## Tests", "## Dateistruktur", "## Bewusst nicht umgesetzt", "## Lokal ausführen"):
        assert titel in readme, titel
