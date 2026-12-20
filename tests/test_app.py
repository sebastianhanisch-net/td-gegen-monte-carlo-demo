"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Schnellstart-Knopf, fährt jeden Wind,
jeden Start und jeden Lernschritt durch und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId`: mehrere `st.plotly_chart` ohne eindeutiges `key=`)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import tgm_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))     # unter Last (parallele Läufe) reichen 180 s nicht immer


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception_and_shows_every_image():
    at = _fresh_app()
    assert len(at.get("plotly_chart")) == 4            # Ein Lauf, Kurven, Karte, Zerlegung
    assert [s.value for s in at.subheader][:3] and any("Karte" in s.value for s in at.subheader)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_click_does_not_raise(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, (name, [str(e) for e in at.exception])


def test_every_wind_start_and_alpha_does_not_raise():
    at = _fresh_app()
    for p in C.WINDE:
        for s in C.START_OPTIONEN:
            at.sidebar.select_slider(key="wind_wahl").set_value(p)
            at.sidebar.selectbox(key="start_wahl").set_value(s)
            at.run(timeout=TIMEOUT)
            assert not at.exception, (p, s, [str(e) for e in at.exception])
    for a in C.ALPHA_OPTIONEN:
        at.sidebar.selectbox(key="alpha_wahl").set_value(a)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (a, [str(e) for e in at.exception])


def test_seed_extremes_do_not_raise():
    at = _fresh_app()
    for v in (0, C.SEED_MAX):
        at.sidebar.number_input(key="seed_input").set_value(v)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (v, [str(e) for e in at.exception])


def test_the_new_seed_button_does_not_raise():
    at = _fresh_app()
    knopf = next(b for b in at.sidebar.button if "Neuer Zufalls-Seed" in b.label)
    knopf.click().run(timeout=TIMEOUT)
    assert not at.exception
