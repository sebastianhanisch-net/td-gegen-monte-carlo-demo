"""Voreinstellungen: Vollständigkeit, gültige Werte, jede nennt Wind, Start und Lernschritt, und der Standard ist das erste Preset."""

import tgm_constants as C
import tgm_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_options():
    for name, preset in C.PRESETS.items():
        assert preset["wind"] in C.WINDE, name
        assert preset["start"] in C.START_OPTIONEN, name
        assert preset["alpha"] in C.ALPHA_OPTIONEN, name
        assert 0 <= preset["seed"] <= C.SEED_MAX, name


def test_every_preset_help_names_wind_start_and_the_learning_step():
    """Jede Zahl nennt ihren Start: die Hilfetexte nennen Wind, Start und Lernschritt (fest oder bestes α)."""
    for name, text in C.PRESET_HELP.items():
        assert "Wind" in text and "Start" in text, name
        assert "α" in text or "Lernschritt" in text, name


def test_default_settings_equal_the_first_preset():
    erstes = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert P.SETTING_SPECS[state_key].default == erstes[key]


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_options_match_the_constants():
    assert P.SETTING_SPECS["wind_wahl"].options == C.WINDE
    assert P.SETTING_SPECS["start_wahl"].options == C.START_OPTIONEN
    assert P.SETTING_SPECS["alpha_wahl"].options == C.ALPHA_OPTIONEN
    assert set(C.START_NAMEN) == set(C.START_OPTIONEN) == set(C.START_KURZ) and set(C.ALPHA_NAMEN) == set(C.ALPHA_OPTIONEN)


def test_fixed_alphas_are_in_the_alpha_grid():
    for a in C.ALPHA_OPTIONEN:
        assert a == "best" or float(a) in C.ALPHAS
