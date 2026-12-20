"""Konstanten: Raster der Messung, Regler-Optionen, Farben, Texte und Voreinstellungen (Stück 1 der Linie „Mehrschritt-Lernen“)."""

# --- Das Vehikel -------------------------------------------------------------------------------------------------------------------------------
N_FAECHER = 19                 # Gang mit 19 Fächern (Sutton/Barto Kap. 7.1): Start in der Mitte (Fach 10), Ziele links (-1) und rechts (+1), gamma = 1
START_FACH = 10

# --- Die Messung (vorgerechnet, `tgm_messung.py`, Ergebnis in `tgm_tabelle.json`) -------------------------------------------------------------------
LAEUFE = 100                   # Läufe je Einstellung (N = 31: 50)
SEED_ABSTIMMEN = 1001          # Zufalls-Seed, auf dem das beste Lernschritt-α je Episodenzahl gewählt wird
SEED_MESSEN = 2002             # Zufalls-Seed, auf dem gemessen wird (getrennt vom Abstimmen)
ALPHAS = (0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0)
HORIZONTE = (3, 10, 30, 100, 300)       # Spalten der Karte: Fehler nach genau E Episoden
HORIZONTE_LANG = (1000, 3000)           # Langzeitzeile
GRENZ_UNTEN, GRENZ_OBEN = 1.5, 3.0   # Grenzfall: |z| zwischen diesen Werten (Urteil kann mit anderen Zufalls-Seeds kippen; in der Karte mit * markiert)
SCHWELLE_Z = 2.0               # Urteil „MC“ oder „TD(0)“ nur bei |z| > 2 (gepaarte Differenz durch ihren Standardfehler), sonst „offen“
BODEN_FEHLER = 0.05            # „Boden“: beide Fehler höchstens so groß und der Standardfehler der Differenz unter BODEN_SE
BODEN_SE = 1e-4

WINDE = (0.5, 0.55, 0.6, 0.65, 0.7, 0.9)
START_OPTIONEN = ("0", "+0.5", "-0.5", "mittel")
START_NAMEN = {
    "0": "alle Werte 0 (Orakel-Start: bei Wind 0,5 schon das Mittel der wahren Werte)",
    "+0.5": "alle Werte +0,5 (daneben)",
    "-0.5": "alle Werte -0,5 (daneben)",
    "mittel": "alle Werte im Mittel der wahren Werte (Orakel)",
}
START_KURZ = {"0": "Start 0", "+0.5": "Start +0,5", "-0.5": "Start -0,5", "mittel": "Start im Mittel der wahren Werte"}
ALPHA_OPTIONEN = ("best", "0.01", "0.03", "0.1", "0.3")
ALPHA_NAMEN = {"best": "bestes für jedes Verfahren (je Episodenzahl)", "0.01": "fest 0,01", "0.03": "fest 0,03", "0.1": "fest 0,1", "0.3": "fest 0,3"}
ALPHA_EINZELLAUF = 0.1         # Lernschritt im Einzellauf (Bild 1), für beide Verfahren
EINZELLAUF_EPISODEN = (1, 3, 10, 30)
SEED_MAX, DEFAULT_SEED = 999999, 2002

MASS = "Horizontfehler: RMS gegen das exakte V* nach genau E Episoden, alle 19 Fächer gleich gewichtet, arithmetisches Mittel über 100 Läufe"
MASS_KURZ = "nach genau E Episoden, alle Fächer gleich gewichtet"

# --- Farben ------------------------------------------------------------------------------------------------------------------------------------
COLOR_TD = "#2F6B65"
COLOR_MC = "#C0622B"
COLOR_WAHR = "#7f7f7f"
COLOR_URTEIL = {"MC": "#E8A36B", "TD(0)": "#7DBFB5", "offen": "#E6E6E6", "Boden": "#BFC9E6"}

# --- Voreinstellungen („Beispiel“: jede nennt Wind, Start und Lernschritt) -----------------------------------------------------------------------
PRESETS = {
    "Fast Würfeln": {"wind": 0.5, "start": "0", "alpha": "best", "seed": DEFAULT_SEED},
    "Die Kreuzung": {"wind": 0.5, "start": "0", "alpha": "0.03", "seed": DEFAULT_SEED},
    "Es kippt": {"wind": 0.6, "start": "0", "alpha": "best", "seed": DEFAULT_SEED},
    "Start daneben": {"wind": 0.55, "start": "-0.5", "alpha": "best", "seed": DEFAULT_SEED},
    "Start im Mittel": {"wind": 0.6, "start": "mittel", "alpha": "best", "seed": DEFAULT_SEED},
    "Fast festgelegt": {"wind": 0.9, "start": "0", "alpha": "best", "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Fast Würfeln": "Wind 0,5 (jeder Ausgang gleich wahrscheinlich), Start 0 (hier schon das Mittel der wahren Werte), bestes Lernschritt-α je Verfahren: TD(0) liegt vorn.",
    "Die Kreuzung": "Wind 0,5, Start 0, beide Verfahren mit demselben kleinen Lernschritt 0,03: Monte Carlo liegt am Anfang vorn, später TD(0); die Fehlerkurven kreuzen sich.",
    "Es kippt": "Wind 0,6, Start 0 (liegt hier daneben), bestes Lernschritt-α je Verfahren: Monte Carlo liegt bis 100 Episoden klar vorn, nach 300 Episoden knapp, nach 1000 Episoden TD(0); die Zellen nach 300 und 1000 Episoden hängen vom Zufalls-Seed ab.",
    "Start daneben": "Wind 0,55, alle Startwerte -0,5 (weit von der Wahrheit), bestes Lernschritt-α je Verfahren: Monte Carlo baut den falschen Start schneller ab und liegt nach 3 bis 300 Episoden vorn.",
    "Start im Mittel": "Wind 0,6, Start im Mittel der wahren Werte (Orakel), bestes Lernschritt-α je Verfahren: nach 3 Episoden liegt Monte Carlo höchstens knapp vorn (Unterschied 0,015 bei Fehlern um 0,33), ab 10 Episoden TD(0).",
    "Fast festgelegt": "Wind 0,9 (fast immer rechts), Start 0, bestes Lernschritt-α je Verfahren: Monte Carlo liegt nach 3 bis 1000 Episoden vorn, aber nur um rund 5 % des Fehlers: die Fächer 1 bis 9, die der Roboter kaum betritt, behalten ihren Startwert.",
}
