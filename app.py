"""TD gegen Monte Carlo – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Vorhersage (kein Steuern) auf dem Gang mit 19 Fächern: Wer lernt einen Wert schneller zu schätzen, TD(0) (Schritt für Schritt) oder Monte Carlo (erst am Ende
der Fahrt)? Alles Vorgerechnete steht in `tgm_tabelle.json` (Neuberechnung: `tgm_messung.py`), live läuft nur der Einzellauf.

Lauffähig mit: streamlit run app.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import streamlit as st  # noqa: E402

import tgm_constants as C  # noqa: E402
import tgm_evaluation as ev  # noqa: E402
import tgm_tabelle as T  # noqa: E402
from tgm_evaluation import komma  # noqa: E402
from tgm_layout import dunkles_design, kopf_css  # noqa: E402
from tgm_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params  # noqa: E402
from tgm_visualization import figur_einzellauf, figur_karte, figur_kurven, figur_zerlegung  # noqa: E402

st.set_page_config(page_title="TD gegen Monte Carlo – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _einzellauf(wind, start, seed):
    return ev.einzellauf(wind, start, seed)


def _f(x, stellen=4):
    return komma(x, stellen)


def _zelle_text(m):
    return f"{m['urteil']} ({_f(m['d'])} ± {_f(m['se_d'])})"


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in tgm_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚶 TD gegen Monte Carlo")
st.markdown(
    """
Ein Roboter geht in einem **Gang mit 19 Fächern** immer ein Fach nach links oder rechts, bis er an einem Ende ankommt (links: Ergebnis -1, rechts: +1). **Vorhersage** heißt hier:
Der Lerner soll für jedes Fach den **Wert** schätzen, also den erwarteten Ausgang von dort aus. Dafür gibt es zwei Wege. **TD(0)** lernt nach jedem einzelnen Schritt aus dem nächsten Fach.
**Monte Carlo (MC)** wartet das Ende der Fahrt ab (eine **Episode**) und lernt aus dem tatsächlichen Ausgang. Die Frage dieser Demo: Wer ist **nach genau E Episoden** näher an den wahren Werten?

**Ergebnis in einem Satz:** Bei schiefem **Wind** (ab 0,55) und einem **Startwert**, der die wahren Werte verfehlt, liegt Monte Carlo anfangs vorn; TD(0) liegt später vorn (Wind 0,55: ab 30 Episoden; Wind 0,6: nach 1000 Episoden, und
nach 300 Episoden hängt es vom Zufalls-Seed ab) oder im gemessenen Fenster nie (Wind ab 0,65). Bei Wind 0,5 liegt TD(0) schon ab 3 Episoden vorn, obwohl der Startwert danebenliegt; dort führt Monte Carlo nie. Bei Wind 0,9 ist der Vorsprung von
Monte Carlo klein (rund 5 % des Fehlers). Alle Angaben gelten für Start 0 (wenn nichts anderes steht) und für den **Fehler nach genau E Episoden**, nicht für ein anderes Maß. Wind, Startwert und das Maß stehen bei jeder Zahl dabei; der Fehler des Startwerts steht in der Seitenleiste.
Weiter unten: **Ein Lauf**, **Die Kurven**, **Wer ist vorn?** (die Karte), **Warum?**, **Wo die Annahmen enden** und die Fachteile in den Expandern.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/td-gegen-monte-carlo-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Roboter geht in einem Gang aus Fächern nach links oder rechts. An einem Ende wartet ein Verlust, am anderen ein Gewinn. Er soll für jedes Fach lernen, wie die Fahrt von dort aus im Schnitt ausgeht.

Es gibt zwei Wege. Beim ersten wartet er, bis die Fahrt zu Ende ist, und passt dann alle besuchten Fächer an den wirklichen Ausgang an (Monte Carlo). Beim zweiten lernt er nach jedem Schritt aus der Schätzung des nächsten Fachs (TD).

Welcher Weg schneller zu guten Werten führt, hängt vom Wind und vom Startwert ab: In der Hauptkarte der Demo (Startwert 0) liegt bei ausgeglichenem Wind TD vorn, bei schiefem Wind und falschem Start liegt zuerst Monte Carlo vorn. Die Zahlen stehen in den Bildern und im Fachteil dieser Demo.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/td-gegen-monte-carlo-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert TD gegen Monte Carlo", expanded=True):
    st.markdown(
        """
1. **Startwert:** Vor der ersten Fahrt bekommt jedes Fach denselben Wert (hier meist 0). In der Praxis kennt man die Wahrheit nicht; die Auswahl „Start“ in der Seitenleiste zeigt, wie sich ein falscher Start auswirkt.
2. **Lernschritt α:** Wie stark ein neuer Wert den alten ersetzt. Der Lernschritt bleibt über alle Episoden konstant. Bei der Auswahl „bestes“ bekommt jedes Verfahren seinen eigenen, besten Lernschritt (z. B. bei Wind 0,5 nach 10 Episoden 0,7 für TD(0) und 0,03 für Monte Carlo); im Bild „Ein Lauf“ und bei „fest“ benutzen beide denselben.
3. **TD(0)** ändert nach jedem Schritt den Wert des gerade verlassenen Fachs: *neuer Wert = alter Wert + α · (Belohnung + Wert des nächsten Fachs − alter Wert)*. Die Nachricht vom Ziel wandert dadurch von Fach zu Fach nach innen.
4. **Monte Carlo** wartet bis zum Ende der Fahrt und ändert dann den Wert jedes besuchten Fachs: *neuer Wert = alter Wert + α · (tatsächlicher Ausgang − alter Wert)*. Die Nachricht vom Ziel kommt sofort bei allen besuchten Fächern an, aber sie rauscht mit dem Zufall der Fahrt.
5. **Fehlermaß:** der durchschnittliche Abstand (RMS) der geschätzten zu den wahren Werten über alle 19 Fächer, alle gleich gewichtet, nach genau E Episoden; je 100 Läufe gemittelt.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Der Gang**")
    wind = st.select_slider("Wind p (Wahrscheinlichkeit, nach rechts zu gehen)", options=C.WINDE, key="wind_wahl", format_func=komma,
                            help="Bei 0,5 ist jeder Ausgang gleich wahrscheinlich, bei 0,9 geht der Roboter fast immer nach rechts. Der Wind legt die wahren Werte fest.")
    start = st.selectbox("Start (Anfangswert aller Fächer)", options=C.START_OPTIONEN, key="start_wahl", format_func=C.START_NAMEN.get,
                         help="Womit der Lerner beginnt, bevor er etwas gesehen hat. „Orakel“ heißt: der Wert ist dem Lerner nur durch die Wahrheit bekannt, in der Praxis nicht.")
    V0 = ev.start_wert(start, C.N_FAECHER, wind)
    st.caption(
        f"Streuung des Ausgangs, Mittel über alle Fächer: **{_f(ev.streuung_ausgang(C.N_FAECHER, wind), 3)}** (am Start: {_f(ev.streuung_start(C.N_FAECHER, wind), 3)}). "
        f"Abstand des Startwerts zum Mittel der wahren Werte: **{_f(ev.anfangsabstand(C.N_FAECHER, wind, V0))}**. "
        f"Fehler des Startwerts (RMS gegen alle wahren Werte): {_f(ev.rms_start(C.N_FAECHER, wind, V0))}; bei Start im Mittel bleibt die Streuung der wahren Werte: "
        f"{_f(ev.rms_start(C.N_FAECHER, wind, ev.gleichmittel_vstar(C.N_FAECHER, wind)))}."
    )
    st.markdown("**Lernschritt**")
    alpha = st.selectbox("Lernschritt α (nur für „Die Kurven“)", options=C.ALPHA_OPTIONEN, key="alpha_wahl", format_func=C.ALPHA_NAMEN.get,
                         help="„Bestes“: für jede Episodenzahl wird das beste α je Verfahren gewählt (abgestimmt auf einem Zufalls-Seed, gemessen auf einem anderen). Fest: beide Verfahren mit demselben α.")
    st.markdown("**Zufall des Einzellaufs**")
    seed = st.number_input("Zufalls-Seed des Einzellaufs", 0, C.SEED_MAX, key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"wind_wahl": wind, "start_wahl": start, "alpha_wahl": alpha, "seed_input": int(seed)})

zelle = T.start_zelle(wind, start)
ur = T.urteile(wind, start)
m100 = zelle["zellen"]["100"]

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("Fehler TD(0) nach 100 Episoden", _f(m100["rms_td"]), delta=f"± {_f(m100['se_td'])} (Standardfehler)", delta_color="off")
m2.metric("Fehler Monte Carlo nach 100 Episoden", _f(m100["rms_mc"]), delta=f"± {_f(m100['se_mc'])} (Standardfehler)", delta_color="off")
m3.metric("Unterschied Monte Carlo minus TD(0)", f"{m100['d']:+.4f}".replace(".", ","), delta=f"z = {komma(m100['z'], 1)}", delta_color="off")
st.caption(
    f"Wind {komma(wind)}, {C.START_KURZ[start]} (V₀ = {_f(zelle['V0'], 3)}), bestes α je Verfahren (abgestimmt auf Zufalls-Seed {C.SEED_ABSTIMMEN}, gemessen auf {C.SEED_MESSEN}), "
    f"Fehler nach genau 100 Episoden, alle Fächer gleich gewichtet, Mittel über {zelle['laeufe']} Läufe; α für TD(0) {komma(m100['alpha_td'], 3)}, für Monte Carlo {komma(m100['alpha_mc'], 3)}. "
    "Ein negativer Unterschied heißt: Monte Carlo ist näher an der Wahrheit."
)

st.markdown("## ❓ Kernfrage: Wer ist vorn, und wie lange?")
kind, text = ev.verdict_zeile(wind, start, ur)
getattr(st, kind)(text)
if wind == 0.6 and start == "0":
    wd = T.seed_wdh(0.6, "0")
    st.caption(
        "Wind 0,6 ist knapp: Mit 4 Zufalls-Seed-Paaren (Fachteil) liegt Monte Carlo nach 3 bis 100 Episoden immer vorn, nach 300 Episoden in " + str(sum(c["zellen"]["300"]["urteil"] == "MC" for c in wd))
        + " von 4 Paaren (sonst offen), und nach 1000 Episoden liegt TD(0) in " + str(sum(c["zellen"]["1000"]["urteil"] == "TD(0)" for c in wd)) + " von 4 Paaren vorn. "
        "Die Hüllkurven-Zahl für TD(0) streut zwischen " + str(min(c["huell"]["td"] for c in wd)) + " und " + str(max(c["huell"]["td"] for c in wd)) + " von 1000 Episoden."
    )
if wind == 0.9 and start == "0":
    w9 = T.laden()["wind09"]
    h9 = w9["horizonte"]["300"]
    st.caption(
        f"Bei Wind 0,9 ist Monte Carlo nur um rund {komma(100 * (-m100['d']) / m100['rms_mc'], 0)} % des Fehlers vorn (nach 100 Episoden), und beide Fehler bleiben bei 0,5 bis 0,7: die Fächer 1 bis 9 tragen "
        f"praktisch den ganzen quadratischen Fehler ({komma(100 * h9['anteil_1_9_td'], 3)} % bei TD(0) nach 300 Episoden), und der Roboter betritt sie kaum "
        f"(in {w9['episoden_gezaehlt']} simulierten Episoden Fach 1 bis 6 nie, Fach 9 im Mittel {komma(w9['besuche_je_episode'][8], 2)} mal je Episode). Diese Fächer behalten ihren Startwert."
    )
st.caption(
    "Die Urteile sind vorgerechnet (`tgm_tabelle.json`) und nicht für Mehrfachtests korrigiert (ein Mehrfachtest heißt: wer viele Zellen prüft, findet zufällig einzelne „klare“ Unterschiede). "
    "**z** misst, wie viele Standardfehler der Unterschied groß ist (der Standardfehler ist das Maß dafür, wie stark das Mittel über die 100 Läufe noch zufällig schwankt); ein Verfahren gilt als „vorn“, wenn |z| größer als 2 ist. "
    "„offen“ heißt: der Unterschied ist nicht größer als der Zufall der 100 Läufe."
)

st.markdown("---")

# --- Bild 1: Ein Lauf (live) ---------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Ein Lauf: wie die Nachricht vom Ziel wandert")
st.caption(
    f"Live gerechnet: ein einzelner Lauf, beide Verfahren auf denselben Fahrten, Lernschritt {komma(C.ALPHA_EINZELLAUF, 1)} für beide, Wind {komma(wind)}, {C.START_KURZ[start]}. "
    "Dieses Bild hängt von Wind, Start und dem Zufalls-Seed ab."
)
vstar, werte, verlauf = _einzellauf(wind, start, int(seed))
st.plotly_chart(figur_einzellauf(vstar, werte), width="stretch", key="bild_einzellauf")
e30 = verlauf[C.EINZELLAUF_EPISODEN[-1] - 1]
st.markdown(
    f"Fehler (RMS gegen die wahren Werte, alle Fächer gleich) dieses einen Laufs nach {C.EINZELLAUF_EPISODEN[-1]} Episoden: TD(0) **{_f(e30[0], 3)}**, Monte Carlo **{_f(e30[1], 3)}**. "
    "Ein einzelner Lauf zeigt den Mechanismus (TD(0) trägt die Nachricht Fach für Fach nach innen, Monte Carlo bringt sie sofort mit und zittert mit dem Zufall der Fahrt), aber kein Urteil: "
    "das steht in der Karte unten, aus je 100 Läufen."
)

st.markdown("---")

# --- Bild 2: Die Kurven --------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Die Kurven: die Kreuzung hängt vom Lernschritt ab")
haupt = T.haupt(wind)
st.caption(
    f"Vorgerechnet: Wind {komma(wind)}, Start 0 ("
    + ("hier schon das Mittel der wahren Werte" if wind == 0.5 else f"liegt um {_f(ev.anfangsabstand(C.N_FAECHER, wind, 0.0), 2)} neben dem Mittel der wahren Werte")
    + "), "
    f"Fehler (RMS) nach E Episoden, alle Fächer gleich gewichtet, Mittel über {haupt['laeufe']} Läufe, Band ± Standardfehler. Dieses Bild hängt von Wind und Lernschritt ab; der Start ist hier fest 0."
)
st.plotly_chart(figur_kurven(haupt["kurven"], alpha, wind), width="stretch", key="bild_kurven")
if alpha == "best":
    h = haupt["huell"]
    kind, text = ev.verdict_huelle(wind, h["episoden"], h["mc"], h["td"], h["dazwischen"])
else:
    f = next(x for x in haupt["fest"] if abs(x["alpha"] - float(alpha)) < 1e-12)
    kind, text = ev.verdict_fest(wind, float(alpha), haupt["episoden"], f["letzte_mc"], f["mc"], f["td"])
getattr(st, kind)(text)

st.markdown("---")

# --- Bild 3: Wer ist vorn? -----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wer ist vorn? Die Karte")
st.caption(
    f"Vorgerechnet: {C.START_KURZ[start]} (V₀ = {_f(zelle['V0'], 3)}), bestes α je Verfahren, Fehler nach genau E Episoden, alle Fächer gleich gewichtet, 100 Läufe; Urteil nur bei |z| > 2. "
    "Am Zeilenrand: die Streuung des Ausgangs (Mittel über alle Fächer) und der Abstand des Startwerts zum Mittel der wahren Werte; die Streuung ordnet bei Start 0 die Zeilen (eine Korrelation, keine Ursache); der Abstand ist bei „Start im Mittel“ in jeder Zeile 0. "
    "Dieses Bild hängt vom Start ab (die gewählte Zeile ist mit ▶ markiert)."
)
kopf = {p: (ev.streuung_ausgang(C.N_FAECHER, p), ev.anfangsabstand(C.N_FAECHER, p, T.start_zelle(p, start)["V0"])) for p in C.WINDE}
st.plotly_chart(figur_karte(T.karte(start), kopf, wind, grenz=T.karte_grenz(start)), width="stretch", key="bild_karte")
st.caption("Farben: orange = Monte Carlo klar vorn, grün = TD(0) klar vorn, grau = offen (kein klarer Unterschied), blau = Boden (der Startwert ist schon fast richtig, Fehler 0,05 oder weniger; der Unterschied zwischen den Verfahren ist höchstens 0,001). Ein Sternchen (*) markiert einen Grenzfall: |z| zwischen 1,5 und 3, das Urteil kann mit anderen Zufalls-Seeds kippen.")

if start == "0":
    lang = []
    for p in C.WINDE:
        z = T.haupt(p)["zellen"]
        lang.append({"Wind": komma(p), "nach 1000 Episoden": _zelle_text(z["1000"]), "nach 3000 Episoden": _zelle_text(z["3000"]) if "3000" in z else "nicht gerechnet"})
    st.markdown("**Langzeitzeile** (Start 0, Unterschied Monte Carlo minus TD(0) ± Standardfehler; negativ heißt: Monte Carlo näher an der Wahrheit):")
    st.table(lang)

with st.expander("Monte Carlo mit Erstbesuch statt jedem Besuch (Start 0)"):
    st.markdown(
        "Monte Carlo kann in einer Episode jeden Besuch eines Fachs zum Lernen nutzen (**jeder Besuch**, so rechnet die Karte oben) oder nur den ersten (**Erstbesuch**). "
        "Erstbesuch macht deutlich weniger Aktualisierungen je Episode (siehe Zahlen unten); verglichen wird bei gleicher Zahl der Episoden, nicht der Aktualisierungen."
    )
    ke = T.karte_erst(C.N_FAECHER)
    st.table([{"Wind": komma(p), **{f"{h} Ep.": f"{ke[p][h][0]} / {ke[p][h][1]}" for h in C.HORIZONTE}} for p in C.WINDE])
    z19 = T.karte3_zelle(19, 0.5)
    st.caption(
        f"Jede Zelle: Urteil für Monte Carlo mit jedem Besuch / mit Erstbesuch, jeweils gegen TD(0), Start 0, 100 Läufe. Aktualisierungen je Episode bei Wind 0,5: "
        f"jeder Besuch {komma(z19['besuche_jeder'], 1)}, Erstbesuch {komma(z19['besuche_erst'], 1)}."
    )

st.markdown("---")

# --- Bild 4: Warum? ------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Warum? Verzerrung und Varianz")
st.caption(
    f"Vorgerechnet: Wind {komma(wind)}, Start 0, bestes α je Verfahren und Episodenzahl, 100 Läufe (Zufalls-Seed {C.SEED_MESSEN}). Mittlerer quadratischer Fehler = Verzerrung² + Varianz über die Läufe. "
    "Mit „Verzerrung“ ist hier vor allem der noch nicht abgebaute Anfangsfehler gemeint: Monte Carlo ist als Rückgabe unverzerrt. Dieses Bild hängt vom Wind ab."
)
st.plotly_chart(figur_zerlegung(haupt["zerlegung"]), width="stretch", key="bild_zerlegung")

ex = T.laden()["exakt"]
with st.expander("Zwei Zustände von Hand, exakt in Brüchen", expanded=False):
    st.markdown(
        "Zwei Zustände A und B, Start A, Wind 0,5, Lernschritt 1/2, Start 0 (das Mittel der wahren Werte -1/3 und +1/3). Von A führt „links“ ins Ziel -1 und „rechts“ nach B, von B führt „links“ nach A "
        "und „rechts“ ins Ziel +1: Je Länge L gibt es genau einen Weg mit Wahrscheinlichkeit 2^(-L). Drei Fahrten: A → B → +1 zweimal, dann A → B → A → -1. Werte (V_A, V_B) nach jeder Fahrt:"
    )
    st.table([{"nach Fahrt": i + 1, "TD(0)": f"({ex['hand']['TD(0)'][i][0]}, {ex['hand']['TD(0)'][i][1]})", "Monte Carlo": f"({ex['hand']['MC'][i][0]}, {ex['hand']['MC'][i][1]})"} for i in range(3)])
    st.markdown("Über **alle** möglichen Fahrten gemittelt (exakt, Wege bis Länge 60 bei einer und bis Länge 40 bei zwei Episoden; Mittel über beide Zustände):")
    st.table([{"Episoden": k["episoden"], "Verfahren": "Monte Carlo" if k["verfahren"] == "MC" else k["verfahren"], "Verzerrung²": _f(k["bias2"], 4), "Varianz": _f(k["var"], 4), "mittlerer quadratischer Fehler": _f(k["mse"], 4)}
              for k in ex["kennzahlen"]])
    st.caption("Diese Kette ist eigens gebaut (geometrisch lange Wege) und sagt nichts über den Gang mit 19 Fächern; sie zeigt nur, dass hier die Varianz von Monte Carlo größer ist als die von TD(0).")

with st.expander("Dauerbetrieb: wer schon richtig liegt (Start = wahre Werte)"):
    st.markdown("Wenn der Lerner mit den wahren Werten beginnt, gibt es keinen Anfangsfehler abzubauen; was bleibt, ist das Rauschen um die Wahrheit. Verhältnis des Fehlers von Monte Carlo zu dem von TD(0) bei gleichem α:")
    dz = [d for d in T.laden()["dauer"] if d["gewicht"] == "gleich"]
    zeilen = []
    for d in dz:
        for a, rt, rm, vh in zip(d["alphas"], d["rms_td"], d["rms_mc"], d["verhaeltnis"]):
            zeilen.append({"Wind": komma(d["p"]), "α": komma(a, 2), "Fehler TD(0)": _f(rt), "Fehler Monte Carlo": _f(rm), "Verhältnis MC ÷ TD(0)": komma(vh, 1)})
    st.table(zeilen)
    st.caption("Start = wahre Werte (kein Anfangsfehler), Episoden 101 bis 200 gemittelt, 200 Läufe, alle Fächer gleich gewichtet. Das erklärt den Dauerbetrieb, nicht die Anfangsphase: dort entscheidet der Anfangsfehler. Die Verhältnisse sind Stichprobenwerte (auf eine Nachkommastelle gerundet).")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Vorhersage, nicht Steuern** (feste Politik, γ = 1) | Für das Steuern (Q-Learning, SARSA) gelten andere Regeln; hier lernt der Lerner nur Werte. |
| **Gang mit 19 Fächern, Start in der Mitte** | Die Karte gilt für 19 Fächer; die Länge-Tabelle im Fachteil zeigt, wie sich das mit der Länge ändert. Für noch längere Gänge ist nichts gemessen. |
| **Anfangswert 0 in der Hauptkarte** | Nur bei Wind 0,5 liegt 0 im Mittel der wahren Werte; bei mehr Wind liegt der Start daneben, und das hält Monte Carlo länger vorn; auch ein Start im Mittel der wahren Werte hält es bei Wind 0,6 höchstens knapp 3 Episoden vorn (in einem von 4 Zufalls-Seed-Paaren offen), vermutlich weil die wahren Werte der Fächer verschieden sind (nicht gemessen). Der Regler „Start“ zeigt es. |
| **Maß: Fehler nach genau E Episoden** | Das Mittel des Fehlers über die ersten E Episoden (Fenstermittel, Abbildung 7.2 im Lehrbuch von Sutton und Barto) ist ein anderes Maß; die Aussagen sind nicht deckungsgleich. |
| **Alle Fächer gleich gewichtet** | Mit dem Gewicht der Besuchshäufigkeit ändern sich einzelne Zellen; die Tabelle „Besuchsgewicht“ im Fachteil zeigt welche. |
| **Konstanter Lernschritt, Monte Carlo mit jedem Besuch** | Ein Lernschritt 1 / Besuchszahl (das Stichprobenmittel) ist ein anderes Verfahren und nicht gemessen. |
| **100 Läufe, Urteil bei \\|z\\| > 2** | Nicht für Mehrfachtests korrigiert; Zellen mit \\|z\\| zwischen 1,5 und 3 sind Grenzfälle (in der Karte mit * markiert; 27 Einträge der Tabelle). Wiederholungen mit 3 anderen Zufalls-Seed-Paaren sind nur für Wind 0,55 und 0,6 gerechnet (Fachteil). |
"""
)

# --- Fachteil ------------------------------------------------------------------------------------------------------------------------------

with st.expander("🔎 Fachteil: Messungen"):
    t = T.laden()
    st.markdown("**Längenvergleich** (Wind 0,5, Start 0, bestes α je Verfahren, 100 Läufe, Urteil Monte Carlo gegen TD(0) nach E Episoden):")
    lz = []
    for z in t["laenge_a"] + t["laenge_b"]:
        lz.append({"Fächer N": z["N"], **{f"{h} Ep.": f"{z['zellen'][str(h)]['urteil']} (z {komma(z['zellen'][str(h)]['z'], 1)})" for h in (3, 10, 30)}})
    st.table(lz)
    st.markdown("**Hüllkurven-Zählung** (Start 0, N = 19, bestes α je Episodenzahl; Dauer des Vorsprungs in Episoden derselben 100 Läufe, kein Stichprobenumfang):")
    hz = []
    for p in C.WINDE:
        z = T.haupt(p)
        hh = z.get("huell_1000", z["huell"])
        row = {"Wind": komma(p), "Episoden": hh["episoden"], "MC klar vorn": hh["mc"], "TD(0) klar vorn": hh["td"], "dazwischen": hh["dazwischen"]}
        hz.append(row)
        if "huell_1000" in z:
            hz.append({"Wind": komma(p), "Episoden": z["huell"]["episoden"], "MC klar vorn": z["huell"]["mc"], "TD(0) klar vorn": z["huell"]["td"], "dazwischen": z["huell"]["dazwischen"]})
    st.table(hz)
    st.markdown("**Belohnungsrauschen** (mittelwertfreies Rauschen ±σ je Schritt; N = 19, Start 0, V* unverändert; in Klammern der Unterschied Monte Carlo minus TD(0) ± Standardfehler, bei Wind 0,9 sind die Fehler beider Verfahren um 0,6, die Unterschiede also klein):")
    st.markdown("**Wiederholung mit anderen Zufalls-Seed-Paaren** (Abstimmen / Messen; Zeile 1 ist die Hauptmessung; Urteil nach E Episoden, in Klammern z; Hüllkurve: Episoden mit MC / TD(0) / dazwischen von 1000):")
    wz = []
    for p, s0 in ((0.55, "0"), (0.6, "0"), (0.6, "mittel")):
        for z in T.seed_wdh(p, s0):
            hh = z["huell"]
            wz.append({"Wind": komma(p), "Start": C.START_KURZ[s0], "Zufalls-Seeds": f"{z.get('seed_abstimmen', C.SEED_ABSTIMMEN)} / {z.get('seed_messen', C.SEED_MESSEN)}",
                       **{f"{h} Ep.": (f"{z['zellen'][h]['urteil']} ({komma(z['zellen'][h]['z'], 1)})" if h in z["zellen"] else "–") for h in ("3", "10", "30", "100", "300", "1000")},
                       "Hüllkurve": f"{hh['mc']} / {hh['td']} / {hh['dazwischen']}" if s0 == "0" else "nur bis 300 Episoden"})
    st.table(wz)
    rz = []
    for z in t["rausch"] + t["rausch3"]:
        keys = [k for k in ("100", "300", "1000", "3000") if k in z["zellen"]]
        rz.append({"Wind": komma(z["p"]), "σ": komma(z["sigma"], 1), "Episoden bis": z["episoden"], **{f"nach {k}": _zelle_text(z["zellen"][k]) for k in keys}})
    st.table(rz)
    st.markdown("**Lagerroboter-Raster** (18 Instanzen, feste ε-weiche Politik; Fehler mit der exakten Besuchsverteilung, relativ zur Skala; Zahl der Instanzen mit Monte Carlo / TD(0) / offen):")
    raz = []
    for r in t["raster_ziel"] + t["raster_schritt"]:
        raz.append({"Belohnung": r["belohnung"], "Start": "V₀ = 0" if r["start"] == "null" else "V₀ = Besuchsmittel von V*",
                    **{f"{x['horizont']} Ep.": f"{x['MC']} / {x['TD(0)']} / {x['offen']}" for x in r["zaehlung"]}})
    st.table(raz)
    st.caption("Auf dem Raster ist V₀ = 0 nicht das Mittel von V*; „ziel“: +10 im Ziel, sonst 0, γ = 0,99; „schritt“: -1 je Schritt und +10 im Ziel, γ = 1.")
    st.markdown("**Variante Besuchsgewicht** (Fehler mit der Besuchsverteilung statt gleichem Gewicht; N = 19, Start 0; Urteil je Horizont, in Klammern das Urteil mit gleichem Gewicht):")
    bz = []
    for z in t["besuch"]:
        neu = T.start_zelle(z["p"], "0")["zellen"]
        bz.append({"Wind": komma(z["p"]), **{f"{h} Ep.": f"{z['zellen'][str(h)]['urteil']} ({neu[str(h)]['urteil']})" for h in C.HORIZONTE}})
    st.table(bz)

# --- Mathematik ----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/td-gegen-monte-carlo-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: ein Gang mit $N = 19$ Fächern $s = 1, \dots, N$ (Start $s_0 = 10$), Endzustände links ($s = 0$, Belohnung $-1$) und rechts ($s = N + 1$, Belohnung $+1$), $\gamma = 1$. Gesucht: der Wert $V^*(s)$ jedes Fachs, also der erwartete Ausgang von dort aus. Der Wind $p$ ist die Wahrscheinlichkeit, einen Schritt nach rechts zu gehen.

| Symbol | Bedeutung |
|---|---|
| $V(s)$ | geschätzter Wert des Fachs $s$ |
| $V^*(s)$ | wahrer Wert (Erwartung des Ausgangs ab $s$) |
| $V_0$ | Anfangswert, für alle Fächer gleich |
| $\alpha$ | Lernschritt (konstant) |
| $G_t$ | tatsächlicher Ausgang der Fahrt (hier $\pm 1$, für alle $t$ derselbe) |
| $q$ | $(1 - p) / p$ |
| RMS | $\sqrt{\tfrac{1}{N} \sum_s (V(s) - V^*(s))^2}$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/td-gegen-monte-carlo-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: ein Gang mit $N = 19$ Fächern $s = 1, \dots, N$ (Start $s_0 = 10$), Endzustände links ($s = 0$, Belohnung $-1$) und rechts ($s = N + 1$, Belohnung $+1$), $\gamma = 1$.
Gesucht: der Wert $V^*(s)$ jedes Fachs, also der erwartete Ausgang von dort aus. Der Wind $p$ ist die Wahrscheinlichkeit, einen Schritt nach rechts zu gehen.

| Symbol | Bedeutung |
|---|---|
| $V(s)$ | geschätzter Wert des Fachs $s$ |
| $V^*(s)$ | wahrer Wert (Erwartung des Ausgangs ab $s$) |
| $V_0$ | Anfangswert, für alle Fächer gleich |
| $\alpha$ | Lernschritt (konstant) |
| $G_t$ | tatsächlicher Ausgang der Fahrt (hier $\pm 1$, für alle $t$ derselbe) |
| $q$ | $(1 - p) / p$ |
| RMS | $\sqrt{\tfrac{1}{N} \sum_s (V(s) - V^*(s))^2}$ |

**Wahre Werte** (Spielerruin). Die Wahrscheinlichkeit, rechts zu enden, ist $P(s) = s / (N + 1)$ bei $p = \tfrac12$ und sonst $P(s) = (1 - q^s) / (1 - q^{N+1})$; $V^*(s) = 2 P(s) - 1$.
Bei $p = \tfrac12$ ist $V^*(s) = (s - 10) / 10$.

**TD(0)** (nach jedem Schritt $S_t \to S_{t+1}$ mit Belohnung $R_{t+1}$):
$V(S_t) \leftarrow V(S_t) + \alpha \, [R_{t+1} + V(S_{t+1}) - V(S_t)]$ (der Endzustand hat den Wert 0).

**Monte Carlo** mit jedem Besuch (am Ende der Fahrt, für jeden Zeitpunkt $t$):
$V(S_t) \leftarrow V(S_t) + \alpha \, [G_t - V(S_t)]$ mit $G_t = \pm 1$.

**Zerlegung.** Über die Läufe gilt $\mathbb{E}\,\lVert V - V^* \rVert^2 = \lVert \mathbb{E}V - V^* \rVert^2 + \operatorname{Var}(V)$ (Verzerrung² plus Varianz); in der Karte entspricht „Verzerrung“ vor allem dem noch nicht abgebauten Anfangsfehler.

**Begriffe.** *Horizontfehler*: RMS nach genau $E$ Episoden. *Fenstermittel*: Mittel des RMS über die ersten $E$ Episoden (Sutton und Barto, Abbildung 7.2); ein anderes Maß. *Boden*: beide Fehler höchstens 0,05 und der Standardfehler der Differenz unter $10^{-4}$.

**Literatur.** R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018, Abschnitt 7.1 (Aufbau des Gangs mit 19 Zuständen, Messgröße und Wiederholungen)
und Abschnitte 6.1 und 6.2 (TD-Vorhersage mit konstantem Lernschritt; in der Praxis auf stochastischen Aufgaben meist schneller als Monte Carlo mit konstantem α, mathematisch nicht bewiesen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
