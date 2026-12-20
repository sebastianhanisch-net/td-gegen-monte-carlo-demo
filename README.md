# TD gegen Monte Carlo – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-td-gegen-monte-carlo-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/td-gegen-monte-carlo-demo)

*Hinweis: Die Live- und die GitHub-Adresse stehen schon vor dem Anlegen und Deployen hier; bis dahin führen sie ins Leere.*

Erstes Stück der Reihe „Mehrschritt-Lernen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe zeigt ein Verfahren (die Wertvorhersage aus Erfahrung) mit wachsendem Beispiel; dieses Stück ist der Anfang: ein Roboter geht in einem **Gang mit 19 Fächern** nach links oder rechts und soll den **Wert** jedes Fachs schätzen, also den erwarteten Ausgang von dort aus (links endet mit -1, rechts mit +1). Zwei Lerner treten an: **TD(0)** lernt nach jedem Schritt aus dem nächsten Fach, **Monte Carlo (MC)** wartet das Ende der Fahrt ab. Vorhersage, nicht Steuern: die Politik ist fest.

Teil der Reihe „Mehrschritt-Lernen“; die Geschwister auf GitHub: [n-schritt-td-demo](https://github.com/sebastianhanisch-net/n-schritt-td-demo) (Stück 2, die *n*-Schritt-Rückgabe allein), [lambda-rueckgabe-demo](https://github.com/sebastianhanisch-net/lambda-rueckgabe-demo) (Stück 3), [sarsa-lambda-demo](https://github.com/sebastianhanisch-net/sarsa-lambda-demo) (Stück 4, Steuerung mit Spuren), [gae-demo](https://github.com/sebastianhanisch-net/gae-demo) (Stück 6) und [mehrschritt-verfahrenswahl-demo](https://github.com/sebastianhanisch-net/mehrschritt-verfahrenswahl-demo) (Stück 7, Verfahrenswahl).

## Kernfrage

Wer ist nach genau E Episoden näher an den wahren Werten, und wie lange? Der Aufhänger: Sutton und Barto (Kapitel 6) sagen sinngemäß, TD sei auf stochastischen Aufgaben meist schneller als Monte Carlo mit konstantem Lernschritt (nur als Paraphrase aus einer Textfassung übernommen, am Original nicht geprüft). Diese Demo misst, **wann** das stimmt und wann nicht. Das hängt vom **Wind** ab (der Wahrscheinlichkeit, nach rechts zu gehen), vom **Startwert** und von der Episodenzahl.

**Ergebnis, mit Voraussetzungen:** In der Hauptkarte (19 Fächer, Start 0, Monte Carlo mit jedem Besuch, kein Belohnungsrauschen, bestes Lernschritt-α je Verfahren, Fehler gleich gewichtet, 100 Läufe, Zufalls-Seeds 1001 und 2002) liegt TD(0) bei Wind 0,5 in allen 6 Zellen vorn (3 bis 1000 Episoden), obwohl der Startwert 0 die wahren Werte verfehlt (RMS 0,548). Bei schiefem Wind (ab 0,55) und einem Startwert, der die wahren Werte verfehlt, liegt Monte Carlo anfangs vorn: bei Wind 0,55 nach 3 und 10 Episoden, bei Wind 0,6 bis 100 Episoden und knapp bis 300; bei Wind 0,65 bis 0,9 in allen gemessenen Zellen der Hauptkarte (bis 3000 beziehungsweise 1000 Episoden). TD(0) liegt später vorn: bei Wind 0,55 ab 30 Episoden, bei Wind 0,6 nach 1000 Episoden (in allen 4 gerechneten Zufalls-Seed-Paaren, nach 300 Episoden aber je nach Paar noch MC oder offen). Der Satz „MC liegt vorn, solange der Start abgebaut wird“ gilt also nur für Wind ab 0,55; bei Wind 0,5 führt MC nie. Bei Wind 0,9 beträgt der MC-Vorsprung nur rund 5 % des Fehlers (siehe Befunde).

## Modell

* **Gang:** N = 19 Fächer, Start in Fach 10, Ziel links (Belohnung -1) und rechts (+1), γ = 1; Wind p ∈ {0,5; 0,55; 0,6; 0,65; 0,7; 0,9}. Die wahren Werte V\* folgen aus dem Spielerruin (Formel, keine Näherung); bei p = 0,5 ist V\*(s) = (s − 10) / 10.
* **TD(0):** nach jedem Schritt V(S) ← V(S) + α (R + V(S′) − V(S)). **MC (jeder Besuch):** am Ende der Fahrt V(S) ← V(S) + α (G − V(S)) für jedes besuchte Fach. Konstanter Lernschritt α (über die Episoden unverändert). In Bild 1 und bei „fest“ haben beide Verfahren denselben, in Ergebnis, Karte und Hüllkurve bekommt jedes Verfahren sein bestes α aus 16 Werten (abgestimmt auf Zufalls-Seed 1001, gemessen auf 2002; Beispiel Wind 0,5 nach 10 Episoden: 0,7 für TD(0), 0,03 für MC). Derselbe Startwert V₀ für alle Fächer, gleiche Fahrten für beide Verfahren (gepaarter Vergleich).
* **Fehlermaß:** RMS gegen das exakte V\* nach **genau E Episoden** (Horizontfehler), alle 19 Fächer **gleich gewichtet**, arithmetisches Mittel über 100 Läufe. Das Fenstermittel über die ersten E Episoden (Abbildung 7.2 bei Sutton und Barto) ist ein anderes Maß und nicht gemessen; [Stück 2 der Reihe](https://github.com/sebastianhanisch-net/n-schritt-td-demo) misst beide nebeneinander.
* Die 📐-Formulierung steht in der App (Expander „Mathematische Formulierung“).

## Methodik

Je Wind, Start und Episodenzahl: 16 Lernschritte α (0,001 bis 1), das beste α **je Verfahren** wird auf dem Zufalls-Seed 1001 gewählt (bei exakt gleichem Mittel das kleinere α) und auf dem Zufalls-Seed 2002 gemessen. Das Urteil „MC“ oder „TD(0)“ gilt nur bei |z| > 2 (z = Mittel der gepaarten Differenz RMS(MC) − RMS(TD(0)) durch ihren Standardfehler, strikt), sonst „offen“; „Boden“, wenn beide Fehler höchstens 0,05 betragen und der Standardfehler der Differenz unter 10⁻⁴ liegt. Die Urteile sind nicht für Mehrfachtests korrigiert. Die Hüllkurve zählt je Episode (bestes α je Episode), in wie vielen Episoden MC beziehungsweise TD(0) klar vorn liegt; das ist die **Dauer des Vorsprungs in Episoden derselben 100 Läufe**, kein Stichprobenumfang.

Alles Vorgerechnete steht in `tgm_tabelle.json` und wird mit `tgm_messung.py` neu berechnet (Neuberechnung dauert gemessen rund 50 Minuten, siehe „Rechenzeit“). **Live läuft nur der Einzellauf** (Bild 1). Die Urteile werden in der App nie neu gerechnet, sondern aus der Tabelle gelesen.

## Befunde (gemessen, keine Behauptungen)

Alle Zeilen: 100 Läufe (die N = 31-Karte hat 50), N = 19, wo nichts anderes steht, Fehler nach genau E Episoden, alle Fächer gleich gewichtet, bestes α je Verfahren, Zufalls-Seed 1001 (Abstimmen) und 2002 (Messen), Urteil nur bei |z| > 2; Start 0, wenn nichts anderes steht. Die Belege stehen in `tests/test_claims.py`.

| Frage | Befund |
|---|---|
| Wind 0,5 (Start 0 ist hier das Mittel der wahren Werte) | TD(0) liegt nach 3, 10, 30, 100, 300 und 1000 Episoden klar vorn (z von 14,2 bis 22,2); Hüllkurve: MC klar vorn in 0 von 1000 Episoden, TD(0) in 1000. |
| Wind 0,55 | MC liegt nach 3 und 10 Episoden vorn, TD(0) nach 30, 100, 300 und 1000; Hüllkurve (MC / TD(0) / dazwischen) 12 / 983 / 5 von 1000. |
| Wind 0,6 (hängt vom Zufalls-Seed ab) | Mit Zufalls-Seeds 1001 / 2002: MC liegt nach 3 bis 300 Episoden vorn (nach 300 Episoden knapp, z = −2,6), nach 1000 Episoden TD(0) (z = 3,6); Hüllkurve 344 / 149 / 507 von 1000. Mit 3 anderen Zufalls-Seed-Paaren (Tabelle `seed_wdh`): nach 3 bis 100 Episoden immer MC; nach 300 Episoden MC, MC und offen (z = −1,8); nach 1000 Episoden TD(0) (z = 3,0 bis 3,2); Hüllkurve zusammen mit der ersten Messung: MC 341 bis 575, TD(0) 60 bis 231, dazwischen 365 bis 507 von 1000. Eine unabhängige Nachprüfung (andere Zufallsquelle, andere Zufalls-Seeds) fand TD(0) 39 bis 237 und einmal „offen“ nach 1000 Episoden. Die Zahl „149“ ist also eine von vielen möglichen. |
| Wind 0,65 und 0,7 | MC liegt in allen 3000 von 3000 Episoden vorn (Hüllkurve); der Abstand wird kleiner: Wind 0,65 von −0,16 nach 100 über −0,044 nach 1000 auf −0,018 nach 3000 Episoden (z = −4,3). Ob TD(0) danach vorbeizieht, ist nicht gemessen. Mit dem Gewicht der Besuchshäufigkeit liegt TD(0) bei Wind 0,65 nach 3000 Episoden vorn (z = 5,7). |
| Wind 0,9 | MC liegt in 1000 von 1000 Episoden vorn, aber nur um rund 5 % des Fehlers (nach 10 bis 1000 Episoden 4,7 bis 6,3 % des MC-Fehlers; nach 3 Episoden 37 %). Beide Verfahren bleiben bei einem Fehler zwischen 0,54 und 0,67 (10 bis 1000 Episoden), weil die Fächer 1 bis 9 praktisch den ganzen quadratischen Fehler tragen (nach 300 und 1000 Episoden 99,999 % und mehr) und der Roboter sie kaum betritt: in 10 000 simulierten Episoden wurden die Fächer 1 bis 6 nie betreten, Fach 9 mit 0,14 Besuchen je Episode (Fächer 10 bis 18 je rund 1,25). Die Aussage gilt für den Fehler über alle 19 Fächer gleich gewichtet; mit dem Besuchsgewicht liegt MC bei Wind 0,9 ebenfalls vorn. |
| Fester gleicher Lernschritt, Wind 0,5 | α = 0,03: MC klar vorn in 105 von 1000 Episoden, zuletzt in Episode 108, TD(0) in 868; α ≥ 0,1: MC in keiner Episode, TD(0) in 1000. Die Kurven kreuzen sich nur bei kleinem α. |
| Start verschieben (Wind 0,55 / 0,6) | Start −0,5: MC nach 3 bis 300 Episoden vorn; Start im Mittel der wahren Werte: bei Wind 0,55 TD(0) überall (z = 4,1 nach 3 Episoden). Bei Wind 0,6 und Start im Mittel liegt MC nach 3 Episoden höchstens knapp vorn (Unterschied 0,015 bei Fehlern um 0,33; z = −11,4 nur wegen des kleinen Standardfehlers; mit 3 anderen Zufalls-Seed-Paaren MC, offen und MC, z = −3,2 / −0,3 / −2,2); ab 10 Episoden liegt TD(0) vorn (in allen 4 Paaren). Bei Start im Mittel halten Wind 0,65 und 0,7 MC länger vorn: TD(0) ab 30 beziehungsweise (nach „offen“ bei 30 und 100) erst bei 300 Episoden. |
| Boden | Nur Wind 0,9 mit Start im Mittel der wahren Werte: alle 5 Horizonte „Boden“. Der Startwert ist dort schon fast richtig (Fehler des Startwerts 0,0496), die Fehler liegen bei 0,048 bis 0,049 und der Unterschied zwischen den Verfahren beträgt höchstens 0,001 (z von −11 bis −151, weil der Standardfehler winzig ist): gelernt wird dort praktisch nichts. |
| Erstbesuch statt jedem Besuch (Wind 0,5) | MC mit Erstbesuch macht 13,36 statt 99,43 Aktualisierungen je Episode (Mittel über 300 Episoden und 100 Läufe, Zufalls-Seed 2002); gegen TD(0) „offen“ nach 3 Episoden, TD(0) ab 10. |
| Länge des Gangs (Wind 0,5) | N = 3, 5, 7, 11, 19 und 31: TD(0) in 30 von 30 Zellen; N = 41, 51, 61 (3, 10, 30 Episoden): TD(0) in 8 von 9 Zellen (N = 61 nach 3 Episoden offen). |
| Belohnungsrauschen (Wind 0,9, σ je Schritt) | σ = 0: MC überall; σ = 0,3: nach 100 Episoden offen, nach 300 TD(0), aber nur mit 0,004 Vorsprung bei Fehlern um 0,62 (0,7 %; ein Grenzfall, mit anderen Zufalls-Seeds fand die Nachprüfung „offen“); σ = 1,0: MC bis 300 Episoden (nach 300 Episoden 1,1 %), nach 3000 Episoden TD(0) um etwa 0,014 (2 %; gleiches bei σ = 0,5). |
| Dauerbetrieb (Start = wahre Werte, Wind 0,5, Episoden 101 bis 200, 200 Läufe) | Fehler MC ÷ Fehler TD(0) bei gleichem α: rund 17 (α 0,01), 12 (0,03), 7,2 (0,1), 3,8 (0,3); die zweite Stelle ist Stichprobe (Wind 0,65: rund 8 / 7 / 5 / 4). Ohne Anfangsfehler hat MC das größere Rauschen. |
| Zwei Zustände von Hand (exakt in Brüchen, Wind 0,5, α = 1/2) | Nach einer Episode: MC E[V_A] = −4/21, E[V_B] = 2/21; mittlerer quadratischer Fehler MC 0,2730 gegen TD(0) 0,0694, Varianz MC 0,2345 gegen TD(0) 0,0556. |
| Lagerroboter-Raster (18 Instanzen, feste ε-weiche Politik) | „ziel“, V₀ = 0: nach 300 Episoden MC in 17, offen in 1, TD(0) in 0 von 18; V₀ = Besuchsmittel von V\*: TD(0) in 16, MC in 1, offen in 1. „schritt“, V₀ = 0: MC 3 / TD(0) 12 / offen 3; V₀ = Besuchsmittel: 1 / 15 / 2. |
| Besuchsgewicht statt gleichem Gewicht | Das Urteil ändert sich in 4 von 32 Zellen der Hauptkarte (Wind 0,55 nach 30, Wind 0,6 nach 300, Wind 0,65 nach 1000 und 3000 Episoden); ein Wechsel zwischen MC und TD(0) ist nur Wind 0,65 nach 3000 Episoden. Eine Vorab-Schätzung nannte 14 von 130 Zellen (mit Erstbesuch und N = 7 und 31); das ist in der Demo nicht nachgemessen. |
| Grenzfälle | 27 Zellen-Einträge der ganzen Tabelle haben \|z\| zwischen 1,5 und 3 (11 davon zwischen 1,5 und 2,5, 16 zwischen 2,5 und 3; eine Zelle kann in zwei Messgruppen stehen); darunter die Zelle Wind 0,6 nach 300 Episoden (z = −2,6). Die Karte der App markiert sie mit einem Sternchen. |

## Ehrliche Grenzen

* **Nur Vorhersage** (feste Politik, γ = 1), nicht Steuern. **Nur der Gang mit 19 Fächern** (Länge-Tabelle nur bis N = 61, Wind 0,5). Karten mit mehreren Winden gibt es in der App nur für N = 19; N = 7 und N = 31 (Wind 0,55 bis 0,8; N = 31 mit 50 statt 100 Läufen) stehen nur in `tgm_tabelle.json` und in den Tests, in der App bei Wind 0,5 nur in der Längentabelle.
* **Maß: Fehler nach genau E Episoden, gleich gewichtet.** Mit dem Fenstermittel (Sutton und Barto, Abbildung 7.2) oder mit der Besuchshäufigkeit als Gewicht ändern sich einzelne Zellen (4 von 32 beim Besuchsgewicht); die Aussagen sind nicht deckungsgleich.
* **100 Läufe, Urteil bei |z| > 2, nicht für Mehrfachtests korrigiert;** Wiederholungen mit 3 anderen Zufalls-Seed-Paaren sind nur für Wind 0,55 und 0,6 (Start 0) und Wind 0,6 mit Start im Mittel gerechnet. Zellen mit |z| zwischen 1,5 und 3 sind Grenzfälle (27 Einträge, in der Karte mit * markiert); ihr Urteil kann mit anderen Zufalls-Seeds kippen.
* **Konstanter Lernschritt, MC mit jedem Besuch.** Lernschritt 1 / Besuchszahl (das Stichprobenmittel) ist ein anderes Verfahren und nicht gemessen; ebenso TD(λ) und n-Schritt-Verfahren (spätere Stücke der Reihe).
* „Verzerrung“ in Bild 4 meint vor allem den noch nicht abgebauten Anfangsfehler: MC ist als Rückgabe unverzerrt. Die Zerlegung ist eine Beschreibung der Läufe, keine Ursache der Kreuzung.
* Die Raster-Zeilen messen mit Besuchsgewicht und relativ zur Skala, auf anderen Zufalls-Seeds (1501 / 2602); sie sind keine Fortsetzung der Karte.
* Die Mini-Instanz (zwei Zustände) ist eigens gebaut und sagt nichts über den Gang mit 19 Fächern.

## Abweichungen und Hinweise zur Messung

* **100 statt 200 Läufe** in der vorgerechneten Tabelle (Zufalls-Seeds 1001 / 2002); der Dauerbetrieb nutzt 200 Läufe.
* **Erstbesuch** steht als zweite Karte in einem Expander (kein Umschalter), damit kein Regler bei anderem Start wirkungslos wird.
* **„Zwei Zustände von Hand“** ist ein fester Block in Bild 4, keine Voreinstellung; die App bietet 6 Voreinstellungen.
* **Start im Mittel** (Wind 0,6): MC liegt nach 3 Episoden höchstens knapp vorn, der Start im Mittel schließt MC also nicht aus der Führung aus; TD(0) liegt erst ab 10 Episoden vorn. Der Satz „MC liegt vorn, solange ein falscher Start abzubauen ist“ gilt deshalb nur abgeschwächt: „anfangs vorn, solange die Fehler der Startwerte abzubauen sind“ (die wahren Werte der Fächer sind verschieden, ein Start im Mittel ist nur im Mittel richtig).
* **Grenzfälle** sind nicht als Feld in der Tabelle gekennzeichnet; sie werden aus |z| abgeleitet (Band 1,5 bis 3; ein engeres Band von 1,5 bis 2,5 war zu schmal) und in der Karte mit * markiert, „Boden“ steht als Urteil.
* **Nicht „100 Läufe live“:** 16 Lernschritte mal 100 Läufe brauchen für alle sechs Winde zusammen 504 s (Teil `haupt`), deshalb ist alles vorgerechnet und live läuft nur der Einzellauf (ein Lauf). Die 100 Läufe einer Zelle teilen den Gang (dieselben wahren Werte); das ist keine Wiederholung über mehrere Gänge.
* **Wind 0,6, Wind 0,9, Start im Mittel, Rauschen** sind nach einer unabhängigen Nachprüfung (andere Zufallsquelle, andere Zufalls-Seeds) mit Spanne, Größe und Voraussetzung formuliert (Wiederholung mit 3 weiteren Zufalls-Seed-Paaren, Teile `seed_wdh` und `wind09` der Tabelle).

## Rechenzeit

| Was | Zeit (gemessen, Obergrenze auf einem durch parallele Läufe belasteten Rechner) |
|---|---|
| Einzellauf live (R = 1, 30 Episoden, beide Verfahren; hängt vom Wind ab, weil die Fahrten bei Wind 0,5 im Mittel 100, bei Wind 0,9 rund 12,5 Schritte lang sind) | Wind 0,5: Median 0,094 s (Minimum 0,067, Maximum 0,149); Wind 0,6: Median 0,048 s; Wind 0,9: Median 0,016 s (je 30 Läufe, `tgm_messung.py zeit`) |
| Hauptkarte aller sechs Winde, 1000 beziehungsweise 3000 Episoden, 16 α, 100 Läufe (vorgerechnet, Teil `haupt`) | 504 s |
| Gesamte Vorberechnung (`tgm_messung.py alle`, 16 Teile) | 3018 s (rund 50 Minuten; ohne die zwei Teile der Aussagenprüfung 2648 s, rund 44 Minuten) |
| Tabelle laden | 0,006 s |

Die Karte live zu rechnen wäre für diese App nicht tragbar; deshalb ist alles außer dem Einzellauf vorgerechnet.

## Tests

220 Tests (Kern-Kopien, Kern gegen Handrechnung und Eigenschaften, Orakel in Brüchen, Randfälle, Verdikte, Tabelle, Behauptungen, Voreinstellungen, Layout, AppTest-Rauchtests, Footer, Laufzeit-Importe, Texte). Lauf: `python -m pytest tests -q` (gemessen 57 bis 138 s in vier Läufen auf einem durch parallele Läufe belasteten Rechner; die Oberflächen-Tests nehmen davon den größten Teil).

Die Tests liefen lokal unter Python 3.14; die CI auf Linux (GitHub Actions) nutzt Python 3.12 und ist für diese Demo noch nicht gelaufen.

* **Kern-Kopien** (`tests/test_kern_kopien.py`): die Auszüge aus dem gemeinsamen Messkern der Reihe sind wortgleich (Prüfsumme des Quelltextes, mit Vergleich gegen die Originale, wo vorhanden); SplitMix64 gegen eine reine Python-Rechnung und feste Referenzwerte (Zufalls-Seed 0, Bahnen der Läufe 0 bis 4).
* **Kern** (`tests/test_algorithm.py`): V\* (Spielerruin) gegen das lineare System; Bellman-Gleichung; Mini-Instanz von Hand (TD(0) und MC, Erst- und Jeder-Besuch); α = 1; gleich viele Aktualisierungen; gepaarte Bahnen; Gleichmittel und Streuung.
* **Orakel** (`tests/test_oracle_td_gegen_monte_carlo.py`): Mini-Instanz exakt in Brüchen (`fractions`) gegen den Kern je Bahnfolge; Verzerrung² + Varianz = mittlerer quadratischer Fehler exakt; Handformel −4/21 und 2/21; Spielerruin in Brüchen; Simulation gegen die exakte Verteilung.
* **Behauptungen** (`tests/test_claims.py`): jede Zahl dieser README gegen `tgm_tabelle.json`; Kurzlauf (30 Läufe, 30 Episoden, Wind 0,5: TD(0) vorn mit z > 5).
* **Tabelle, Verdikte, Randfälle, Voreinstellungen, Layout, Oberfläche, Texte:** siehe die gleichnamigen Dateien in `tests/`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App (Kopf, Ergebnis, vier Bilder, Grenzen, Fachteil, Mathematik) |
| `tgm_welt.py` | Gang (Fahrten, V\* aus der Spielerruin-Formel), wortgleicher Auszug aus dem Messkern |
| `tgm_lerner.py` | TD(0), Monte Carlo (jeder Besuch / Erstbesuch), Hilfsklassen für feste Bahnen und Belohnungsrauschen |
| `tgm_rng.py` | SplitMix64-Zufallsquelle (Kopie des Messkerns) |
| `tgm_raster.py`, `kern/` | Lagerroboter-Raster der Fachteil-Messung (nur Messung und Tests, nicht in der App) |
| `tgm_exakt.py` | Mini-Instanz exakt in Brüchen |
| `tgm_messung.py` | Neuberechnung der Vorberechnung (`tgm_tabelle.json`) |
| `tgm_tabelle.json`, `tgm_tabelle.py` | Vorgerechnete Messdaten und ihr Zugriff |
| `tgm_evaluation.py` | Kennzahlen, Urteile, Verdikte, Einzellauf |
| `tgm_constants.py` | Raster der Messung, Regler-Optionen, Farben, Voreinstellungen |
| `tgm_presets.py`, `tgm_layout.py`, `tgm_visualization.py` | Voreinstellungen und Permalink, fester Kopf, Plotly-Bilder (Achsen gesperrt) |
| `tests/` | Kern-Kopien, Kern, Orakel, Behauptungen, Tabelle, Verdikte, Randfälle, Voreinstellungen, Layout, AppTest, Footer, Importe, Texte |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |

## Bewusst nicht umgesetzt

* Kein Regler für die Länge des Gangs (N = 19 fest, Aufbau nach Sutton und Barto Kapitel 7.1); N = 7 und 31 nur in `tgm_tabelle.json` und in den Tests (in der App nur bei Wind 0,5 in der Längentabelle), N = 41 bis 61 nur als Tabelle.
* Keine Raster-Grafik (nur die vorgerechnete Zählung im Fachteil); keine „20 Läufe selbst rechnen“-Taste.
* Wind 0,8 auf N = 19 nicht gemessen und nicht im Regler.
* Kein Fenstermittel und kein Lernschritt 1 / Besuchszahl (Stück 2 der Reihe).

## Lokal ausführen

```
pip install -r requirements-dev.txt
streamlit run app.py
```

Python 3.12 oder neuer (die CI läuft mit 3.12). <!-- lint-ok: dezimalpunkt --> Neuberechnung der Vorberechnung: `python tgm_messung.py alle` (rund 50 Minuten), danach `python tgm_messung.py baue`.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
