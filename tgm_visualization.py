"""Plotly-Figuren der Demo: alle Achsen fest (`fixedrange`), damit Touch-Scrollen auf der Seite nicht am Chart hängen bleibt."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import tgm_constants as C
from tgm_evaluation import komma

_LAYOUT = dict(margin=dict(l=50, r=20, t=40, b=45), legend=dict(orientation="h", y=-0.2), template="plotly_white")


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def figur_einzellauf(vstar, werte: dict, episoden=C.EINZELLAUF_EPISODEN):
    """Wertverlauf eines einzelnen Laufs über die 19 Fächer nach 1, 3, 10 und 30 Episoden: wahre Werte (grau), TD(0) und Monte Carlo auf denselben Bahnen."""
    N = len(vstar)
    x = list(range(1, N + 1))
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f"nach {e} Episode{'n' if e > 1 else ''}" for e in episoden], vertical_spacing=0.16)
    for i, ep in enumerate(episoden):
        r, c = i // 2 + 1, i % 2 + 1
        td, mc = werte[ep]
        for name, y, farbe, dash in (("wahre Werte V*", vstar, C.COLOR_WAHR, "dash"), ("TD(0)", td, C.COLOR_TD, None), ("Monte Carlo", mc, C.COLOR_MC, None)):
            fig.add_trace(go.Scatter(x=x, y=list(y), mode="lines+markers" if name != "wahre Werte V*" else "lines", name=name, legendgroup=name, showlegend=(i == 0),
                                     line=dict(color=farbe, dash=dash, width=2), marker=dict(size=4)), row=r, col=c)
    fig.update_yaxes(range=[-1.15, 1.15], title_text="Wert", row=1, col=1)
    fig.update_yaxes(range=[-1.15, 1.15], title_text="Wert", row=2, col=1)
    fig.update_yaxes(range=[-1.15, 1.15], row=1, col=2)
    fig.update_yaxes(range=[-1.15, 1.15], row=2, col=2)
    fig.update_xaxes(title_text="Fach", row=2, col=1)
    fig.update_xaxes(title_text="Fach", row=2, col=2)
    fig.update_layout(height=520, **_LAYOUT)
    return _fest(fig)


def figur_kurven(kurven: dict, alpha: str, wind: float):
    """Fehler (RMS gegen V*, alle Fächer gleich gewichtet) über die Episoden, TD(0) und Monte Carlo mit Band ± Standardfehler (Start 0, 100 Läufe).
    `alpha`: 'best' (bestes α je Episodenzahl, Abstimmen und Messen getrennt) oder ein fester Lernschritt aus dem Raster für beide Verfahren."""
    x = kurven["punkte"]
    if alpha == "best":
        reihen = (("TD(0)", kurven["huell_td_mittel"], kurven["huell_td_se"], C.COLOR_TD), ("Monte Carlo", kurven["huell_mc_mittel"], kurven["huell_mc_se"], C.COLOR_MC))
        titel = "bestes α je Episodenzahl"
    else:
        a = kurven["alphas"].index(float(alpha))
        reihen = (("TD(0)", kurven["td_mittel"][a], kurven["td_se"][a], C.COLOR_TD), ("Monte Carlo", kurven["mc_mittel"][a], kurven["mc_se"][a], C.COLOR_MC))
        titel = f"fester Lernschritt α = {komma(float(alpha), 3).rstrip('0').rstrip(',')} für beide"
    fig = go.Figure()
    for name, m, s, farbe in reihen:
        ob = [mi + si for mi, si in zip(m, s)]
        un = [mi - si for mi, si in zip(m, s)]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=ob + un[::-1], fill="toself", fillcolor=farbe, opacity=0.18, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=m, mode="lines+markers", name=name, line=dict(color=farbe, width=2), marker=dict(size=4)))
    fig.update_xaxes(type="log", title_text="Episoden (logarithmisch)")
    fig.update_yaxes(title_text="Fehler (RMS gegen V*)", rangemode="tozero")
    fig.update_layout(title=f"Wind {komma(wind)}, Start 0, {titel}", height=420, **_LAYOUT)
    return _fest(fig)


_CODE = {"MC": 0, "TD(0)": 1, "offen": 2, "Boden": 3}


def figur_karte(zeilen: dict, kopf: dict, gewaehlt: float, horizonte=C.HORIZONTE, grenz: dict | None = None):
    """Karte „Wer ist vorn?“: Zeilen = Wind, Spalten = Episoden, Farbe = Urteil (Monte Carlo, TD(0), offen, Boden).
    `zeilen`: {Wind: {Episoden: Urteil}}; `kopf`: {Wind: (Streuung des Ausgangs, Abstand zum Mittel der wahren Werte)} als Zahlen am Zeilenrand."""
    winde = list(zeilen)
    z = [[_CODE[zeilen[p][h]] for h in horizonte] for p in winde]
    text = [[zeilen[p][h] + ("*" if grenz and grenz[p][h] else "") for h in horizonte] for p in winde]      # * = Grenzfall (|z| zwischen 1,5 und 3)
    namen = [("▶ " if abs(p - gewaehlt) < 1e-9 else "") + f"Wind {komma(p)}  (Streuung {komma(kopf[p][0], 2)}, Abstand {komma(kopf[p][1], 2)})" for p in winde]
    skala = [[0.0, C.COLOR_URTEIL["MC"]], [0.25, C.COLOR_URTEIL["MC"]], [0.25, C.COLOR_URTEIL["TD(0)"]], [0.5, C.COLOR_URTEIL["TD(0)"]],
             [0.5, C.COLOR_URTEIL["offen"]], [0.75, C.COLOR_URTEIL["offen"]], [0.75, C.COLOR_URTEIL["Boden"]], [1.0, C.COLOR_URTEIL["Boden"]]]
    fig = go.Figure(go.Heatmap(z=z, x=[str(h) for h in horizonte], y=namen, text=text, texttemplate="%{text}", colorscale=skala, zmin=-0.5, zmax=3.5, showscale=False,
                               hovertemplate="%{y}<br>nach %{x} Episoden: %{text}<extra></extra>", xgap=3, ygap=3))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(title_text="Episoden (Fehler nach genau E Episoden)", type="category", side="bottom")
    fig.update_layout(height=120 + 52 * len(winde), margin=dict(l=20, r=20, t=20, b=50), template="plotly_white")
    return _fest(fig)


def figur_zerlegung(zer: dict, horizonte=C.HORIZONTE):
    """Mittlerer quadratischer Fehler = Verzerrung² + Varianz über die Läufe, gestapelt, TD(0) und Monte Carlo je Episodenzahl (bestes α je Verfahren, Start 0)."""
    x, bias, var = [], [], []
    for h in horizonte:
        for name, key in (("TD(0)", "td"), ("MC", "mc")):
            x.append(f"{name}, {h} Ep.")
            bias.append(max(0.0, zer[str(h)][key]["bias2"]))
            var.append(zer[str(h)][key]["var"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=bias, name="Verzerrung² (vor allem noch nicht abgebauter Anfangsfehler)", marker_color="#8c6bb1"))
    fig.add_trace(go.Bar(x=x, y=var, name="Varianz über die Läufe", marker_color="#74c476"))
    fig.update_layout(barmode="stack", height=380, yaxis_title="mittlerer quadratischer Fehler", **_LAYOUT)
    fig.update_xaxes(tickangle=-40)
    return _fest(fig)
