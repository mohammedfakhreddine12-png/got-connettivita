"""Grafici della web app (Plotly). Ogni funzione restituisce una figura."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

import analisi as an

BLU = "#38bdf8"      # gruppo a sinistra
ARANCIO = "#fbbf24"  # gruppo a destra
GRIGIO = "#7c8aa5"
# Scale di colore per lo sfondo scuro: presenza (scuro -> azzurro chiaro) e differenza (azzurro - neutro - ambra).
SEQ = [[0, "#0d1530"], [0.35, "#1d4f91"], [0.7, "#38bdf8"], [1, "#e0f4ff"]]
DIV = [[0, BLU], [0.5, "#141c33"], [1, ARANCIO]]
TRASPARENTE = "rgba(0,0,0,0)"


def _proiezione(regioni, vista):
    """Coordinate sullo schermo: dall'alto (x, y) oppure di lato (davanti a sinistra)."""
    if vista == "alto":
        return regioni["x"].to_numpy(float), regioni["y"].to_numpy(float)
    return -regioni["y"].to_numpy(float), regioni["z"].to_numpy(float)


def cervello(regioni, freq, grado, soglia, vista, focus, cluster, colore, titolo):
    """Un cervello: pallini = regioni, linee = connessioni sopra soglia.
    Restituisce la figura e il numero di connessioni disegnate.

    soglia   quota minima di soggetti che devono avere la connessione (0-1)
    focus    indice di una regione da isolare, oppure None
    cluster  indici delle regioni da cerchiare, oppure None
    """
    x, y = _proiezione(regioni, vista)
    reti = regioni["net"].tolist()
    iu = np.triu_indices(len(regioni), 1)
    f = freq[iu]
    ok = f >= soglia - 1e-9
    a, b, f = iu[0][ok], iu[1][ok], f[ok]
    if focus is not None:
        m = (a == focus) | (b == focus)
        a, b, f = a[m], b[m], f[m]
    n_conn = int(len(f))
    partner = set(np.concatenate([a, b]).tolist()) if focus is not None else set()

    fig = go.Figure()

    # Linee: tre fasce di spessore, più spesse le connessioni più frequenti.
    if n_conn:
        livello = np.minimum(2, ((f - soglia) / (1 - soglia + 1e-6) * 3).astype(int))
        for lv in range(3):
            s = livello == lv
            if not s.any():
                continue
            vuoto = np.full(int(s.sum()), np.nan)
            xs = np.column_stack([x[a[s]], x[b[s]], vuoto]).ravel()
            ys = np.column_stack([y[a[s]], y[b[s]], vuoto]).ravel()
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                     opacity=0.7 if focus is not None else 0.4,
                                     line=dict(color=colore, width=0.8 + lv * 1.0)))

    # Pallini: colore = rete, dimensione = grado medio nel gruppo.
    dim = 7 + grado * 0.55
    opacita = np.ones(len(regioni))
    if focus is not None:
        opacita = np.array([1.0 if (i == focus or i in partner) else 0.25 for i in range(len(regioni))])
    testo = [f"<b>{r.label}</b><br>Rete {an.NOME_RETE[r.net].lower()}<br>Grado medio: {g:.1f}"
             for r, g in zip(regioni.itertuples(), grado)]
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", text=testo, hoverinfo="text", showlegend=False,
        marker=dict(size=dim, color=[an.COLORE_RETE[r] for r in reti], opacity=opacita,
                    line=dict(color="rgba(255,255,255,0.85)", width=1))))

    # Cerchi neri sulle regioni del cluster significativo, o sulla regione in evidenza.
    anelli = [i for i in (cluster or []) if i != focus]
    if anelli:
        fig.add_trace(go.Scatter(
            x=x[anelli], y=y[anelli], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=dim[anelli] + 10, color=TRASPARENTE, line=dict(color="#ffffff", width=1.6))))
    if focus is not None:
        fig.add_trace(go.Scatter(
            x=[x[focus]], y=[y[focus]], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=dim[focus] + 12, color=TRASPARENTE, line=dict(color="#ffffff", width=3))))

    # Contorno della testa.
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    rx, ry = (x.max() - x.min()) / 2 * 1.14, (y.max() - y.min()) / 2 * 1.14
    fig.add_shape(type="circle", x0=cx - rx, x1=cx + rx, y0=cy - ry, y1=cy + ry,
                  line=dict(color=GRIGIO, width=2), layer="below")
    etichette = ("Sinistra", "Destra") if vista == "alto" else ("Davanti", "Dietro")
    fig.add_annotation(x=cx - rx, y=cy + ry, text=etichette[0], showarrow=False, xanchor="left",
                       font=dict(color=GRIGIO, size=12))
    fig.add_annotation(x=cx + rx, y=cy + ry, text=etichette[1], showarrow=False, xanchor="right",
                       font=dict(color=GRIGIO, size=12))
    fig.update_layout(
        title=dict(text=titolo, font=dict(size=16)), height=520, margin=dict(l=5, r=5, t=50, b=5),
        paper_bgcolor=TRASPARENTE, plot_bgcolor=TRASPARENTE, hoverlabel=dict(font_size=13),
        xaxis=dict(visible=False, range=[cx - rx * 1.05, cx + rx * 1.05]),
        yaxis=dict(visible=False, scaleanchor="x", range=[cy - ry * 1.08, cy + ry * 1.08]))
    return fig, n_conn


def matrice(freq, ordine, regioni, titolo, scala, zmin=0.0, zmax=1.0, formato="%{z:.0%}"):
    """Matrice 100 x 100 con righe e colonne ordinate per rete."""
    etichette = regioni["label"].to_numpy()[ordine]
    z = freq[np.ix_(ordine, ordine)]
    reti = regioni["net"].to_numpy()[ordine]

    # Posizione e nome di ogni rete sugli assi.
    centri, nomi, confini = [], [], []
    for r in an.RETI:
        pos = np.where(reti == r)[0]
        centri.append(float(pos.mean()))
        nomi.append(an.SIGLA[r])
        confini.append(pos.max() + 0.5)

    # Per ogni cella: nome della regione di riga e di colonna (per il suggerimento al passaggio del mouse).
    nomi_celle = np.dstack([np.repeat(etichette[:, None], 100, axis=1), np.repeat(etichette[None, :], 100, axis=0)])
    fig = go.Figure(go.Heatmap(
        z=z, x=np.arange(100), y=np.arange(100), customdata=nomi_celle, colorscale=scala, zmin=zmin, zmax=zmax,
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>" + formato + "<extra></extra>",
        colorbar=dict(thickness=10, len=0.8, tickformat=".0%")))
    for c in confini[:-1]:
        fig.add_shape(type="line", x0=c, x1=c, y0=-0.5, y1=99.5, line=dict(color="rgba(200,210,230,0.35)", width=1))
        fig.add_shape(type="line", y0=c, y1=c, x0=-0.5, x1=99.5, line=dict(color="rgba(200,210,230,0.35)", width=1))
    fig.update_xaxes(tickmode="array", tickvals=centri, ticktext=nomi, tickfont=dict(size=10), side="top")
    fig.update_yaxes(tickmode="array", tickvals=centri, ticktext=nomi, tickfont=dict(size=10), autorange="reversed")
    fig.update_layout(title=dict(text=titolo, font=dict(size=14)), height=420,
                      margin=dict(l=5, r=5, t=60, b=5), paper_bgcolor=TRASPARENTE, plot_bgcolor=TRASPARENTE)
    return fig


def blocchi(valori, titolo, scala, zmin, zmax, testo):
    """Tabella 7 x 7 con i numeri scritti dentro le celle."""
    sigle = [an.SIGLA[r] for r in an.RETI]
    fig = go.Figure(go.Heatmap(
        z=valori, x=sigle, y=sigle, colorscale=scala, zmin=zmin, zmax=zmax, showscale=False,
        text=[[testo(v) for v in riga] for riga in valori], texttemplate="%{text}",
        hovertemplate="%{y} con %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    fig.update_layout(title=dict(text=titolo, font=dict(size=14)), height=360,
                      margin=dict(l=5, r=5, t=60, b=5), paper_bgcolor=TRASPARENTE, plot_bgcolor=TRASPARENTE)
    return fig


def istogramma_permutazioni(nulla, vera):
    """Accuratezze ottenute con gruppi mescolati a caso, e il risultato vero."""
    fig = go.Figure(go.Histogram(x=np.array(nulla) * 100, xbins=dict(start=30, end=80, size=2.5),
                                 marker=dict(color=GRIGIO, line=dict(color="white", width=1)),
                                 hovertemplate="%{x}%: %{y} prove<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=GRIGIO, dash="dash"))
    fig.add_vline(x=vera * 100, line=dict(color=ARANCIO, width=3),
                  annotation_text=f"risultato vero {vera * 100:.0f}%", annotation_position="top")
    fig.update_xaxes(range=[30, 80], ticksuffix="%", title="accuratezza ottenuta mescolando i gruppi a caso")
    fig.update_yaxes(title="numero di prove", showgrid=False)
    fig.update_layout(height=320, margin=dict(l=5, r=5, t=40, b=5), bargap=0,
                      paper_bgcolor=TRASPARENTE, plot_bgcolor=TRASPARENTE)
    return fig


def mappa_soggetti(coord, soggetti, colora_per):
    """Un punto per persona; cerchio = controllo, quadrato = prosopagnosico."""
    fig = go.Figure()
    if colora_per == "visto":
        colori = {True: ARANCIO, False: BLU}
        nomi = {True: "ha visto GoT", False: "non l'ha visto"}
        chiave = soggetti["visto"].to_numpy()
    else:
        colori = {True: "#5eead4", False: "#fb7185"}
        nomi = {True: "controllo", False: "prosopagnosico"}
        chiave = soggetti["controllo"].to_numpy()
    for forma, controllo in (("circle", True), ("square", False)):
        for valore in (True, False):
            m = (soggetti["controllo"].to_numpy() == controllo) & (chiave == valore)
            if not m.any():
                continue
            sotto = "controllo" if controllo else "prosopagnosico"
            fig.add_trace(go.Scatter(
                x=coord[m, 0], y=coord[m, 1], mode="markers", name=f"{nomi[valore]}, {sotto}",
                marker=dict(symbol=forma, size=11, color=colori[valore], opacity=0.85,
                            line=dict(color="white", width=1)),
                hovertemplate=f"{sotto}, {nomi[valore]}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(height=420, margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor=TRASPARENTE,
                      plot_bgcolor=TRASPARENTE, legend=dict(orientation="h", y=-0.02))
    return fig


def punti_per_gruppo(tab, misura, nome):
    """Una persona = un punto, divisi per gruppo, con la mediana."""
    fig = go.Figure()
    colori = {"CF": ARANCIO, "CU": BLU, "DF": "#fb7185", "DU": "#818cf8"}
    for g, etichetta in an.GRUPPI.items():
        v = tab.loc[tab["gruppo"] == g, misura]
        fig.add_trace(go.Box(y=v, name=g, boxpoints="all", jitter=0.5, pointpos=0, whiskerwidth=0.4,
                             marker=dict(color=colori[g], size=6, opacity=0.8), line=dict(color=colori[g]),
                             fillcolor="rgba(0,0,0,0)", hovertemplate=f"{etichetta}<br>%{{y:.4f}}<extra></extra>",
                             showlegend=False))
    fig.update_layout(height=360, margin=dict(l=5, r=5, t=30, b=5), yaxis_title=nome,
                      paper_bgcolor=TRASPARENTE, plot_bgcolor=TRASPARENTE)
    return fig
