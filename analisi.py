"""Calcoli della web app.

Tutto parte dai file nella cartella dati/, che vengono dal progetto CONN:
  adiacenza.mat       grafi di 72 soggetti (100 regioni, 15% delle connessioni più forti)
  misure_rete.csv     misure di rete calcolate da CONN (una riga per soggetto)
  participants.tsv    gruppo di ciascun soggetto (dataset OpenNeuro ds004848)
  regioni.csv         nome, rete e coordinate delle 100 regioni (atlante Schaefer)
  risultati_conn.json statistiche copiate a mano dalle schermate di CONN
  risultati_ia.json   risultati del classificatore, calcolati con calcola_ia()

Questo file non usa Streamlit: si può provare anche da solo in Python.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold

DATI = Path(__file__).parent / "dati"

# Le sette reti dell'atlante Schaefer, nell'ordine usato nelle matrici.
RETI = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NOME_RETE = {
    "Vis": "Visiva",
    "SomMot": "Somatomotoria",
    "DorsAttn": "Attenzione dorsale",
    "SalVentAttn": "Salienza / attenzione ventrale",
    "Limbic": "Limbica",
    "Cont": "Controllo",
    "Default": "Default mode",
}
SIGLA = {"Vis": "Vis", "SomMot": "Som", "DorsAttn": "Att", "SalVentAttn": "Sal",
         "Limbic": "Lim", "Cont": "Con", "Default": "Def"}
COLORE_RETE = {"Vis": "#b974f0", "SomMot": "#5aa9f0", "DorsAttn": "#34c76b",
               "SalVentAttn": "#f07cf5", "Limbic": "#dcf47e", "Cont": "#ff9a45",
               "Default": "#f25f7a"}

# CF = controlli familiari, CU = controlli non familiari,
# DF = prosopagnosici familiari, DU = prosopagnosici non familiari.
GRUPPI = {
    "CF": "Controlli che hanno visto GoT",
    "CU": "Controlli che non hanno visto GoT",
    "DF": "Prosopagnosici che hanno visto GoT",
    "DU": "Prosopagnosici che non hanno visto GoT",
}

MISURE = {
    "GlobalEfficiency": "Efficienza globale",
    "LocalEfficiency": "Efficienza locale",
    "ClusteringCoefficient": "Coefficiente di clustering",
    "Degree": "Grado medio",
}

# Le tre domande a cui prova a rispondere il classificatore.
COMPITI = {
    "fam_ctrl": "Tra i controlli: ha visto GoT o no?",
    "ctrl_dp": "È un controllo o un prosopagnosico?",
    "fam_dp": "Tra i prosopagnosici: ha visto GoT o no?",
}


# ---------------------------------------------------------------- caricamento
def carica() -> dict:
    """Legge tutti i file e restituisce un dizionario con i dati pronti."""
    regioni = pd.read_csv(DATI / "regioni.csv")

    A = loadmat(DATI / "adiacenza.mat")["A"].astype(float)  # 100 x 100 x 72
    A = np.maximum(A, A.transpose(1, 0, 2))                  # rende i grafi simmetrici

    # L'ordine dei soggetti in CONN: prima i 27 prosopagnosici (DP15 escluso),
    # poi i 45 controlli.
    ordine = [f"sub-DP{i:02d}" for i in range(1, 29) if i != 15]
    ordine += [f"sub-control{i:02d}" for i in range(1, 46)]
    p = pd.read_csv(DATI / "participants.tsv", sep="\t").set_index("participant_id").loc[ordine]
    controllo = (p["group"] == "Control").to_numpy()
    visto = (p["familiarity"] == "Familiar").to_numpy()
    codice = np.where(controllo, np.where(visto, "CF", "CU"), np.where(visto, "DF", "DU"))
    soggetti = pd.DataFrame({"id": ordine, "controllo": controllo, "visto": visto, "gruppo": codice})

    # Per ogni gruppo: quante persone, quanto spesso compare ogni connessione, grado medio.
    gruppi = {}
    for g in GRUPPI:
        m = (soggetti["gruppo"] == g).to_numpy()
        gruppi[g] = {
            "n": int(m.sum()),
            "freq": A[:, :, m].mean(axis=2),        # quota di soggetti con quella connessione
            "grado": A[:, :, m].sum(axis=1).mean(axis=1),
        }

    # Ordine di righe e colonne nelle matrici: per rete, poi emisfero sinistro e destro.
    chiave = regioni.assign(r=regioni["net"].map(RETI.index), h=(regioni["hemi"] == "RH").astype(int))
    ordine_matrice = chiave.sort_values(["r", "h", "i"]).index.to_numpy()

    return {
        "regioni": regioni,
        "A": A,
        "soggetti": soggetti,
        "gruppi": gruppi,
        "ordine_matrice": ordine_matrice,
        "misure": carica_misure(soggetti),
        "conn": json.loads((DATI / "risultati_conn.json").read_text(encoding="utf-8")),
    }


def carica_misure(soggetti: pd.DataFrame) -> pd.DataFrame:
    """Misure di rete di CONN: una riga per soggetto, una colonna per misura.

    Il file ha due righe di intestazione: la prima dice se la colonna riguarda
    la rete intera o una regione, la seconda dice la misura. Qui servono solo
    le colonne della rete intera.
    """
    raw = pd.read_csv(DATI / "misure_rete.csv", header=None)
    livello = raw.iloc[0].replace("", np.nan).ffill()
    nome = raw.iloc[1]
    colonne = [c for c in raw.columns if livello[c] == "Network" and nome[c] in MISURE]
    tab = raw.iloc[2:][colonne].astype(float).reset_index(drop=True)
    tab.columns = [nome[c] for c in colonne]
    tab["gruppo"] = soggetti["gruppo"].to_numpy()
    return tab


# ------------------------------------------------------------- tra le reti
def blocchi_reti(freq: np.ndarray, regioni: pd.DataFrame) -> np.ndarray:
    """Matrice 7 x 7: quota media di connessioni presenti tra (e dentro) le reti."""
    idx = regioni["net"].map(RETI.index).to_numpy()
    somma = np.zeros((7, 7))
    conta = np.zeros((7, 7))
    n = len(idx)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = idx[i], idx[j]
            somma[a, b] += freq[i, j]
            conta[a, b] += 1
            if a != b:
                somma[b, a] += freq[i, j]
                conta[b, a] += 1
    return somma / conta


# ----------------------------------------------------- intelligenza artificiale
def caratteristiche(A: np.ndarray) -> np.ndarray:
    """Una riga per soggetto: le 4.950 connessioni (0 o 1) sopra la diagonale."""
    iu = np.triu_indices(A.shape[0], 1)
    return np.stack([A[:, :, s][iu] for s in range(A.shape[2])])


def compiti(soggetti: pd.DataFrame) -> dict:
    """Per ogni domanda: quali soggetti usare e qual è la risposta giusta (0 o 1)."""
    c = soggetti["controllo"].to_numpy()
    v = soggetti["visto"].to_numpy()
    tutti = np.ones(len(soggetti), bool)
    return {"fam_ctrl": (c, v), "ctrl_dp": (tutti, c), "fam_dp": (~c, v)}


def accuratezza_cv(X: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    """Accuratezza bilanciata media con validazione incrociata a 5 parti x 3 ripetizioni.

    Il modello è una regressione logistica con regolarizzazione fissa (C = 0,01):
    non viene regolata sui dati, per non favorire il risultato.
    """
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    punteggi = []
    for tr, te in cv.split(X, y):
        modello = LogisticRegression(C=0.01, max_iter=200, solver="liblinear")
        modello.fit(X[tr], y[tr])
        punteggi.append(balanced_accuracy_score(y[te], modello.predict(X[te])))
    return float(np.mean(punteggi))


def prova_con_permutazioni(X, y, n_perm: int, seed: int = 7) -> dict:
    """Accuratezza vera e accuratezze ottenute mescolando a caso i gruppi.

    Il valore p è la quota di prove casuali che fanno almeno altrettanto bene.
    """
    y = y.astype(int)
    vera = accuratezza_cv(X, y)
    rng = np.random.default_rng(seed)
    nulla = [accuratezza_cv(X, rng.permutation(y), seed=i + 1) for i in range(n_perm)]
    p = (1 + sum(v >= vera for v in nulla)) / (1 + n_perm)
    return {"n": int(len(y)), "n1": int(y.sum()), "n0": int((1 - y).sum()),
            "obs": round(vera, 3), "null": [round(v, 3) for v in nulla],
            "p": round(p, 4), "nperm": int(n_perm)}


def calcola_ia(A, soggetti, n_perm=100, avanzamento=None) -> dict:
    """Rifà da zero le tre prove del classificatore."""
    X = caratteristiche(A)
    risultati = {}
    for k, (maschera, y) in compiti(soggetti).items():
        r = prova_con_permutazioni(X[maschera], y[maschera], n_perm)
        r["label"] = COMPITI[k]
        risultati[k] = r
        if avanzamento:
            avanzamento(k)
    return risultati


def carica_ia() -> dict:
    """Risultati già calcolati (500 permutazioni per due prove, 300 per la terza)."""
    return json.loads((DATI / "risultati_ia.json").read_text(encoding="utf-8"))["ml"]


# ------------------------------------------------------ mappa dei soggetti
def distanze(A: np.ndarray) -> np.ndarray:
    """Distanza tra due soggetti = numero di connessioni che differiscono.

    Le 100 regioni sono le stesse in tutti i soggetti, quindi la corrispondenza
    tra i nodi è nota: la distanza di edit tra due grafi è semplicemente il
    numero di archi da aggiungere o togliere per passare dall'uno all'altro.
    """
    X = caratteristiche(A).astype(bool)
    return (X[:, None, :] != X[None, :, :]).sum(axis=2).astype(float)


def mds_classico(D: np.ndarray, k: int = 2):
    """Porta le distanze su un piano (scaling multidimensionale classico).

    Restituisce le coordinate e la quota di differenze spiegata da ogni asse.
    """
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    val, vet = np.linalg.eigh(B)
    ordine = np.argsort(val)[::-1][:k]
    coord = vet[:, ordine] * np.sqrt(np.maximum(val[ordine], 0))
    spiegata = val[ordine] / val[val > 0].sum()
    return coord, spiegata


def distanze_per_gruppo(D: np.ndarray, etichette: np.ndarray) -> tuple[float, float]:
    """Distanza media tra persone dello stesso gruppo e di gruppi diversi."""
    iu = np.triu_indices(len(D), 1)
    stesso = (etichette[:, None] == etichette[None, :])[iu]
    d = D[iu]
    return float(d[stesso].mean()), float(d[~stesso].mean())
