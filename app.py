"""Web app: reti cerebrali di chi ha visto Game of Thrones e di chi no.

Si avvia con:  streamlit run app.py
Funziona sul tuo computer, senza internet e senza account.
"""
import numpy as np
import pandas as pd
import streamlit as st

import analisi as an
import cervello3d as cerv
import grafici as gr

# ------------------------------------------------------------------ da compilare
AUTORE = "Nome Cognome"  # <- scrivi qui il tuo nome

# Controlla che questa dichiarazione sia vera e adattala alle regole del corso.
DICHIARAZIONE_IA = f"""
L'analisi dei dati in CONN (importazione, preprocessing, denoising, analisi di primo e di secondo
livello, teoria dei grafi ed esportazioni) è stata eseguita da {AUTORE}.

Il codice di questa web app, la relazione e le analisi aggiuntive (classificatore, mappa dei soggetti)
sono stati scritti con l'aiuto di Claude, un assistente di intelligenza artificiale di Anthropic.
L'app funziona sul computer locale, senza internet e senza servizi esterni.
"""
# ------------------------------------------------------------------------------

IN_BREVE = (
    "Tra i controlli, chi ha visto la serie mostra un solo insieme di connessioni più forte "
    "(p corretto = 0,048, al limite della soglia), mentre la rete nel suo insieme non cambia. "
    "Il confronto con i prosopagnosici dà più differenze, ma tutte vicine alla soglia. "
    "I risultati sono esplorativi."
)

VERDETTI = {
    "fam_ctrl": "62% contro il 50% del caso: un segnale debole, non significativo (p = 0,06). "
                "Va nella direzione del cluster trovato da CONN, ma non basta per dire che le reti "
                "distinguano chi ha visto la serie.",
    "ctrl_dp": "60% contro il 50% del caso, p = 0,002: le reti distinguono i controlli dai prosopagnosici "
               "più del caso. Attenzione: nel dataset i due gruppi hanno età molto diverse (età mediana "
               "19 e 47 anni, secondo lo studio originale) e un movimento diverso, quindi il classificatore "
               "potrebbe riconoscere l'età o il movimento più che la prosopagnosia.",
    "fam_dp": "49% contro il 50% del caso, p = 0,54: nessun segnale. Con soli 27 soggetti la prova è anche "
              "poco potente.",
}

DOMANDE = [
    ("Cosa vuol dire p corretto = 0,048?",
     "È la significatività del cluster dopo la correzione per confronti multipli (FDR): con 4.950 connessioni "
     "da guardare insieme, qualcosa risulta diverso anche per caso, e la correzione ne tiene conto. 0,048 è "
     "appena sotto la soglia di 0,05 usata da CONN. È un risultato al limite: con una scelta leggermente "
     "diversa potrebbe non superarla."),
    ("Cos'è il cluster significativo?",
     "È un gruppo di otto regioni collegate tra loro in modo diverso nei due gruppi di controlli: tre regioni "
     "(prefrontale sinistra della rete default mode e due regioni del cingolato della rete di controllo) con "
     "cinque regioni della rete di salienza e attenzione ventrale. In queste connessioni i controlli che hanno "
     "visto la serie hanno una correlazione più alta. Nella scheda Connessioni le trovi cerchiate."),
    ("Perché le misure di rete non cambiano?",
     "Le misure (efficienza globale, efficienza locale, clustering) riassumono tutta la rete in un numero, "
     "mentre la differenza trovata riguarda solo 8 regioni su 100 e viene diluita. Le medie dei gruppi sono "
     "quasi uguali e i test di CONN danno p tra 0,38 e 0,93."),
    ("Perché il grado medio è uguale per tutti?",
     "Ogni grafo tiene lo stesso 15% di connessioni, quindi il numero medio di collegamenti per regione è "
     "14,85 per tutti per costruzione. Per questo CONN non può calcolare il test sul grado."),
    ("Cosa vuol dire «soglia 75%» nei cervelli?",
     "Ogni persona ha un grafo con il 15% di connessioni più forti. Una linea è disegnata solo se quella "
     "connessione compare nel grafo di almeno il 75% dei soggetti del gruppo. Con una soglia più alta restano "
     "poche connessioni, molto costanti; con una più bassa se ne vedono di più, ma meno affidabili."),
    ("Perché le matrici mostrano la frequenza e non la correlazione?",
     "I file esportati da CONN che abbiamo usato contengono i grafi con 0 e 1, non le correlazioni. Per questo "
     "la matrice dice in quanti soggetti compare ogni connessione. Le correlazioni medie si possono ricavare "
     "dai file del primo livello di CONN, ma non sono ancora state aggiunte."),
    ("Il risultato sui prosopagnosici è affidabile?",
     "Va preso con molta cautela. I cluster sono molti e tutti vicini alla soglia, le connessioni sono per lo "
     "più più forti nei prosopagnosici (il contrario di quanto ci si aspetterebbe), i gruppi sono piccoli "
     "(13 e 14 soggetti) e i due gruppi hanno età e movimento diversi."),
    ("Il classificatore ha davvero imparato qualcosa?",
     "Solo dove supera nettamente il caso. Sulla domanda «controllo o prosopagnosico» sì (60%, p = 0,002), ma "
     "potrebbe riconoscere l'età o il movimento. Su chi ha visto la serie il segnale è debole (62%, p = 0,06) "
     "e tra i prosopagnosici non c'è (49%). Il classificatore non è stato regolato sui dati."),
    ("Che cos'è la distanza di edit tra grafi?",
     "È il numero minimo di archi da aggiungere o togliere per trasformare un grafo in un altro. Quando i nodi "
     "sono gli stessi (qui le 100 regioni), coincide con il numero di connessioni che differiscono. È il caso "
     "più semplice dei metodi di confronto tra reti descritti nei lavori sull'allineamento di reti."),
    ("Cosa non si può concludere?",
     "Non si può dire che la serie cambi il cervello: lo studio confronta gruppi di persone diverse, non le "
     "stesse persone prima e dopo. Le differenze trovate sono piccole e al limite, il preprocessing è stato "
     "fatto senza le field map e quattro soggetti anomali sono rimasti nei modelli."),
]

LIMITI = [
    "Il preprocessing è stato fatto senza le field map, quindi senza la correzione delle distorsioni dell'immagine "
    "che la guida del corso prevede.",
    "Il cluster del confronto principale supera la soglia di poco (p corretto = 0,048).",
    "Nel confronto su tutto il campione, nell'interazione e nelle misure di rete non emerge nessuna differenza.",
    "Il confronto tra controlli e prosopagnosici dà molti cluster, tutti vicini alla soglia, con il segno "
    "prevalente opposto a quello atteso.",
    "Quattro soggetti con valori anomali sono rimasti nei modelli, come nella guida.",
    "Il movimento medio usato nel modello è una copia dei valori di QC_MeanMotion di CONN, creata a mano.",
    "Per i grafi è stata usata una sola soglia (15% delle connessioni più forti).",
    "I gruppi dei prosopagnosici sono piccoli (13 e 14 soggetti).",
    "Il classificatore e la mappa dei soggetti non sono corretti per movimento ed età.",
]

PASSI = [
    "**Importazione.** Dati in formato BIDS: 72 soggetti, una sessione ciascuno, un'immagine ogni 2 secondi. "
    "I quattro gruppi sono variabili di secondo livello.",
    "**Preprocessing.** Procedura standard di CONN con normalizzazione diretta in MNI: correzione del movimento, "
    "individuazione dei volumi anomali, segmentazione e normalizzazione, smoothing a 8 mm. Senza field map.",
    "**Denoising.** Tolti sostanza bianca (5 componenti), liquor (5), movimento (12 parametri), volumi anomali e "
    "trend lineare. Filtro che lascia passare da 0,008 Hz in su.",
    "**Regioni.** Atlante Schaefer 2018, 100 regioni, 7 reti, 2 mm.",
    "**Primo livello.** Correlazione tra tutte le coppie di regioni, per ogni soggetto (matrice 100 × 100).",
    "**Secondo livello.** Modello lineare con i quattro gruppi e il movimento medio (72 soggetti, 67 gradi di "
    "libertà); cluster con p corretto FDR sotto 0,05.",
    "**Teoria dei grafi.** Grafo con il 15% di connessioni più forti per soggetto; efficienza globale e locale, "
    "clustering, grado.",
    "**Esportazione e questa app.** Le matrici di adiacenza e le misure di rete esportate da CONN sono i file "
    "nella cartella dati.",
]

st.set_page_config(page_title="Cervello e Game of Thrones", page_icon="🧠", layout="wide")

STILE = """
<style>
.block-container{padding-top:1.3rem;max-width:1500px}
.hero{padding:2px 0 8px}
.eyebrow{font-size:.76rem;letter-spacing:.16em;text-transform:uppercase;color:#8b97b3;margin-bottom:8px}
.hero h1{font-size:clamp(1.8rem,3.3vw,2.75rem);line-height:1.08;font-weight:750;letter-spacing:-.025em;margin:0 0 10px;padding:0}
.hero h1 em{font-style:normal;background:linear-gradient(90deg,#38bdf8,#fbbf24);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{max-width:92ch;font-size:1.02rem;color:#aab4cc;margin:0 0 16px}
.kpis{display:flex;flex-wrap:wrap;gap:14px 0}
.kpis div{display:flex;flex-direction:column;padding:0 28px 0 16px;border-left:1px solid rgba(255,255,255,.14)}
.kpis b{font-size:1.6rem;font-weight:700;letter-spacing:-.02em;line-height:1.1}
.kpis span{font-size:.82rem;color:#8b97b3}
.breve{border-left:3px solid #38bdf8;background:rgba(56,189,248,.07);padding:10px 16px;border-radius:0 12px 12px 0;margin:2px 0 8px;font-size:.95rem}
.breve b{color:#e6ebf5}
button[data-baseweb="tab"]{font-weight:600}
[data-testid="stMetricValue"]{font-weight:700;letter-spacing:-.02em}
[data-testid="stExpander"]{border-radius:12px}
</style>
"""
st.markdown(STILE, unsafe_allow_html=True)


@st.cache_data
def dati():
    return an.carica()


@st.cache_data
def mappa(_A):
    D = an.distanze(_A)
    coord, spiegata = an.mds_classico(D)
    return D, coord, spiegata


d = dati()
regioni, gruppi, ordine = d["regioni"], d["gruppi"], d["ordine_matrice"]
conn = d["conn"]
assert (regioni["i"].to_numpy() == np.arange(1, 101)).all()
cluster = [i - 1 for i in conn["cluster_principale"]["sinistra"] + conn["cluster_principale"]["destra"]]


@st.cache_resource
def superficie():
    return cerv.carica_superficie()


@st.cache_data(max_entries=8, show_spinner=False)
def pagina_3d(g_sx, g_dx):
    return cerv.pagina(regioni, ordine, gruppi, (g_sx, g_dx), cluster, superficie(), 560)

# ------------------------------------------------------------------ intestazione
st.markdown(
    """
<div class="hero">
 <div class="eyebrow">fMRI naturalistica · connettività funzionale · teoria dei grafi</div>
 <h1>Il cervello di chi ha visto <em>Game of Thrones</em>,<br>messo a confronto con chi non l'ha visto</h1>
 <p>72 persone hanno guardato lo stesso filmato di 13 minuti in risonanza magnetica. Qui vedi le connessioni
 tra 100 regioni del cervello, calcolate con CONN sui loro dati.</p>
</div>
""", unsafe_allow_html=True)
h1, h2 = st.columns([1.15, 1])
h1.markdown(
    """
<div class="kpis">
 <div><b>72</b><span>persone</span></div><div><b>100</b><span>regioni</span></div>
 <div><b>7</b><span>reti cerebrali</span></div><div><b>4.950</b><span>connessioni per persona</span></div>
 <div><b>389</b><span>immagini per persona</span></div>
</div>
""", unsafe_allow_html=True)
h2.markdown(f'<div class="breve"><b>In breve.</b> {IN_BREVE}</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns([2, 2, 1.25])
g_sx = c1.selectbox("Gruppo a sinistra", list(an.GRUPPI), index=1,
                    format_func=lambda g: f"{an.GRUPPI[g]} (n = {gruppi[g]['n']})")
g_dx = c2.selectbox("Gruppo a destra", list(an.GRUPPI), index=0,
                    format_func=lambda g: f"{an.GRUPPI[g]} (n = {gruppi[g]['n']})")
modo = c3.radio("Vista dei cervelli", ["3D interattivo", "2D piatta"], key="modo")
A, B = gruppi[g_sx], gruppi[g_dx]

schede = st.tabs(["Connessioni", "Matrici", "Tra le reti", "Intelligenza artificiale", "Misure",
                  "Risultati", "Domande", "Metodo e crediti"])

# ------------------------------------------------------------------ 1. connessioni
with schede[0]:
    if modo == "3D interattivo":
        st.iframe(pagina_3d(g_sx, g_dx), height=770)
        st.caption("Trascina per ruotare il cervello in tutte le direzioni, rotellina per lo zoom. I due cervelli "
                   "si muovono insieme. Soglia, regione in evidenza e viste preimpostate sono nella barra sopra "
                   "i cervelli.")
    else:
        k1, k2, k3, k4 = st.columns([2, 1.2, 2, 2])
        soglia = k1.slider("Soglia: connessioni presenti in almeno questa quota di soggetti", 40, 95, 75, 5,
                           format="%d%%")
        vista = k2.radio("Vista", ["alto", "lato"], horizontal=True,
                         format_func={"alto": "Dall'alto", "lato": "Di lato"}.get)
        elenco = [-1] + [int(i) for i in ordine]
        focus = k3.selectbox("Regione in evidenza", elenco,
                             format_func=lambda i: "Nessuna" if i < 0 else regioni["label"][i])
        cerchia = k4.checkbox("Cerchia le 8 regioni del cluster significativo", value=True)
        focus = None if focus < 0 else focus

        col_sx, col_dx = st.columns(2)
        for col, g, G, colore in ((col_sx, g_sx, A, gr.BLU), (col_dx, g_dx, B, gr.ARANCIO)):
            fig, n_conn = gr.cervello(regioni, G["freq"], G["grado"], soglia / 100, vista, focus,
                                      cluster if cerchia else None, colore, an.GRUPPI[g])
            col.plotly_chart(fig, key=f"cervello_{colore}")
            col.caption(f"{G['n']} soggetti, {n_conn} connessioni sopra soglia")

        if focus is not None:
            def migliori(G):
                f = G["freq"][focus].copy()
                f[focus] = -1
                return ", ".join(f"{regioni['label'][j]} ({f[j]:.0%})" for j in np.argsort(f)[::-1][:3])
            st.info(f"**{regioni['label'][focus]}**, rete {an.NOME_RETE[regioni['net'][focus]].lower()}. "
                    f"Grado medio: {A['grado'][focus]:.1f} a sinistra, {B['grado'][focus]:.1f} a destra. "
                    f"Collegamenti più frequenti a sinistra: {migliori(A)}. A destra: {migliori(B)}. "
                    "Se non vedi linee, abbassa la soglia.")
        else:
            st.caption("Ogni pallino è una regione: il colore indica la rete, la dimensione il grado medio nel gruppo. "
                       "Ogni linea è una connessione presente nei grafi di almeno la quota di soggetti scelta; "
                       "più è spessa, più è frequente. Passa il mouse su un pallino per il nome. "
                       "Per isolare una regione usa «Regione in evidenza».")
        st.markdown(" · ".join(f"<span style='color:{an.COLORE_RETE[r]}'>●</span> {an.NOME_RETE[r]}"
                               for r in an.RETI), unsafe_allow_html=True)


# ------------------------------------------------------------------ 2. matrici
with schede[1]:
    st.write("Righe e colonne sono ordinate per rete. Una cella scura vuol dire che la connessione compare nel "
             "grafo di molti soggetti del gruppo. Nella differenza, ambra = più frequente nel gruppo di "
             "destra, azzurro = più frequente nel gruppo di sinistra. I gruppi sono quelli scelti in alto.")
    diff = B["freq"] - A["freq"]
    m = float(np.abs(diff).max())
    scala_diff = gr.DIV
    m1, m2, m3 = st.columns(3)
    m1.plotly_chart(gr.matrice(A["freq"], ordine, regioni, an.GRUPPI[g_sx], gr.SEQ), key="mat_a")
    m2.plotly_chart(gr.matrice(B["freq"], ordine, regioni, an.GRUPPI[g_dx], gr.SEQ), key="mat_b")
    m3.plotly_chart(gr.matrice(diff, ordine, regioni, "Differenza, destra meno sinistra", scala_diff,
                               -m, m, "%{z:+.0%}"), key="mat_d")
    st.caption("Sono frequenze di connessioni nei grafi al 15%, non correlazioni medie. "
               "Passa il mouse su una cella per leggere le due regioni.")

# ------------------------------------------------------------------ 3. tra le reti
with schede[2]:
    st.write("Le 100 regioni appartengono a sette reti. Ogni cella è la quota media di connessioni presenti tra "
             "due reti (sulla diagonale, dentro la stessa rete). La terza tabella dà la differenza in punti "
             "percentuali. È un confronto descrittivo, senza test statistici.")
    bA, bB = an.blocchi_reti(A["freq"], regioni), an.blocchi_reti(B["freq"], regioni)
    r1, r2, r3 = st.columns(3)
    r1.plotly_chart(gr.blocchi(bA, an.GRUPPI[g_sx], gr.SEQ, 0, 0.6, lambda v: f"{v:.0%}"), key="blk_a")
    r2.plotly_chart(gr.blocchi(bB, an.GRUPPI[g_dx], gr.SEQ, 0, 0.6, lambda v: f"{v:.0%}"), key="blk_b")
    r3.plotly_chart(gr.blocchi(bB - bA, "Differenza, destra meno sinistra", scala_diff, -0.15, 0.15,
                               lambda v: f"{v * 100:+.0f}"), key="blk_d")
    st.caption("Vis visiva, Som somatomotoria, Att attenzione dorsale, Sal salienza e attenzione ventrale, "
               "Lim limbica, Con controllo, Def default mode.")

# ------------------------------------------------------------------ 4. intelligenza artificiale
with schede[3]:
    st.subheader("Le reti bastano a distinguere i gruppi?")
    st.write(
        "Un classificatore (regressione logistica) impara dalle connessioni di alcune persone e prova a indovinare "
        "il gruppo di quelle che non ha mai visto. Se indovina molto più del caso (50%), le reti contengono un "
        "segnale. Per sapere quanto sia «molto più del caso» la prova viene rifatta centinaia di volte con i "
        "gruppi mescolati a caso.")
    ricalcolato = "ia" in st.session_state
    ia = st.session_state["ia"] if ricalcolato else an.carica_ia()
    chiave = st.selectbox("Domanda", list(an.COMPITI), format_func=an.COMPITI.get)
    r = ia[chiave]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Il classificatore", f"{r['obs'] * 100:.0f}%")
    q2.metric("Il caso", "50%")
    q3.metric(f"p, su {r['nperm']} prove a caso", "< 0,001" if r["p"] < 0.001 else f"{r['p']:.3f}".replace(".", ","))
    q4.metric("Soggetti", f"{r['n']} ({r['n1']} e {r['n0']})")
    st.plotly_chart(gr.istogramma_permutazioni(r["null"], r["obs"]), key="hist")
    if ricalcolato:
        st.write(f"{r['obs'] * 100:.0f}% contro il 50% del caso, p = {r['p']:.3f}. "
                 "Per l'interpretazione vedi le note sotto: il confronto con i prosopagnosici non è corretto "
                 "per età e movimento.")
    else:
        st.write(VERDETTI[chiave])

    with st.expander("Rifai il calcolo adesso"):
        st.write("Rifà da zero le tre prove, con il numero di permutazioni scelto. Con 100 permutazioni servono "
                 "circa 20-30 secondi; i risultati possono cambiare un poco perché le permutazioni sono casuali.")
        n_perm = st.slider("Numero di permutazioni", 50, 500, 100, 50)
        if st.button("Calcola"):
            barra = st.progress(0.0, text="Calcolo in corso…")
            fatti = []
            def avanza(k):
                fatti.append(k)
                barra.progress(len(fatti) / 3, text=f"Fatte {len(fatti)} prove su 3")
            st.session_state["ia"] = an.calcola_ia(d["A"], d["soggetti"], n_perm, avanza)
            st.rerun()
        if ricalcolato and st.button("Torna ai risultati precalcolati"):
            del st.session_state["ia"]
            st.rerun()

    st.divider()
    st.subheader("La mappa dei soggetti")
    D, coord, spiegata = mappa(d["A"])
    st.write("Ogni punto è una persona; due punti vicini hanno reti simili. La distanza è il numero di connessioni "
             "che differiscono tra i due grafi, cioè la distanza di edit tra grafi con le stesse regioni.")
    colora = st.radio("Colore", ["visto", "dx"], horizontal=True,
                      format_func={"visto": "ha visto GoT oppure no", "dx": "controllo oppure prosopagnosico"}.get)
    st.plotly_chart(gr.mappa_soggetti(coord, d["soggetti"], colora), key="mappa")
    s = d["soggetti"]
    c = s["controllo"].to_numpy()
    fa, fb = an.distanze_per_gruppo(D[np.ix_(c, c)], s["visto"].to_numpy()[c])
    ga, gb = an.distanze_per_gruppo(D, c)
    st.caption(
        f"Due reti differiscono in media di {D[np.triu_indices(len(D), 1)].mean():.0f} connessioni su circa 742 "
        f"per rete. Tra i controlli, la distanza media è {fa:.0f} tra chi ha la stessa familiarità e {fb:.0f} tra "
        f"chi ha familiarità diversa: praticamente uguale. Tra controlli e prosopagnosici è {ga:.0f} dentro lo "
        f"stesso gruppo e {gb:.0f} tra gruppi diversi. Le due dimensioni della mappa spiegano solo il "
        f"{spiegata.sum() * 100:.1f}% delle differenze, quindi la mappa è una semplificazione.")
    st.caption("Il classificatore ha un'impostazione fissa per tutte le prove (validazione incrociata a 5 parti "
               "ripetuta 3 volte, accuratezza bilanciata) e non è corretto per movimento ed età.")

# ------------------------------------------------------------------ 5. misure
with schede[4]:
    st.write("Misure di rete calcolate da CONN su grafi con il 15% di connessioni più forti. "
             "Valori medi ± deviazione standard; le ultime colonne riportano il test di CONN tra i controlli "
             "che hanno visto la serie e quelli che non l'hanno vista.")
    tab = d["misure"]
    righe = []
    for chiave_m, nome in an.MISURE.items():
        riga = {"Misura": nome}
        for g in an.GRUPPI:
            v = tab.loc[tab["gruppo"] == g, chiave_m]
            riga[an.GRUPPI[g]] = f"{v.mean():.3f} ± {v.std():.3f}" if chiave_m != "Degree" else f"{v.mean():.2f}"
        t = conn["misure_conn"][chiave_m]
        riga["CONN: T"] = "non calcolabile" if t["T"] is None else f"{t['T']:.2f}".replace(".", ",")
        riga["CONN: p"] = "non calcolabile" if t["p"] is None else f"{t['p']:.2f}".replace(".", ",")
        righe.append(riga)
    st.dataframe(pd.DataFrame(righe), hide_index=True)
    st.caption("Il grado medio è uguale per tutti per costruzione: ogni grafo tiene lo stesso 15% di connessioni.")
    st.subheader("Ogni persona è un punto")
    scelta = st.selectbox("Misura", [k for k in an.MISURE if k != "Degree"], format_func=an.MISURE.get)
    st.plotly_chart(gr.punti_per_gruppo(tab, scelta, an.MISURE[scelta]), key="punti")
    st.caption("CF controlli che hanno visto GoT, CU controlli che non l'hanno visto, DF prosopagnosici che "
               "l'hanno visto, DU prosopagnosici che non l'hanno visto. I gruppi si sovrappongono molto.")

# ------------------------------------------------------------------ 6. risultati
with schede[5]:
    st.subheader("Confronti di connettività")
    st.dataframe(pd.DataFrame(conn["contrasti"]), hide_index=True)
    st.subheader("Le regioni del cluster principale")
    def nomi(lista):
        return ", ".join(f"{regioni['label'][i - 1]}" for i in lista)
    st.write(f"**Da una parte:** {nomi(conn['cluster_principale']['sinistra'])}.")
    st.write(f"**Dall'altra:** {nomi(conn['cluster_principale']['destra'])}.")
    st.caption("In queste connessioni i controlli che hanno visto la serie hanno una correlazione più alta.")
    st.subheader("Qualità dei dati")
    q = conn["qualita"]
    st.dataframe(pd.DataFrame([
        {"Punteggio": "Validità (DV)", "Cosa misura": "se le correlazioni sono state distorte dal rumore",
         "Valore": f"{q['DV']}%", "Guida del corso": f"{q['guida']['DV']}%"},
        {"Punteggio": "Qualità (DQ)", "Cosa misura": "quanto il movimento influenza ancora le correlazioni",
         "Valore": f"{q['DQ']}%", "Guida del corso": f"{q['guida']['DQ']}%"},
        {"Punteggio": "Sensibilità (DS)", "Cosa misura": "se il campione è abbastanza omogeneo",
         "Valore": f"{q['DS']:.0f}% ({q['n_DS']} soggetti)",
         "Guida del corso": f"{q['guida']['DS']:.0f}% ({q['guida']['n_DS']} soggetti)"},
    ]), hide_index=True)
    st.caption(f"{q['mov_non_corretto']}% delle connessioni resta legato al movimento prima della correzione per "
               f"confronti multipli, e {q['mov_fdr']}% dopo.")
    st.subheader("Limiti")
    for t in LIMITI:
        st.markdown(f"- {t}")

# ------------------------------------------------------------------ 7. domande
with schede[6]:
    st.write("Risposte scritte in anticipo alle domande più probabili. Funzionano senza internet.")
    for domanda, risposta in DOMANDE:
        with st.expander(domanda):
            st.write(risposta)

# ------------------------------------------------------------------ 8. metodo e crediti
with schede[7]:
    st.subheader("Come sono stati ottenuti i dati")
    st.write("Dataset pubblico OpenNeuro ds004848: 73 persone guardano un filmato di 12 minuti e 58 secondi con "
             "scene di Game of Thrones; il progetto ne usa 72 (escluso un prosopagnosico a cui mancavano file). "
             "I gruppi sono 23 controlli e 13 prosopagnosici che hanno visto la serie, 22 controlli e 14 "
             "prosopagnosici che non l'hanno vista. Software: CONN 25.b, SPM25, MATLAB R2026b.")
    for i, p in enumerate(PASSI, 1):
        st.markdown(f"{i}. {p}")
    st.caption("Da confermare con il pulsante Describe Methods di CONN: la correzione dei tempi di acquisizione "
               "delle fette e le soglie usate per i volumi anomali.")
    st.subheader("Come è fatta questa app")
    st.markdown(
        "- `analisi.py` legge i file della cartella `dati` e fa i calcoli (frequenze dei gruppi, misure, "
        "classificatore, distanze tra soggetti).\n"
        "- `grafici.py` disegna i grafici piatti.\n"
        "- `cervello3d.py` costruisce i cervelli in 3D (Plotly, senza internet).\n"
        "- `app.py` costruisce la pagina.\n"
        "- La cartella `dati` contiene i file esportati da CONN e le statistiche copiate dalle sue schermate.")
    st.subheader("Fonti")
    st.markdown(
        "- Noad, Watson e Andrews (2024), *Cerebral Cortex*: lo studio da cui vengono i dati.\n"
        "- Schaefer et al. (2018): atlante a 100 regioni e 7 reti; le coordinate sono i centroidi pubblicati "
        "con l'atlante.\n"
        "- Superficie del cervello: fsaverage5 (FreeSurfer), distribuita con la libreria nilearn.\n"
        "- CONN toolbox, SPM, scikit-learn, Plotly, Streamlit.")
    st.subheader("Uso di strumenti di intelligenza artificiale")
    st.info(DICHIARAZIONE_IA)

st.caption("Progetto universitario · risultati esplorativi")
