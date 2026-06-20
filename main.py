import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ============================================================
# CONFIGURATION DE LA PAGE
# ============================================================
st.set_page_config(
    page_title="Survie BCG — Premiers-nés du Cameroun",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PALETTE & TOKENS
# ============================================================
INK       = "#0F3640"   # pétrole profond — confiance, texte principal
PAPER     = "#F3EFE6"   # papier crème — fond
PAPER_2   = "#E8E1D2"   # crème plus soutenu — cartes
CLAY      = "#C9602B"   # terracotta — alerte / retard
SAGE      = "#4A8B7C"   # vert sauge — vaccination / favorable
STONE     = "#8A8275"   # gris chaud — texte secondaire
LINE      = "#D8D0BD"   # lignes / bordures

# ============================================================
# STYLE PERSONNALISÉ
# ============================================================
st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    .stApp {{
        background-color: {PAPER};
    }}

    /* ---------- En-tête / hero ---------- */
    .hero {{
        background: linear-gradient(135deg, {INK} 0%, #163E4A 60%, #1B4A57 100%);
        border-radius: 18px;
        padding: 2.6rem 2.8rem 2.2rem 2.8rem;
        margin-bottom: 1.8rem;
        position: relative;
        overflow: hidden;
        border: 1px solid #0A2730;
    }}
    .hero-eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 0.72rem;
        color: {SAGE};
        font-weight: 500;
    }}
    .hero h1 {{
        font-family: 'Fraunces', serif;
        font-weight: 600;
        font-size: 2.6rem;
        color: #FBF8F2;
        margin: 0.35rem 0 0.6rem 0;
        line-height: 1.08;
        letter-spacing: -0.01em;
    }}
    .hero p {{
        color: #C9D6D3;
        font-size: 1.02rem;
        max-width: 640px;
        line-height: 1.55;
        margin: 0;
    }}
    .hero-tag {{
        display: inline-block;
        margin-top: 1.1rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #9FC9BD;
        border: 1px solid rgba(159,201,189,0.35);
        border-radius: 100px;
        padding: 0.3rem 0.85rem;
        background: rgba(74,139,124,0.08);
    }}

    /* ---------- Titres de section ---------- */
    h2, h3 {{
        font-family: 'Fraunces', serif;
        color: {INK} !important;
        font-weight: 600;
        letter-spacing: -0.01em;
    }}
    .section-label {{
        font-family: 'JetBrains Mono', monospace;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.7rem;
        color: {CLAY};
        font-weight: 600;
        margin-bottom: -0.3rem;
        display: block;
    }}

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {{
        background-color: {INK};
        border-right: 1px solid #0A2730;
    }}
    section[data-testid="stSidebar"] * {{
        color: #EDEAE0 !important;
    }}
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stRadio label {{
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9FC9BD !important;
        font-weight: 500;
    }}
    section[data-testid="stSidebar"] h2 {{
        color: #FBF8F2 !important;
        font-size: 1.3rem;
    }}
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: #8FA8A3 !important;
    }}
    div[data-baseweb="select"] > div {{
        background-color: #163E4A !important;
        border-color: #2A5A66 !important;
        border-radius: 8px !important;
    }}
    section[data-testid="stSidebar"] hr {{
        border-color: #2A5A66 !important;
    }}

    /* ---------- Boutons ---------- */
    .stButton button {{
        background-color: {CLAY};
        color: #FBF8F2;
        border-radius: 9px;
        padding: 0.65em 1.4em;
        font-weight: 600;
        font-size: 0.92rem;
        border: none;
        width: 100%;
        transition: background-color 0.15s ease;
    }}
    .stButton button:hover {{
        background-color: #A84F23;
        color: #FBF8F2;
    }}

    /* ---------- Cartes de résultat (st.container border=True, key=...) ---------- */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-radius: 14px !important;
    }}
    .st-key-carte_random_survival_forest > div,
    .st-key-carte_gradient_boosting_survival > div {{
        background-color: #FFFFFF;
        border: 1px solid {LINE} !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 2px rgba(15,54,64,0.04);
    }}
    .result-card-header {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {STONE};
        margin-bottom: 0.5rem;
        display: block;
    }}
    div[data-testid="stMetricValue"] {{
        color: {INK} !important;
        font-family: 'Fraunces', serif;
        font-weight: 600;
        font-size: 1.9rem !important;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {STONE} !important;
        font-family: 'Inter', sans-serif;
        font-size: 0.8rem !important;
    }}

    /* ---------- Bloc d'attente / empty state ---------- */
    .empty-state {{
        background: {PAPER_2};
        border: 1px dashed {STONE};
        border-radius: 16px;
        text-align: center;
        padding: 3.2rem 2rem;
        color: {STONE};
        font-size: 1rem;
    }}
    .empty-state b {{ color: {INK}; }}

    /* ---------- Interprétation ---------- */
    .interp-line {{
        background: #FFFFFF;
        border-left: 3px solid {SAGE};
        border-radius: 0 10px 10px 0;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.6rem;
        font-size: 0.94rem;
        color: {INK};
        line-height: 1.5;
    }}

    /* ---------- Footer ---------- */
    .footer-note {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: {STONE};
        text-align: center;
        letter-spacing: 0.02em;
    }}

    [data-testid="stCaptionContainer"] {{
        color: {STONE} !important;
    }}

    div[data-testid="stAlert"] {{
        background-color: {PAPER_2};
        border-radius: 10px;
        color: {INK};
    }}

    div[data-testid="stExpander"] {{
        border-color: {LINE} !important;
        border-radius: 10px !important;
    }}
    </style>
""", unsafe_allow_html=True)

# ============================================================
# CHARGEMENT DES MODÈLES (en cache pour ne pas recharger à chaque clic)
# ============================================================
@st.cache_resource
def charger_modeles():
    rsf = joblib.load("modele_rsf_bcg.pkl")
    gbsa = joblib.load("modele_gbsa_bcg.pkl")
    colonnes = joblib.load("colonnes_modele_bcg.pkl")
    return rsf, gbsa, colonnes

try:
    rsf, gbsa, colonnes_modele = charger_modeles()
    modeles_charges = True
except FileNotFoundError:
    modeles_charges = False

# ============================================================
# HERO
# ============================================================
st.markdown(f"""
    <div class="hero">
        <span class="hero-eyebrow">EDS-MICS Cameroun 2018 · Fichier Enfants (KR)</span>
        <h1>Le premier vaccin,<br>combien de temps pour l'atteindre&nbsp;?</h1>
        <p>Estimation du délai d'accès au BCG chez les enfants premiers-nés, à partir
        de deux modèles d'apprentissage statistique entraînés sur l'enquête démographique
        et de santé du Cameroun.</p>
        <span class="hero-tag">Random Survival Forest · Gradient Boosting Survival</span>
    </div>
""", unsafe_allow_html=True)

if not modeles_charges:
    st.error(
        "Fichiers modèles introuvables. Placez **modele_rsf_bcg.pkl**, "
        "**modele_gbsa_bcg.pkl** et **colonnes_modele_bcg.pkl** dans le même "
        "dossier que ce script avant de lancer l'application."
    )
    st.stop()

# ============================================================
# BARRE LATÉRALE — FORMULAIRE DE SAISIE
# ============================================================
with st.sidebar:
    st.markdown("<span style='font-family:JetBrains Mono, monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#4A8B7C;'>Profil simulé</span>", unsafe_allow_html=True)
    st.header("L'enfant")
    st.caption("Renseignez les caractéristiques pour estimer le délai de vaccination.")

    milieu = st.selectbox("Milieu de résidence", ["Urbain", "Rural"])

    region = st.selectbox(
        "Région",
        ["Adamaoua", "Centre", "Douala", "Est", "Extrême-Nord", "Littoral",
         "Nord", "Nord-Ouest", "Ouest", "Sud", "Sud-Ouest", "Yaoundé"]
    )

    education = st.selectbox(
        "Niveau d'éducation de la mère",
        ["Aucune", "Primaire", "Secondaire", "Supérieur"]
    )

    richesse = st.selectbox(
        "Indice de richesse du ménage",
        ["Très pauvre", "Pauvre", "Moyen", "Riche", "Très riche"]
    )

    st.divider()

    modele_choisi = st.radio(
        "Modèle à utiliser",
        ["Random Survival Forest", "Gradient Boosting Survival", "Comparer les deux"],
        index=2
    )

    horizon_mois = st.slider("Horizon d'observation (mois)", 6, 36, 24)

    st.divider()
    lancer = st.button("Estimer le délai de vaccination", use_container_width=True)

# ============================================================
# FONCTION — Construire le vecteur d'entrée aligné sur les colonnes du modèle
# ============================================================
def construire_profil(milieu, region, education, richesse, colonnes_ref):
    profil_brut = pd.DataFrame([{
        "milieu": milieu,
        "region": region,
        "education": education,
        "richesse": richesse
    }])
    profil_dummies = pd.get_dummies(profil_brut)

    # Réaligner sur les colonnes utilisées à l'entraînement (ajoute les colonnes manquantes à 0)
    profil_final = profil_dummies.reindex(columns=colonnes_ref, fill_value=0)
    return profil_final

# ============================================================
# FONCTION — Indicateurs clés à partir d'une fonction de survie
# ============================================================
def extraire_indicateurs(fn, horizon):
    x = fn.x
    y = fn(x)
    proba_horizon = float(np.interp(horizon, x, y))
    sous_50 = x[y <= 0.5]
    mediane = float(sous_50[0]) if len(sous_50) > 0 else None
    return proba_horizon, mediane

# ============================================================
# CORPS PRINCIPAL — RÉSULTATS
# ============================================================
if lancer:
    profil_input = construire_profil(milieu, region, education, richesse, colonnes_modele)

    resultats = {}
    if modele_choisi in ["Random Survival Forest", "Comparer les deux"]:
        fn_rsf = list(rsf.predict_survival_function(profil_input))[0]
        resultats["Random Survival Forest"] = fn_rsf
    if modele_choisi in ["Gradient Boosting Survival", "Comparer les deux"]:
        fn_gbsa = list(gbsa.predict_survival_function(profil_input))[0]
        resultats["Gradient Boosting Survival"] = fn_gbsa

    # ---------- Cartes de résumé ----------
    st.markdown("<span class='section-label'>Résultat</span>", unsafe_allow_html=True)
    st.markdown("### Estimation du délai")
    cols_metric = st.columns(len(resultats))

    couleurs = {"Random Survival Forest": INK, "Gradient Boosting Survival": CLAY}

    for col, (nom_modele, fn) in zip(cols_metric, resultats.items()):
        proba_h, mediane = extraire_indicateurs(fn, horizon_mois)
        cle = "carte_" + nom_modele.lower().replace(" ", "_")
        with col:
            with st.container(border=True, key=cle):
                st.markdown(f"<span class='result-card-header'>{nom_modele}</span>", unsafe_allow_html=True)
                if mediane is not None:
                    st.metric("Délai médian estimé", f"{mediane:.1f} mois")
                else:
                    st.metric("Délai médian estimé", "Non atteint")
                st.metric(
                    f"Non vacciné à {horizon_mois} mois",
                    f"{proba_h*100:.1f} %"
                )

    st.write("")

    # ---------- Graphique des courbes de survie ----------
    st.markdown("<span class='section-label'>Visualisation</span>", unsafe_allow_html=True)
    st.markdown("### Courbe de survie estimée")
    st.caption("Probabilité que l'enfant ne soit *pas encore* vacciné, à mesure que le temps passe.")

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.2, 5), dpi=160)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    for nom_modele, fn in resultats.items():
        ax.step(fn.x, fn(fn.x), where="post", linewidth=2.8,
                color=couleurs[nom_modele], label=nom_modele, solid_capstyle="round")

    ax.axhline(0.5, color=STONE, linestyle=":", linewidth=1, alpha=0.7)
    ax.axvline(horizon_mois, color=STONE, linestyle=":", linewidth=1, alpha=0.7)
    ax.text(horizon_mois + 0.4, 0.97, f"{horizon_mois} mois", fontsize=8.5, color=STONE)
    ax.text(0.4, 0.52, "seuil médian", fontsize=8.5, color=STONE)

    ax.set_xlabel("Temps depuis la naissance (mois)", color=INK, fontsize=10.5)
    ax.set_ylabel("Probabilité de ne pas encore être vacciné", color=INK, fontsize=10.5)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{milieu} · {region} · mère niveau {education.lower()} · ménage {richesse.lower()}",
                 fontsize=10.5, color=STONE, loc="left", pad=12)
    ax.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LINE)
    ax.tick_params(colors=STONE, labelsize=9)
    ax.grid(axis="y", alpha=0.25, color=LINE)
    ax.set_axisbelow(True)

    st.pyplot(fig)

    # ---------- Interprétation textuelle ----------
    st.markdown("<span class='section-label'>Lecture</span>", unsafe_allow_html=True)
    st.markdown("### Ce que cela signifie")
    for nom_modele, fn in resultats.items():
        proba_h, mediane = extraire_indicateurs(fn, horizon_mois)
        if mediane is not None:
            texte_mediane = f"reçoit généralement son BCG vers <b>{mediane:.1f} mois</b>"
        else:
            texte_mediane = "n'atteint pas 50&nbsp;% de probabilité de vaccination sur l'horizon observé — risque élevé de retard prolongé"
        st.markdown(
            f"<div class='interp-line'><b>{nom_modele}</b> — un enfant de ce profil {texte_mediane}. "
            f"À {horizon_mois} mois, le modèle estime à <b>{proba_h*100:.1f}&nbsp;%</b> "
            f"la probabilité qu'il ne soit toujours pas vacciné.</div>",
            unsafe_allow_html=True
        )

    st.info(
        "Ces estimations sont produites par des modèles statistiques entraînés sur "
        "l'EDS-MICS Cameroun 2018 et ne remplacent pas un avis médical. Elles illustrent "
        "des tendances de population, pas une prédiction individuelle certaine."
    )

else:
    st.markdown(
        "<div class='empty-state'>"
        "Renseignez le profil de l'enfant dans le menu latéral, puis lancez "
        "<b>Estimer le délai de vaccination</b> pour voir apparaître la courbe de survie."
        "</div>",
        unsafe_allow_html=True
    )

# ============================================================
# PIED DE PAGE
# ============================================================
st.divider()
st.markdown(
    "<p class='footer-note'>RANDOM SURVIVAL FOREST · GRADIENT BOOSTING SURVIVAL ANALYSIS (scikit-survival)"
    "&nbsp;&nbsp;·&nbsp;&nbsp;SOURCE : EDS-MICS CAMEROUN 2018, FICHIER ENFANTS (KR)"
    "&nbsp;&nbsp;·&nbsp;&nbsp;POPULATION : PREMIERS-NÉS</p>",
    unsafe_allow_html=True
)