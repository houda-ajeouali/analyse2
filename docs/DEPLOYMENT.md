# Guide d'Installation et de Déploiement — Mobility Insights Casablanca–Settat

Application **100 % Python natif & Streamlit**, légère, portable et déployable directement depuis GitHub sur **Streamlit Community Cloud** sans aucune infrastructure supplémentaire.

---

## 1. Installation et exécution locale

### Prérequis
- Python **3.11** ou **3.12**
- `pip` à jour

### Windows (PowerShell)
```powershell
git clone https://github.com/houda-ajeouali/analyse2.git
cd analyse2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

### Linux / macOS
```bash
git clone https://github.com/houda-ajeouali/analyse2.git
cd analyse2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

L'application est accessible localement sur `http://localhost:8501`.

---

## 2. Déploiement sur Streamlit Community Cloud

1. Pousser la branche validée sur GitHub : `https://github.com/houda-ajeouali/analyse2`.
2. Se connecter à [share.streamlit.io](https://share.streamlit.io) et cliquer sur **Create app** / **New app**.
3. Renseigner les paramètres suivants :
   - **Repository** : `houda-ajeouali/analyse2`
   - **Branch** : `audit/data-provenance-clarity` pour tester cette branche ; utiliser `main` uniquement après sa validation et sa fusion.
   - **Main file path** : `app.py`
   - **Python version** : `3.12`
4. Déployer. Streamlit Community Cloud installe automatiquement `requirements.txt` et applique `.streamlit/config.toml`.

### Vérification de compatibilité Cloud
- **Chemins relatifs portables** : tous les chemins utilisent `pathlib.Path(__file__).resolve()` (compatibles Windows et Linux, zéro chemin local codé en dur).
- **Données embarquées** : `mobilite_casa_settat_final.csv` et les 12 couches `data/geographic/*.geojson` sont inclus directement dans le dépôt (aucun appel API externe au runtime).
- **Gestion mémoire & cache** : les caches coûteux (`pages/forecasting.py`, `src/statistical_dashboard.py`) utilisent `max_entries` bornés et l'exécution paresseuse par page + formulaire explicite `st.form` sur la Page 09 pour rester largement sous le plafond RAM de Streamlit Community Cloud.
- **Secrets** : aucun secret ni clé API n'est requis ; `.streamlit/secrets.toml` et `.env` sont exclus par `.gitignore`.

---

## 3. Tests automatisés & Intégration Continue (GitHub Actions)

### Exécution locale des tests
```bash
python -m pytest tests/ -v
```

### Pipeline CI natif Python (`.github/workflows/ci.yml`)
Exécuté automatiquement sur chaque `push` et `pull_request` (Ubuntu + Python 3.11 & 3.12) :
1. Installation des dépendances de test et d'exécution via `requirements-dev.txt`.
2. Vérification AST de tous les fichiers Python.
3. Contrôle d'intégrité du dataset CSV (`6 724 × 48`, 0 doublon).
4. Exécution de la suite `pytest` (217 tests lors de la dernière exécution locale rapportée) avec rapport de couverture (`--cov=src --cov=ui`).
5. Smoke test d'importation (14 pages, 12 couches SIG, audit prédictif).

---

## 4. Dépannage (Troubleshooting)

- **Commande `streamlit` bloquée sur Windows** : utiliser systématiquement `python -m streamlit run app.py` et `python -m pytest tests/ -v`.
- **Politique Windows Application Control sur certaines DLL Cython** : les moteurs statistiques et prédictifs basculent automatiquement sur des implémentations mathématiques exactes NumPy/SciPy (sans impact fonctionnel).
- **Port `8501` déjà occupé** : lancer `python -m streamlit run app.py --server.port 8502`.
- **Cache périmé après mise à jour locale** : appuyer sur la touche `C` dans Streamlit ou utiliser le menu *Clear cache*.
