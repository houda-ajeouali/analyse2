# Audit Final du Projet — Mobility Insights Casablanca–Settat (v1.0.0-rc)

> Audit complet conduit sur l'ensemble du dépôt (`62` fichiers Python, `14` pages Streamlit, `12` couches GeoJSON, dataset consolidé `6 724 × 48`) sur la branche `feature/final-project-release`.

## 1. Synthèse de l'audit structurel & sécurité

| Domaine vérifié | Résultat mesuré | Statut |
| --- | --- | --- |
| Syntaxe Python (AST sur 62 fichiers) | 0 erreur de syntaxe | Validé |
| Chemins locaux Windows codés en dur | 0 occurrence | Validé |
| Vulnérabilités (`eval`/`exec`, secrets codés en dur) | 0 occurrence | Validé |
| Immutabilité & intégrité CSV (`mobilite_casa_settat_final.csv`) | `6 724 × 48`, 0 doublon, 0 infini, 0 valeur négative inattendue | Validé |
| Part non directe (Mixte + Interpolée + Estimée) | **6 262 / 6 724 = 93,13 %** (`6,87 %` officielle directe / calculée) | Vérifié et affiché |
| Couches géographiques OSM vérifiées (`data/geographic/`) | 12 GeoJSON valides (WGS84), 9 provinces, 33 zones mappées | Validé |

## 2. Anomalies identifiées et résolues par niveau de sévérité

### Sévérité Critique
1. **Écart de numérotation navigation (01–09 puis 12–16) & entrées réservées (`10`, `11`)** :
   - *Résolution* : suppression de `RESERVED_FUTURE_MODULES` dans `ui/navigation.py`, renumérotation cohérente et continue de `01` à `14` sur l'ensemble des pages, titres, fils d'Ariane, tests et documentation.

### Sévérité Élevée
2. **Transparence du nommage du modèle Gradient Boosting (`src/forecasting/models.py`)** :
   - *Constat* : le libellé affichait `"XGBoost / GBDT Regressor"` même lorsque la bibliothèque native `xgboost` n'était pas installée.
   - *Résolution* : libellé dynamique strict — `"GBDT régularisé L2 (NumPy/SciPy)"` par défaut, `"XGBoost Regressor (natif)"` uniquement si `xgboost` est réellement importé.
3. **Pureté de calibration des intervalles de prévision (`src/forecasting/backtesting.py`)** :
   - *Constat* : l'échelle d'incertitude future `sigma_fut` concaténait les résidus du jeu Test final.
   - *Résolution* : `sigma_fut` calibré exclusivement sur les résidus pré-test du backtesting à origine glissante et en échantillon ; le jeu de Test final reste 100 % intact. Test automatisé anti-leakage ajouté (`test_interval_calibration_and_model_naming_integrity`).
4. **Sélection de modèle sensible à une fenêtre de validation unique (`src/forecasting/evaluation.py`) — règle historique remplacée** :
   - *Constat initial* : un score composite mélangeait Validation et backtesting non imbriqué, ce qui surestimait l'indépendance des folds.
   - *Correction sur la branche d'audit* : la sélection utilise maintenant exclusivement la métrique Validation et la parcimonie. Les hyperparamètres sont retunés dans chaque origine du backtesting ; les métriques Test ne participent jamais à la sélection.

### Sévérité Moyenne
5. **Re-entraînement involontaire des modèles sur interactions secondaires (`pages/forecasting.py`)** :
   - *Résolution* : regroupement des paramètres de prévision dans un formulaire explicite (`st.form`) avec bouton `"Lancer / Actualiser les prévisions"` et mise en cache `@st.cache_data`.
6. **Affichage des prédictions de Validation (`src/forecasting/visualization.py`)** :
   - *Résolution* : ajout de la courbe distincte « Prédiction Validation » (pointillés prune) à côté des prédictions Test (ambre) et futures (teal + IC 80/95 %).
7. **Absence de pipeline CI/CD et de préparation cloud** :
   - *Résolution* : ajout de `.github/workflows/ci.yml` (Python 3.11/3.12 natif), configuration `.streamlit/config.toml` et bornage mémoire des caches `@st.cache_data` pour déploiement direct sur Streamlit Community Cloud.
8. **Page 10 (`Synthèse analytique et recommandations`) limitée aux constats descriptifs** :
   - *Résolution* : intégration transversale des indicateurs SIG, des résultats prédictifs (IPC 100 % officiel & Tramway) et d'un tableau exportable de recommandations fondées sur règles transparentes.

### Sévérité Faible (Limites documentées)
9. **Politique Windows Application Control** : certains binaires Cython tiers (`statsmodels._stl`, `statsmodels._conventional`, `scikit-learn`, `xgboost`) peuvent être bloqués sur postes Windows restrictifs ; des implémentations exactes NumPy/SciPy garantissent un fonctionnement continu sans dégradation.
10. **Limites Streamlit natives** : en-têtes longs de catégories dans la sidebar fixe (`~300 px`) et défilement des barres d'onglets sur écrans étroits.


## Addendum — audit forecasting sur la branche d'audit (21 décembre 2026)

Ce rapport historique décrit l'état de la branche `feature/final-project-release` au moment de sa rédaction. Les règles de sélection de modèles décrites au point 4 ne représentent plus le protocole de la branche `audit/data-provenance-clarity` : le score composite Validation/Backtesting a été retiré, la sélection utilise Validation uniquement, et le backtesting du pipeline retune désormais les hyperparamètres dans chaque origine avec une validation interne chronologique. Les détails et limites à jour figurent dans `docs/FORECASTING_METHODOLOGY.md` et `reports/DATA_PROVENANCE_AUDIT.md`.

Le Test final demeure une évaluation post-sélection ; il n'est utilisé ni pour choisir le modèle ni pour régler ses hyperparamètres.
