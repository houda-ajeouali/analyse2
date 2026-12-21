# Mise à jour QA — 21 décembre 2026

> Dernière exécution complète rapportée localement le 21/12/2026, après régénération des métadonnées : **217 passed, 0 failed, 25 warnings**, couverture globale **67 %**, durée **163,62 s**. Les 25 avertissements restent à classifier à partir du détail `pytest -ra` ; ils ne sont pas assimilés à des échecs. Aucun résultat GitHub Actions n'est revendiqué : aucune exécution `push` n'a été retournée pour le commit audité.

Les deux nouveaux tests ajoutés vérifient les ancres RGPH 2014/2024 contre les tableaux HCP et empêchent les lacunes de 48/60 mois d'être présentées comme directement validées.

---
# Résultats de la Suite de Tests Automatisés — Mobility Insights v1.1.0

> **Commande exécutée :** `python -m pytest tests/ -v`  
> **Date d'exécution :** 2026-12-15 · **Environnement :** Python 3.12.10 · Pytest 9.2.0  
> **Verdict :** **67 passed, 0 failed, 0 skipped** · **Durée totale :** `12,15 s`

---

## 1. Couverture par module de tests (11 modules)

| Module de test | Tests | Statut | Périmètre vérifié |
| --- | --- | --- | --- |
| `tests/test_reconstruction.py` | **12** | **12 PASSED** | Empreinte SHA-256 consolidée (`af24a1f1...`), architecture dataset unique (absence CSV candidat & `load_candidate_dataset`), préservation bit-à-bit des 462 obs. officielles vs archive v1.0.0 (`319a5149...`), 0 modification `Taux_Saturation_Pct`, 0 violation physique/entière/TCSP/géo, Hamilton, Denton–Cholette, TMJA pondéré, Chow–Lin, Kalman RTS, incertitude calibrée, alignement fin d'année en backtesting |
| `tests/test_geographic_data.py` | **10** | **10 PASSED** | Validité GeoJSON/WGS84 des 12 couches, 9 provinces, registre des sources OSM, mapping canonique des 33 zones, filtrage temporel pré-ouverture, jointures, anti-double comptage, tampons 400/500/800 m, rendu Folium |
| `tests/test_statistical_validation.py` | **8** | **8 PASSED** | Intégrité du dataset consolidé, détection macro broadcast, exclusion TCSP/national, compatibilité de paires, variables constantes, saisonnalité reconstruite, anomalie `PIB_Regional_MDH`, colonnes bool/datetime |
| `tests/test_forecasting.py` | **6** | **6 PASSED** | Éligibilité des séries & garde-fous, zéro data leakage dans les features causales, 10 modèles sur signal contrôlé, métriques & intervalles, pipeline complet sur CSV réel, calibration pré-test & nommage honnête GBDT |
| `tests/test_correlation_analysis.py` | **5** | **5 PASSED** | Pearson/Spearman/Kendall contrôlés, détection de corrélations fallacieuses, corrélation partielle, cross-corrélation décalée, correction FDR Benjamini–Hochberg |
| `tests/test_descriptive_statistics.py` | **5** | **5 PASSED** | Statistiques descriptives contrôlées, moyenne pondérée & CV négatif, séries constantes/vides, ECDF/KDE, comparaisons par groupe |
| `tests/test_time_series_analysis.py` | **5** | **5 PASSED** | CAGR & décomposition STL contrôlée, blocage STL sur Busway court, non-sommation de stocks, ACF/PACF/ADF/KPSS/ruptures, profil saisonnier |
| `tests/test_ui_redesign.py` | **5** | **5 PASSED** | Structure exacte des 14 pages (`01`–`14`) sans pages futures vides, design tokens & CSS, filtres partagés, formatage/thème Plotly, préservation analytique |
| `tests/test_hypothesis_testing.py` | **4** | **4 PASSED** | Sélection automatique Student/Welch/Mann–Whitney, tests appariés & petits échantillons, ANOVA/Kruskal–Wallis, Chi² |
| `tests/test_regression_analysis.py` | **3** | **3 PASSED** | Récupération OLS exacte & validation chronologique, VIF & autocorrélation résiduelle, modèles robuste/Ridge/Lasso/polynomial |
| `tests/test_statistical_reliability.py` | **4** | **4 PASSED** | Reproductibilité block bootstrap, filtrage 3 modes de fiabilité, ACP/clustering provincial sans duplication mensuelle, insights automatisés |
| **TOTAL** | **67** | **67 PASSED (100 %)** | **0 échec · 0 test ignoré** |

---

## 2. Note sur la couverture de code (`pytest-cov`)

- En local sur cet environnement Windows, le plugin `pytest-cov` n'est pas installé (`pytest_cov_installed: False`), donc aucun pourcentage de couverture ligne-par-ligne n'est inventé ici.
- Le workflow GitHub Actions (`.github/workflows/ci.yml`) installe explicitement `pytest-cov` et exécute `python -m pytest tests/ -v --cov=src --cov=ui --cov-report=term-missing` sur Python 3.11 et 3.12 à chaque `push` / `pull_request`.
