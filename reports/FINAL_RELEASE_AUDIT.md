# Audit Final de Publication — Mobility Insights Casablanca–Settat v1.1.0

> **Date d'audit :** 2026-12-15 · **Branche :** `feature/final-consolidated-release`  
> **Verdict global :** **PRÊT POUR VALIDATION UTILISATEUR & PUBLICATION v1.1.0** (tous les critères critiques locaux sont `PASSED` ; la seule case `NOT VERIFIED` correspond à l'exécution distante GitHub Actions qui ne s'exécutera qu'après votre autorisation de `push`).

---

## Grille complète d'acceptation (24 critères — Phase 19)

| # | Critère d'acceptation | Statut | Preuve vérifiée |
| --- | --- | --- | --- |
| 1 | Un seul jeu de données de production faisant foi (`mobilite_casa_settat_final.csv`) | **PASSED** | CSV candidat temporaire supprimé (`git rm`), `load_candidate_dataset` supprimé, SHA-256 `af24a1f1e5bcd97c3cb699017d8cb8118a42811c4a5f897a85e6e6fb2ed33706`. |
| 2 | 6 724 clés d'observation uniques préservées | **PASSED** | `shape = (6724, 48)`, `0` doublon exact, `0` doublon `(Date, Segment, Zone)`. |
| 3 | 48 colonnes exactes (noms, ordre, types) préservées | **PASSED** | Vérifié dans `tests/test_reconstruction.py::test_schema_and_observation_keys_intact`. |
| 4 | Observations officielles vérifiées strictement inchangées | **PASSED** | `462 / 462` lignes (`420 Reelle_Officielle` + `42 Calculee_Donnees_Reelles`) bit-à-bit identiques à l'archive v1.0.0 (`319a5149...`). |
| 5 | Modifications de reconstruction scientifiquement justifiées | **PASSED** | Consolidation sélective : 5 groupes directement validés/réconciliés acceptés (`3 799` cellules primaires) ; 4 transferts non validés (`Tramway 2013–2024`, `A3–A31`, `ADM`, `ONCF National`, `209` saturations) rejetés. |
| 6 | Provenance précise au niveau ligne et indicateur | **PASSED** | `data/reconstruction/reconstruction_metadata.csv` (`15 929` cellules, 0 doublon) + `reconstruction_change_log.csv` (`3 799` lignes). |
| 7 | KPI dépendants recalculés sans incohérence | **PASSED** | `Usagers_Jour` (248), `Indice_Base100` (91), `Variation_Mensuelle_Pct` (2 019), `Variation_Annuelle_Pct` (1 961) synchronisés ; `0` `Inf`, `0` division par zéro. |
| 8 | Réconciliation historique (annuelle, géographique, TCSP) | **PASSED** | `Securite_Routiere` : `0` somme non entière (vs 91), écart géo `0,0` (vs `0,4`) ; TCSP 2025 : écart mensuel `0,0` (vs `520`). |
| 9 | Aucune valeur physique invalide | **PASSED** | `0` décimale sur comptage entier (vs `1 490`), `0` négatif, `0` hors bornes `%`, `0` violation pré-ouverture. |
| 10 | Aucune revendication d'authenticité infondée | **PASSED** | Taux d'authenticité strictement inchangé à **6,87 %** avant et après consolidation ; limitation de 93,13 % affichée partout. |
| 11 | Exactement 14 pages fonctionnelles en 5 catégories | **PASSED** | Pages `01` à `14` vérifiées en navigateur réel (`0` exception Streamlit, `0` page vide/future). |
| 12 | Analyse statistique validée sur le dataset consolidé | **PASSED** | 5 pôles fonctionnels, `29` tests statistiques réussis, sensibilité documentée (`Accidents vs Décès` : `r = +0,824 → -0,256`). |
| 13 | Analyse prédictive validée sans détérioration | **PASSED** | `IPC Casa` `0,901`, `Tramway` `2,798 → 1,488`, `A3–A31` `IC95 8,3 % → 91,7 %`, `Bus` `1,107 → 0,235`, backtesting aligné décembre. |
| 14 | Module SIG validé (12 couches, 9 provinces, licences) | **PASSED** | `10/10` tests SIG réussis + carte Folium interactive vérifiée sur Page 02 (`1440×900`). |
| 15 | Exports CSV fonctionnels (données + métadonnées support) | **PASSED** | Vérifiés sur Page 12 (`mobilite_casa_settat_final_filtre.csv` + 3 fichiers de traçabilité). |
| 16 | Cohérence UI/UX & responsive design (5 résolutions) | **PASSED** | `0` débordement horizontal sur `1920×1080`, `1440×900`, `1366×768`, `768×1024`, `390×844` ; design system `#132F3E`/`#0F766E`/`#C97A1D` uniforme. |
| 17 | Suite de tests automatisés exécutée | **PASSED** | `67 passed, 0 failed, 0 skipped` (`12,15 s`). |
| 18 | Problèmes critiques et majeurs résolus | **PASSED** | `0` bug critique/majeur ouvert ; `0` référence obsolète au candidat dans `app.py`/`pages/`/`ui/`. |
| 19 | Dépendances vérifiées (`requirements.txt`) | **PASSED** | `streamlit>=1.36.0` (support `st.navigation`/`st.Page`) et 14 autres dépendances vérifiées et compatibles Windows/Linux. |
| 20 | Configuration GitHub Actions vérifiée | **PARTIALLY VERIFIED** | Workflow `.github/workflows/ci.yml` inspecté et enrichi (SHA-256 consolidé + absence candidat + pytest-cov sur Python 3.11/3.12) ; exécution distante non déclenchée avant `push` autorisé (`NOT VERIFIED` sur runner GitHub distant). |
| 21 | Documentation technique & README à jour | **PASSED** | `README.md`, `docs/*`, `reports/*`, `CHANGELOG.md`, `RELEASE_NOTES_v1.1.0.md` alignés sur la v1.1.0 unique. |
| 22 | Rapport académique français (25 sections) & plan de soutenance | **PASSED** | `docs/ACADEMIC_REPORT.md` (25 chapitres) et `docs/PRESENTATION_OUTLINE.md` mis à jour avec résultats et captures réels. |
| 23 | Prêt pour déploiement natif Streamlit Community Cloud | **PASSED** | Entrée `app.py`, chemins relatifs, `12,61 Mo` d'assets, `86,7 Mo` pic RAM, aucun secret requis. |
| 24 | Exclusion stricte de Docker / conteneurs | **PASSED** | `0` fichier Dockerfile / docker-compose / .dockerignore / Kubernetes dans le dépôt. |


---

## Addendum — état réel de la branche `audit/data-provenance-clarity` (21 décembre 2026)

**Important :** la grille de 24 critères ci-dessus est un audit historique daté du 15 décembre 2026, réalisé sur `feature/final-consolidated-release`. Elle ne constitue pas, à elle seule, une preuve que chacun de ces critères a été revalidé sur la branche actuelle.

### Vérifications récentes disponibles

- **Tests locaux rapportés :** 217 réussis, 0 échec, 25 avertissements, couverture 67 %, durée 163,62 s, après régénération des métadonnées. Les avertissements restent à classifier. Voir `reports/TEST_RESULTS.md`.
- **GitHub Actions :** aucune exécution `push` disponible pour le commit de documentation audité ; la validation distante n'est donc pas revendiquée.
- **Traçabilité tabulaire :** les 18 références sont recensées, mais le registre indique toujours qu'aucune pièce primaire tabulaire n'est archivée dans le dépôt. Les statuts internes du CSV ne remplacent pas une vérification documentaire indépendante. Voir `reports/DATA_PROVENANCE_AUDIT.md`.
- **Reconstruction des longues lacunes :** les cas de 48 et 60 mois sont désormais signalés comme extrapolations par rapport au banc empirique disponible ; ils ne doivent pas être décrits comme directement validés.
- **Ancre démographique RGPH 2024 :** les neuf valeurs provinciales/préfectorales totalisent 7 688 967 dans les tableaux détaillés contrôlés. Une page régionale HCP affiche séparément 7 866 967 ; l'écart de 178 000 reste documenté comme non résolu et aucune valeur du dataset n'a été modifiée sur cette base.

### Verdict de portée

La branche dispose d'une base analytique et logicielle avancée, avec une suite de tests locale étendue. Elle ne doit toutefois pas être présentée comme une publication entièrement revalidée tant que les contrôles CI distants, la classification des avertissements et les limites de provenance documentées ci-dessus ne sont pas traités. Cet addendum prévaut sur toute lecture de la grille historique qui semblerait affirmer le contraire pour la branche actuelle.
