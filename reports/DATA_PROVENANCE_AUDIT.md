# Audit de traçabilité des sources — Mobility Insights

**Périmètre :** branche `audit/data-provenance-clarity`, état du dépôt au 21 décembre 2026.  
**Fichiers examinés :** `SOURCE_REGISTER.csv`, `data/dataset_manifest.json`, `docs/DATASET_DOCUMENTATION.md`, `reports/FINAL_DATASET_VALIDATION.md` et `README.md`.

## 1. Constat principal

Le registre recense 18 sources documentaires tabulaires (`SRC-01` à `SRC-18`). Pour chacune, le champ `Primary_Artifact_Available_In_Repo` vaut actuellement `No`. Les notes signalent notamment l'absence des tableaux bruts HCP, des rapports opérateurs, des bilans NARSA/MTL, des rapports ONCF/ADM et des fichiers de comptage primaires.

Le registre qualifie également ces références `SOURCE_LABELLED_PROVISIONAL` (et la série TNR `MODEL_ESTIMATED_UNVERIFIED`). Il faut donc distinguer :
- **la classification d'une observation dans le CSV** (`Reelle_Officielle`, `Calculee_Donnees_Reelles`, etc.) ;
- **la vérification indépendante de sa source primaire**, qui nécessite le document, le tableau ou le fichier source et une trace de son extraction.

L'absence des pièces dans Git ne prouve pas que les valeurs sont fausses. Elle signifie que leur vérification indépendante et leur reproduction à partir des documents sources ne sont pas possibles avec le seul contenu actuellement archivé dans le dépôt.

## 2. Chiffres déclarés par la documentation du dataset

| Élément | Valeur documentée |
|---|---:|
| Observations | 6 724 |
| Variables | 48 |
| Segments | 16 |
| Observations classées réelles officielles | 420 (6,25 %) |
| Observations calculées sur données réelles | 42 (0,62 %) |
| Total classé officiel ou calculé sur réel | 462 (6,87 %) |
| Observations mixtes, interpolées ou estimées | 6 262 (93,13 %) |
| Références tabulaires dans le registre | 18 |
| Pièces primaires tabulaires présentes selon le registre | 0 |

Ces valeurs reprennent les chiffres du manifeste et de la documentation ; cet audit n'a pas recalculé les 6 724 observations à partir du CSV.

## 3. Couverture temporelle : la période globale n'est pas une série continue

Le CSV a une enveloppe globale de dates allant de 1960-01 à 2026-08, mais chaque segment possède sa propre période et sa propre maille. Le contrôle direct des 6 724 lignes donne notamment :

| Segment | Lignes | Période observée | Zones |
|---|---:|---|---:|
| Contexte démographique | 2 568 | 1960-01 → 2024-12 | 10 |
| Parc automobile | 2 052 | 1965-01 → 2023-12 | 14 |
| Sécurité routière | 468 | 2007-01 → 2020-12 | 12 |
| Bus urbain | 312 | 1997-01 → 2022-12 | 1 |
| Réseau routier terrestre | 240 | 2017-01 → 2024-12 | 10 |
| Contexte économique / IPC | 232 | 2017-01 → 2026-08 | 2 |
| Tramway | 168 | 2012-01 → 2025-12 | 1 |
| Taxi | 120 | 2003-01 → 2014-12 | 2 |
| Autoroute A3–A31 | 108 | 2017-01 → 2025-12 | 1 |
| Trafic routier — postes permanents | 84 | 2018-01 → 2024-12 | 1 |
| Autoroutes nationales (benchmark) | 84 | 2019-01 → 2025-12 | 1 |
| TNR Casa–Settat | 84 | 2019-01 → 2025-12 | 1 |
| Train national (benchmark) | 84 | 2019-01 → 2025-12 | 1 |
| Busway | 60 | 2021-01 → 2025-12 | 1 |
| Train régional ONCF | 36 | 2023-01 → 2023-12 | 3 |
| TCSP combiné | 24 | 2024-01 → 2025-12 | 1 |

Les plages indiquées sont les bornes minimales et maximales présentes dans le CSV ; elles ne garantissent pas que chaque mois intermédiaire soit observé, ni que chaque zone ait la même couverture. Les années manquantes, les périodes pré-ouverture, les ruptures de source et les changements de périmètre doivent être traités au niveau de chaque série (segment × zone × indicateur), jamais comblés pour donner artificiellement l'apparence d'une couverture 1960–2026 continue.

## 4. Conséquence pour l'interprétation

Le taux de 6,87 % mesure la part des lignes portant les statuts internes `Reelle_Officielle` ou `Calculee_Donnees_Reelles`. Il ne doit pas être présenté comme un taux de vérification documentaire indépendante tant que les pièces primaires ne sont pas archivées et reliées aux observations.

Les analyses statistiques doivent continuer à séparer les données directes, calculées, mixtes, interpolées et estimées. Les intervalles de confiance statistiques ne corrigent pas l'incertitude liée à la reconstruction ou à l'absence de source primaire.

## 5. Audit du moteur statistique — correction du block bootstrap

L'inspection de `src/statistical_reliability.py` a révélé un défaut méthodologique dans le bootstrap par panel :

- les dates distinctes étaient triées, puis les blocs mobiles étaient tirés parmi toutes les fenêtres possibles ;
- une fenêtre pouvait donc traverser une lacune temporelle (par exemple passer directement de juin à septembre) et traiter artificiellement ces périodes comme contiguës ;
- lorsque le panel avait moins de six dates distinctes ou un seul territoire, le code retombait silencieusement sur le bootstrap univarié, ignorant les dates et la structure temporelle fournies.

### Correction appliquée sur la branche d'audit

Le bootstrap panel construit maintenant des séquences de dates régulières séparées aux ruptures de cadence. Les fenêtres admissibles sont calculées à l'intérieur de chaque séquence uniquement. La taille de bloc demandée est refusée si elle ne tient dans aucune séquence ; un panel trop court retourne un résultat invalide explicite au lieu de masquer le problème par un fallback univarié. Le traitement accepte également un panel mono-territoire tout en conservant son axe temporel.

Des tests ciblés ont été ajoutés pour vérifier :
- deux séquences mensuelles séparées par une lacune : seules les fenêtres entièrement contiguës sont admissibles ;
- refus d'une taille de bloc supérieure à la plus longue séquence ;
- refus d'entrées `values/dates/groups` de longueurs différentes ;
- refus d'un panel de moins de six dates sans fallback univarié.

**Limite de validation :** les modifications sont publiées sur la branche GitHub d'audit, mais aucun run GitHub Actions n'est disponible dans le dépôt à cet instant. Les tests ajoutés n'ont donc pas encore été exécutés dans l'environnement CI ; ils ne doivent pas être présentés comme passés.

## 6. Audit des corrélations et de la correction FDR

Une incohérence a été confirmée dans `src/correlation_analysis.py` : le moteur détectait certaines p-values iid comme non exploitables (autocorrélation temporelle, ex-aequo importants ou données reconstruites), mais `compute_correlation_matrix` pouvait malgré tout les inclure dans la correction Benjamini–Hochberg et afficher un résultat « significatif (FDR) ».

### Correction appliquée

- Chaque paire expose désormais l'indicateur `p-value iid exploitable`.
- La correction FDR n'est calculée que sur les p-values non nulles et déclarées exploitables par les garde-fous.
- Les p-values nominales conservées à titre descriptif mais incompatibles avec les hypothèses iid sont marquées « Non testable (hypothèses iid) » ; elles ne reçoivent pas de p-value FDR ni de label de significativité.

Un test synthétique avec deux séries fortement autocorrélées vérifie qu'une p-value nominale faible ne devient pas une significativité FDR lorsque les hypothèses iid sont invalidées.

**Précaution :** cette correction ne rend pas les p-values iid robustes à l'autocorrélation ; elle évite seulement de leur attribuer à tort une validation FDR. Une inférence temporelle dédiée (par exemple bootstrap par blocs ou modèle explicite de dépendance) reste nécessaire avant toute conclusion confirmatoire.

## 7. Améliorations prioritaires de la traçabilité

Pour chaque source tabulaire, compléter progressivement le registre avec :

1. URL stable vers le document ou la base officielle ;
2. titre exact, organisme émetteur, date de publication et date de consultation/extraction ;
3. page, tableau, feuille ou identifiant de série précis ;
4. copie du document source lorsque la licence et les conditions d'utilisation le permettent ;
5. empreinte SHA-256 de l'artefact archivé ;
6. période et géographie réellement couvertes par le document ;
7. correspondance explicite entre les valeurs sources, les lignes du CSV et les transformations appliquées ;
8. statut de vérification distinct du statut statistique de l'observation.

Ne pas transformer automatiquement les références en statut « vérifié » sans document primaire inspectable. Si une source n'est plus accessible, conserver la référence et marquer explicitement la limite.

## 8. État de l'audit

- **Confirmé dans les fichiers documentaires :** les 18 sources tabulaires sont référencées et déclarées sans artefact primaire dans le dépôt.
- **Non vérifié dans cet audit :** l'exactitude de chaque valeur du CSV, l'existence éventuelle de documents dans des espaces externes et la reproduction indépendante des transformations.
- **Hors périmètre :** l'extrait géographique OpenStreetMap/Geofabrik, qui dispose d'un registre de sources et de fichiers locaux séparés.

**Conclusion :** la priorité scientifique à court terme n'est pas d'ajouter de nouveaux modèles, mais d'améliorer la preuve de provenance des données et de maintenir une distinction visible entre observation directe, donnée reconstruite et source documentaire vérifiée.


## 9. Audit du protocole de prévision — backtesting et indépendance du tuning

L'inspection de `src/forecasting/backtesting.py`, `src/forecasting/evaluation.py` et `tests/test_forecasting.py` a révélé deux points à distinguer :

1. **Risque d'entrée temporelle irrégulière dans le backtesting.** La fonction `run_rolling_origin_backtest` découpait les observations par position sans vérifier que les dates étaient consécutives. Une série transmise directement avec un mois manquant pouvait donc être traitée comme une séquence régulière, même si le préparateur standard sélectionne normalement un bloc continu.
2. **Backtesting non indépendant du tuning.** Le pipeline règle d'abord les hyperparamètres sur Validation, puis calcule les folds sur Train + Validation et utilise ces scores dans la sélection du modèle. Les observations de Validation peuvent ainsi participer au tuning puis réapparaître comme cibles de folds. Le Test final reste isolé, mais le score de backtesting ne constitue pas une validation indépendante du processus de sélection.

### Correction et garde-fous appliqués

`run_rolling_origin_backtest` vérifie désormais :
- la fréquence attendue (`MS` ou `YS`) ;
- l'égalité des longueurs dates/valeurs ;
- des dates valides, uniques et strictement croissantes ;
- l'absence de lacunes mensuelles ou annuelles ;
- des valeurs numériques toutes finies ;
- des paramètres `n_splits` et `horizon` strictement positifs.

Les entrées irrégulières sont refusées explicitement au lieu de produire des folds temporellement trompeurs. Un test de régression couvre les dates avec lacune, les longueurs incompatibles, l'ordre inversé et les valeurs non finies.

### Limite méthodologique à conserver

Ce constat décrit l'état antérieur à la correction documentée en section 14. Le pipeline courant retune maintenant les hyperparamètres dans chaque origine avec une validation interne chronologique. Les folds trop courts sont ignorés plutôt que réutiliser des réglages appris sur une Validation future.

**Limite d'exécution :** les tests ajoutés n'ont pas été exécutés dans un environnement Python/CI au moment de cette mise à jour.


## 10. Audit de l'incertitude prédictive — calibration et couverture

L'inspection de `src/forecasting/uncertainty.py`, `src/forecasting/backtesting.py`, `src/forecasting/evaluation.py` et des tableaux de `reports/MODEL_EVALUATION.md` conduit aux constats suivants :

1. **Les intervalles 80 % / 95 % sont heuristiques.** Le moteur estime une échelle `sigma_1` en combinant RMS/MAD des résidus de backtesting, résidus multi-pas de Validation normalisés par `h ** gamma`, et résidus in-sample. Il applique ensuite les quantiles normaux fixes 1,28155 et 1,95996 et une croissance `h ** gamma`. Ce procédé ne constitue pas une calibration conformelle et ne garantit pas les couvertures nominales annoncées.
2. **Le tuning et la calibration partagent des observations.** Les hyperparamètres sont choisis en minimisant l'erreur sur Validation ; les mêmes résidus Validation servent ensuite à estimer l'échelle des intervalles Test et futurs. Cela reste pré-Test, mais peut rendre l'échelle optimiste. Le backtesting utilise également les hyperparamètres réglés sur la Validation.
3. **La couverture PICP est un taux descriptif sur un petit Test.** Les rapports affichent souvent 12 observations Test : une seule observation change le PICP de 8,3 points. La série Busway n'a que 4 observations Test : une observation change le taux de 25 points. Un résultat de 100 % sur un tel échantillon ne prouve donc pas une couverture réelle de 95 %.
4. **Les dépendances temporelles et les ruptures ne sont pas modélisées par une garantie probabiliste.** L'exposant `gamma` est choisi par famille de modèles (0,42–0,50) et la forme gaussienne est supposée ; les résidus ne sont pas soumis à un diagnostic de normalité, de dépendance ni de stabilité avant l'emploi des multiplicateurs normaux. L'incertitude de reconstruction n'est pas propagée dans les intervalles mensuels.

### Corrections de robustesse appliquées

Dans `src/forecasting/uncertainty.py` :
- Les descriptions ne qualifient plus ces intervalles de « calibrés » ; elles les identifient explicitement comme heuristiques à couverture nominale non garantie.
- `compute_prediction_intervals` refuse un sigma négatif/non fini, un vecteur de prévision non 1D ou des prévisions non finies.
- `compute_interval_coverage` et `compute_interval_width_pct` vérifient les dimensions, longueurs et l'ordre des bornes.
- `estimate_residual_scale` vérifie que `gamma` est strictement positif et fini.
- La chaîne `calibration_basis` précise désormais que la couverture nominale n'est pas garantie.

Des tests de régression ont été ajoutés pour ces validations d'entrée et l'étiquetage explicite.

### Amélioration scientifique recommandée

Mettre en place une calibration temporelle hors échantillon réellement séparée du tuning, idéalement par origines rolling-origin et résidus par horizon. Évaluer ensuite PICP **et** largeur moyenne (sharpness), avec intervalles d'incertitude autour du PICP et résultats agrégés sur plusieurs origines/séries. Les tests finaux doivent rester intacts jusqu'à l'évaluation finale. Tant que cette étape n'est pas réalisée, présenter les intervalles comme des bandes heuristiques indicatives, pas comme des garanties probabilistes à 80 % ou 95 %.

**Limite d'exécution :** les tests ajoutés n'ont pas été exécutés localement ni par GitHub Actions au moment de cette mise à jour.


## 11. Audit complémentaire — exogènes, stationnarité et ruptures

### 11.1 Variables exogènes : disponibilité historique vs projection future

L'inspection de `src/forecasting/features.py`, `src/forecasting/models.py`, `src/forecasting/data_preparation.py` et `src/forecasting/backtesting.py` précise le comportement réel :

1. Les lags et statistiques glissantes de la cible sont construits à partir de son historique antérieur à la date cible.
2. Pour les lignes historiques d'entraînement ML, `build_supervised_dataset` associe cependant à la cible de date `t` la valeur exogène observée à la même date `t`. SARIMAX ajuste également sa composante Ridge sur les exogènes observées aux dates historiques.
3. Pour les dates futures d'un fold, les exogènes sont projetées à partir de l'échantillon transmis au modèle par `forecast_exogenous_causally`. `fit_and_forecast` filtre les lignes exogènes sur les dates passées au modèle ; les observations exogènes des dates futures ne sont donc pas directement utilisées dans ce fold.
4. Il ne s'agit pas d'une preuve de fuite directe du jeu Test dans les prédictions, mais d'un **décalage train–forecast** : le modèle apprend sur des exogènes historiques observées et prédit avec des exogènes futures estimées. L'erreur de prévision des exogènes n'est pas propagée dans l'incertitude finale. Le libellé « toutes les features disponibles strictement à t−1 » était donc trop absolu.

### 11.2 Stationnarité et ruptures

- Aucun appel à ADF ou KPSS n'a été trouvé dans le pipeline de prévision inspecté.
- ARIMA utilise des ordres candidats prédéfinis, principalement une différenciation première ($d=1$). SARIMA compare une différenciation saisonnière ($D=1$) à une différenciation première ($d=1$) via Validation. Cela ne confirme pas formellement la stationnarité.
- `detect_structural_breaks` applique un Z-score robuste (médiane/MAD) aux premières différences pour signaler des variations atypiques. Cette procédure ne constitue pas un test formel de rupture structurelle ni une méthode de segmentation des régimes.

### 11.3 Conséquences et améliorations recommandées

- Décrire les exogènes historiques comme observées à la date cible et les exogènes futures comme projetées ; ne pas revendiquer une causalité stricte de toutes les colonnes.
- La qualité des projections exogènes est désormais évaluée séparément dans chaque fold imbriqué (MAE/sMAPE par variable), sans utiliser les valeurs futures pour générer les prévisions.
- Envisager une calibration des modèles sur des exogènes historiques elles-mêmes prédites à chaque origine (pseudo-out-of-sample), afin de réduire le décalage train–forecast.
- Intégrer éventuellement les diagnostics ADF/KPSS existants dans un protocole par fenêtre d'entraînement, ainsi que des diagnostics résiduels, sans transformer automatiquement leurs résultats en choix de modèle.
- Distinguer dans l'interface « choc atypique détecté » de « rupture structurelle confirmée ».

Aucun changement algorithmique n'a été appliqué dans cette étape : les corrections portent sur la précision méthodologique et la transparence des affirmations. Les tests n'ont pas été exécutés.


### 11.4 Projection annuelle 2030 et incertitude agrégée

L'inspection de `build_annual_2030_projection` révèle une hypothèse supplémentaire pour les flux mensuels et débits journaliers :

- Les bornes annuelles sont obtenues à partir de 500 simulations de trajectoires mensuelles.
- La dépendance entre erreurs mensuelles est imposée par un processus AR(1) avec $\rho=0,70$, fixé dans le code.
- Ce coefficient n'est pas estimé à partir des résidus de la série ni sélectionné par validation. Il représente une hypothèse de simulation, pas une propriété observée.
- Les bornes annuelles agrégées dépendent donc sensiblement de cette hypothèse de corrélation. Elles doivent rester étiquetées comme heuristiques, même si la simulation respecte l'agrégation flux/débit.

Par ailleurs, l'autorisation d'une projection jusqu'en 2030 repose principalement sur la date de fin et un seuil minimal de longueur historique. Le résultat reste une extrapolation conditionnelle du modèle choisi ; le code ne construit pas de scénarios externes (démographie, offre de transport, politiques publiques, capacité, chocs) ni d'ensemble de modèles pour quantifier l'incertitude structurelle.

**Améliorations recommandées :** estimer ou faire varier $\rho$ à partir de résidus hors échantillon, présenter une analyse de sensibilité des bornes annuelles (par exemple plusieurs valeurs de corrélation), et distinguer explicitement l'incertitude statistique de l'incertitude de scénario. Ne pas présenter la projection 2030 comme un scénario causal ou une prévision probabiliste garantie.


## 12. Comparaison des modèles — correction de l'indépendance du score

### Constat

Le score de sélection mélangeait 50 % de MASE Validation et 50 % de MASE rolling-origin, avec une pénalité de dispersion. Or les hyperparamètres étaient d'abord réglés sur la Validation globale, puis réutilisés dans les folds calculés sur Train + Validation. Les folds pouvaient donc contenir comme cibles des observations déjà utilisées pour choisir les hyperparamètres. Ce score combiné donnait au backtesting un poids de sélection supérieur à son indépendance réelle.

### Correction appliquée

- `select_best_model` classe désormais les modèles uniquement sur la métrique de Validation disponible (MASE prioritaire, sMAPE en repli).
- Le principe de parcimonie demeure, mais sa marge est appliquée au score Validation seulement.
- Les scores rolling-origin et leur dispersion restent visibles comme diagnostics, sans influencer la sélection.
- La comparaison Test inclut désormais deux benchmarks calculés sur exactement la même fenêtre Test : naïf persistant et naïf saisonnier. Les ratios MAE correspondants permettent d'identifier si un modèle bat réellement chacune de ces références hors échantillon, sans confondre MASE (échelle calculée sur Train) et performance sur Test.
- Tests ajoutés : modifier artificiellement les colonnes Backtest MASE/dispersion ne doit plus changer le modèle sélectionné ; le pipeline doit exposer les deux ratios de référence.

### Limites restantes

Ce paragraphe décrit l'état antérieur à la correction de la section 14 : le pipeline courant retune maintenant les hyperparamètres dans chaque fold lorsque l'effectif le permet. Les folds terminés sont imbriqués ; les folds ignorés faute d'historique sont explicitement comptabilisés. Les métriques Test ne servent jamais à choisir le modèle.


## 13. Diagnostics temporels — tests de stationnarité et chocs sur séries discontinues

### Constat

Le dépôt disposait déjà de tests ADF/KPSS et ACF/PACF dans `src/time_series_analysis.py`, contrairement à l'impression donnée par l'absence de ces appels dans le moteur de prévision. Ces diagnostics sont toutefois séparés du pipeline forecasting : ils ne conditionnent pas automatiquement l'ajustement ARIMA/SARIMA et ne sont pas recalculés à chaque origine de prévision.

Une faiblesse a été identifiée dans `detect_structural_breaks` : la fonction supprimait les valeurs manquantes avant de calculer les différences. Deux observations séparées par plusieurs mois pouvaient ainsi être adjacentes après `dropna`, créant un faux choc au passage d'une lacune. La fonction n'était pas non plus explicitement limitée aux séries mensuelles/annuelles régulières.

### Correction appliquée

- Les variations et moyennes mobiles sont maintenant calculées séparément à l'intérieur de chaque bloc calendaire mensuel ou annuel contigu.
- Les lacunes et les dates dupliquées ne sont pas comprimées ; les dates irrégulières non prises en charge sont refusées explicitement par un résultat vide.
- Les entrées invalides (`z_threshold`, `window`) sont contrôlées.
- `compute_stationarity_tests` valide maintenant le niveau alpha et renvoie `success=False` si ADF et KPSS n'ont fourni aucun résultat exploitable.
- Tests de régression ajoutés pour le faux choc potentiel au passage d'une lacune et la validation de alpha.

### Limites

Les tests ADF/KPSS restent des diagnostics ponctuels sur le plus long bloc continu, et non une preuve de stationnarité ou un choix automatique de différenciation. La détection robuste des chocs reste descriptive et ne remplace pas un test formel de ruptures multiples.


## 14. Nested rolling-origin backtesting — correction du look-ahead hyperparamétrique

### Correction algorithmique

Le backtesting du pipeline utilise maintenant `retune_each_origin=True`. Pour chaque origine :
1. Le passé disponible est divisé en sous-ensemble d'entraînement interne et validation interne chronologique.
2. Les candidats d'hyperparamètres sont comparés uniquement sur cette validation interne.
3. Le modèle est réajusté sur tout le passé de l'origine avec les paramètres retenus.
4. La fenêtre de test du fold est prédite sans avoir servi au tuning.
5. Si l'entraînement interne minimal ne peut pas être constitué (12 mois pour les modèles simples, 24 mois pour ML, 30 mois pour SARIMA/SARIMAX, 4 années en annuel), le fold est ignoré plutôt que d'utiliser des hyperparamètres provenant d'une validation future.

Les sorties exposent `Tuning imbriqué`, `n_folds_requested`, `n_folds_completed` et `n_folds_skipped`. Le backtesting du pipeline principal et celui utilisé pour la calibration pré-Validation appliquent ce protocole.

### Sélection et rôle du Test

Le choix final du modèle reste basé sur la Validation globale et la parcimonie. Les scores du backtesting imbriqué sont conservés comme diagnostics de stabilité, sans entrer dans le score de sélection. Le Test final n'est jamais utilisé pour le tuning ni la sélection ; il mesure la performance du modèle retenu.

### Limites

Les folds disponibles peuvent être moins nombreux que demandé, en particulier pour les séries courtes ou annuelles. Une absence de fold imbriqué doit être signalée comme absence d'évidence indépendante, pas remplacée silencieusement par des scores non imbriqués. Le protocole imbriqué augmente le coût de calcul, surtout pour les modèles ML.


## 15. Éligibilité des projections 2030 — contrôle de l'horizon

### Constat et correction

L'ancien seuil autorisait une projection 2030 dès 36 observations mensuelles (ou 6 annuelles), même lorsque l'horizon à extrapoler était plus long que l'historique disponible. Le critère est désormais dynamique :

- Le minimum de base reste de 36 mois ou 6 années.
- La longueur de l'historique retenu doit aussi être au moins égale au nombre de périodes restant à extrapoler jusqu'à décembre 2030 (mensuel) ou jusqu'à 2030 (annuel).
- Exemple : pour une série mensuelle terminant en août 2026, il reste 52 mois à extrapoler ; 36 observations ne suffisent plus. Une série dont l'historique couvre au moins 52 mois peut passer ce garde-fou, sous réserve des autres conditions d'éligibilité.

Ce garde-fou évite de présenter une extrapolation plus longue que l'expérience temporelle disponible comme une projection 2030 statistiquement justifiée. Il ne garantit pas la stabilité des régimes ni la qualité du modèle.


## 16. Validation des entrées au point d'entraînement des modèles

Le garde-fou temporel du backtesting ne suffisait pas : `fit_and_forecast` est aussi appelée directement par le pipeline de prévision, les outils de sensibilité et des scripts. La fonction valide maintenant elle-même :

- fréquence strictement mensuelle (`MS`) ou annuelle (`YS`) ;
- horizon entier strictement positif ;
- cible unidimensionnelle, avec au moins deux valeurs, toutes finies ;
- égalité des longueurs dates/cible ;
- dates valides, uniques, croissantes et sans période calendaire manquante.

Des tests de régression couvrent horizon nul, longueurs incohérentes, lacune mensuelle et valeur infinie. Cela empêche qu'un appel direct hors du pipeline principal produise une prévision à partir d'une série temporelle irrégulière.


## 17. Sensibilité des intervalles annuels 2030 à la dépendance des erreurs

Le moteur ne présente plus uniquement l'hypothèse centrale $\rho=0,70$ pour les flux mensuels et débits journaliers. Il génère, avec les mêmes nombres aléatoires (common random numbers), trois simulations de 500 trajectoires chacune sous $\rho=0,00$, $0,70$ et $0,90$.

- Les bornes annuelles IC80/IC95 affichées restent basées sur le scénario central $\rho=0,70$.
- Les colonnes supplémentaires exposent les bornes IC95 pour $\rho=0,00$ et $\rho=0,90$.
- La colonne « Variation largeur IC95 rho 0→0,9 (%) » quantifie la variation de largeur d'intervalle à l'hypothèse de corrélation.

Cette analyse ne transforme pas les intervalles heuristiques en intervalles calibrés : elle rend visible une source importante d'incertitude structurelle et permet de voir si l'agrégation annuelle dépend fortement de la corrélation supposée.


## 18. Diagnostics des résidus hors échantillon

Le pipeline calcule désormais, à partir des résidus des folds rolling-origin imbriqués :

- **Ljung–Box** : test de l'autocorrélation résiduelle jusqu'à un nombre de retards adapté à l'effectif ;
- **ARCH LM** : recherche d'hétéroscédasticité conditionnelle ;
- **Jarque–Bera** : diagnostic de normalité ;
- biais moyen et écart-type des résidus.

Les résultats sont joints à chaque modèle et affichés dans la page Forecasting ainsi que dans le tableau de comparaison. Si le nombre de résidus est inférieur à 12 ou si la série est constante, les tests sont explicitement non calculés.

Ces diagnostics ne participent pas au choix du modèle et ne transforment pas les p-values en preuve : les échantillons peuvent être petits, les folds peu nombreux et les hypothèses de tests imparfaites sur des résidus multi-origines. Ils servent à signaler des défauts possibles dans les erreurs de prévision et à guider l'interprétation des intervalles heuristiques.


## 19. Évaluation hors échantillon des variables exogènes

Le décalage entre exogènes historiques observées et exogènes futures projetées est maintenant mesuré, plutôt que seulement signalé.

À chaque origine du backtesting :
1. Le moteur extrait les valeurs exogènes disponibles jusqu'à l'origine.
2. Il projette les variables futures avec `forecast_exogenous_causally`.
3. Après génération des prévisions, il compare ces projections aux valeurs exogènes réellement observées dans la fenêtre du fold.
4. Il rapporte MAE et sMAPE par variable et par fold, ainsi qu'un sMAPE moyen dans le tableau des folds.

Les valeurs exogènes futures réelles ne sont utilisées qu'après coup pour calculer les métriques ; elles ne sont jamais transmises à la fonction de prévision du fold. Les résultats sont visibles dans l'onglet Backtesting. Ils quantifient l'erreur des hypothèses exogènes, mais ne propagent pas encore cette erreur dans les intervalles du modèle cible.


## 20. État de validation et traçabilité des modifications

**État du 21 décembre 2026 — branche `audit/data-provenance-clarity`.**

- Les corrections de code, tests de régression et mises à jour documentaires décrits dans ce rapport sont publiés sur le fork `houda-ajeouali/analyse2`.
- La branche d'audit est en avance et sans commit en retard sur `feature/pedestrian-accessibility` au contrôle final (head de la branche source : `37dd01e149ba72decd911b9e48aef15b9e09feea`). Aucun merge ni pull request n'a été effectué ; la branche source n'a pas été modifiée.
- Le workflow `.github/workflows/ci.yml` cible bien les branches `audit/**`, mais l'API GitHub ne retourne aucun workflow run ni status check pour le dernier commit. L'environnement de cette session ne peut pas cloner GitHub (résolution réseau indisponible).
- **Conséquence : aucun test ajouté dans cette session ne peut être déclaré exécuté ou passé.** Les tests sont présents dans le dépôt, mais leur exécution complète sur Python 3.11/3.12 reste la condition finale avant de considérer l'audit comme validé en exécution.

La distinction est maintenue entre correction publiée, vérification statique via les fichiers GitHub et validation automatisée réellement exécutée.


## 21. Détecteur de chocs — suppression d'une définition redondante

La revue du module `src/time_series_analysis.py` a révélé deux définitions successives de `detect_structural_breaks`. En Python, la seconde définition remplaçait silencieusement la première au chargement du module. Cette seconde version calculait les différences sans segmenter les séries aux lacunes calendaires : un écart de plusieurs mois ou années pouvait donc être présenté comme un choc mensuel/annuel observé.

La définition redondante a été supprimée. La fonction active est désormais celle qui :
- identifie la fréquence mensuelle ou annuelle ;
- segmente les observations en blocs calendaires contigus ;
- calcule les variations uniquement à l'intérieur de chaque bloc ;
- refuse les dates dupliquées et les fréquences non reconnues.

Un test de régression construit deux blocs séparés par une lacune et vérifie que le changement de niveau au début du second bloc n'est pas signalé comme un choc. Le test est ajouté au dépôt, mais son exécution reste à confirmer par CI ou localement.


## 22. Extension ciblée des tests — reconstruction, visualisations et interface

Une nouvelle série de tests de régression a été ajoutée à la branche afin de couvrir plusieurs modules auparavant peu ou pas couverts par la suite existante :

- `tests/test_reconstruction_core.py` : sélection empirique des méthodes, règle de parcimonie pour les séries économiques, préférence Denton–Cholette lorsque les scores sont proches, métriques de reconstruction, masques de validation déterministes et lacunes intérieures.
- `tests/test_reconstruction_pipeline_helpers.py` : conservation des totaux annuels Denton–Cholette, refus de modifier un bloc contenant des lignes officielles ou sans année complète, recalcul cohérent des colonnes dérivées du transport.
- `tests/test_comparison_integrity.py` : les critères d'intégrité du CSV et de conservation des cellules non validées sont contrôlés à partir des preuves de hash et des métadonnées.
- `tests/test_reconstruction_sensitivity.py` : les variations mensuelles et corrélations différenciées ignorent les transitions qui traversent des lacunes calendaires.
- `tests/test_provenance_integrity.py` : vérification d'empreintes explicites (y compris une base archivée) et détection d'une altération.
- `tests/test_data_context.py` : formats de date mixtes, mise en quarantaine des dates invalides, valeurs numériques non finies/hors bornes et clés dupliquées.
- `tests/test_ui_filters.py` : bornes temporelles, presets, initialisation et réinitialisation de l'état persistant, synchronisation widgets/persistance, composition des filtres et résumé des filtres actifs.
- `tests/test_ui_components.py` : échappement HTML des contenus dynamiques, composants KPI/insight, calcul des parts de fiabilité, export CSV UTF-8 avec BOM et statistiques d'en-tête.
- `tests/test_forecasting_visualization.py` : séparation visuelle Train/Validation/Test, intervalles futurs, comparaisons MASE, folds de backtesting, projections annuelles et résidus.
- `tests/test_statistical_visualization.py` : histogramme/KDE, ECDF, quantiles, matrice de corrélation, nuage de points, moyennes mobiles, heatmap annuelle et profil saisonnier.

Au total, **59 cas de test ciblés** sont ajoutés. Ils complètent la suite existante sans modifier les observations du CSV de production.

Une formulation du pied de page UI a également été corrigée : « 18 sources officielles » devient « 18 références documentaires », cohérent avec l'audit de provenance qui constate que les pièces primaires tabulaires ne sont pas archivées dans le dépôt.

**Statut d'exécution :** les commits sont publiés sur `audit/data-provenance-clarity`, mais GitHub ne retourne toujours aucun workflow run ni status check pour cette branche. Les 38 nouveaux cas sont donc **ajoutés, non exécutés et non déclarés passants**. Le dernier résultat local précédemment communiqué (137 tests passés) concerne l'état antérieur à ces ajouts ; il ne valide pas ces nouveaux tests.



## 23. Critère d'intégrité du CSV dans le rapport de comparaison

La revue de `src/reconstruction/comparison.py` a révélé que le critère « CSV original intact (SHA-256 vérifié) » était initialisé à `True` sans vérification effectuée par cette fonction. Le pipeline principal vérifiait déjà le fichier à son entrée et à sa sortie, mais un appel direct à la fonction de comparaison pouvait produire un critère positif injustifié.

### Correction appliquée

- La fonction accepte maintenant le chemin du CSV original et l'empreinte attendue.
- Elle appelle `verify_original_dataset_immutability` et conserve le résultat dans `original_file_check`.
- Le critère d'intégrité n'est validé que si le fichier existe et que son SHA-256 correspond.
- En l'absence de chemin vérifiable, le critère est explicitement faux ; la comparaison de deux DataFrames ne peut pas prouver l'intégrité du fichier source.
- Le pipeline transmet le chemin d'entrée et l'empreinte déjà vérifiée à la comparaison.

Deux tests ciblés couvrent l'absence de preuve et le cas où le hash correspond. Une seconde valeur codée en dur a également été repérée dans le critère « estimations non validées conservées et identifiées » ; elle est maintenant calculée à partir des métadonnées. Les cellules non validées doivent être soit inchangées, soit explicitement identifiées comme ajustements dérivés cohérents, et leur statut candidat doit rester identique au statut original. Le libellé de métadonnées a été corrigé pour distinguer ces deux situations. Trois tests supplémentaires vérifient ces règles. Les critères de journalisation des modifications et de validité des intervalles sont également calculés à partir des clés, justifications, bornes et méthodes réellement présentes, au lieu de simples tests de non-vacuité. Tous ces tests sont ajoutés mais restent non exécutés tant qu'aucun run CI/local n'est disponible.



## 24. Sensibilité statistique — exclusion des transitions qui traversent des lacunes

Deux calculs de `src/reconstruction/sensitivity.py` utilisaient auparavant `pct_change()` ou `np.diff()` sur les observations non nulles triées, sans vérifier la continuité mensuelle. Une lacune de plusieurs mois pouvait donc être traitée comme une variation MoM ou une différence à un seul pas.

### Correction appliquée

- `_cagr_and_volatility` calcule désormais la volatilité MoM uniquement sur les paires de dates consécutives.
- `_aligned_pair_correlations` calcule les corrélations différenciées uniquement sur les transitions mensuelles consécutives ; les corrélations en niveaux restent calculées sur les dates alignées.
- Deux tests synthétiques comportant une lacune vérifient que la transition à travers cette lacune est exclue.

Cette correction évite de mélanger des variations multi-mois avec des variations mensuelles dans les diagnostics de sensibilité. Les tests correspondants sont ajoutés mais non exécutés à ce stade.



## 25. Ré-vérification d'une entrée historique archivée

Le pipeline autorise explicitement un CSV original v1.0.0 archivé si son empreinte correspond à `ARCHIVED_ORIGINAL_CSV_SHA256`. La vérification finale utilisait toutefois l'empreinte par défaut v1.1.0, ce qui pouvait rejeter à tort une entrée v1.0.0 pourtant acceptée au démarrage.

La vérification de fin de pipeline utilise maintenant exactement l'empreinte retenue et vérifiée à l'entrée (`immut["expected_sha256"]`). Deux tests unitaires couvrent l'acceptation d'une empreinte explicite et le rejet d'un fichier modifié sous la même empreinte. Ils sont ajoutés mais non exécutés à ce stade.



## 26. Renforcement des critères de traçabilité et d'incertitude

Deux critères de la comparaison étaient trop faibles : la traçabilité des modifications était considérée comme satisfaite dès qu'un journal non vide existait, et l'incertitude dès qu'au moins une borne inférieure était renseignée.

Les critères sont désormais vérifiés sur les éléments observables :
- chaque modification doit avoir une clé unique, une méthode et une justification non vides, et correspondre à une ligne de métadonnées ;
- chaque intervalle déclaré doit avoir des bornes finies et ordonnées autour de la valeur centrale, ainsi qu'une méthode documentée ; les libellés d'intervalle arbitraire fixe (par exemple ±10 %) sont refusés.

Trois tests supplémentaires couvrent la correspondance du journal, les bornes inversées, les méthodes indisponibles et les intervalles fixes arbitraires. Deux autres tests vérifient que le critère TCSP/sécurité routière exige les douze mois de chaque série TCSP, des observations de sécurité routière et des métriques physiques calculables ; le critère physique exige également des observations numériques réelles. Les critères 7 et 10 du rapport ne reposent donc plus sur la seule présence de lignes. Les tests restent non exécutés à ce stade.



## 27. Parsing des dates du dataset — suppression du fallback ambigu

Le validateur UI analysait d'abord les dates au format `%Y-%m`, puis utilisait un parsing sans format explicite pour les valeurs restantes. Ce fallback déclenchait un avertissement pandas « Could not infer format » et rendait le comportement dépendant de l'inférence dateutil.

Le fallback utilise maintenant `format="mixed"`, disponible dans la version minimale pandas 2.2 du projet. Les dates hétérogènes sont ainsi interprétées explicitement ligne par ligne, tandis que les dates réellement invalides restent mises en quarantaine. Trois tests couvrent les formats mixtes, les valeurs numériques infinies/hors bornes et les clés dupliquées ou colonnes obligatoires absentes. Ils sont ajoutés mais non exécutés.

## 28. Sélection des méthodes de désagrégation annuelle — contraintes réellement bloquantes

La revue de `src/reconstruction/method_selection.py` a révélé un écart entre la documentation de la fonction et son comportement : le respect de la contrainte de réconciliation annuelle était annoncé comme critère de sélection, mais les méthodes étaient initialement classées uniquement par sMAPE.

### Correction appliquée

- Pour `annual_disaggregation`, une méthode n'est désormais admissible que si l'erreur de réconciliation est mesurée et strictement inférieure à 0,05 %.
- L'agrégation retient le pire écart absolu parmi les scénarios d'une méthode ; une moyenne ne peut donc plus masquer un scénario qui viole la contrainte.
- Une valeur manquante ne vaut jamais preuve de réconciliation.
- Si la baseline habituelle n'est pas admissible, le rapport identifie une baseline réellement admissible et n'annonce pas artificiellement une adoption par rapport à une méthode exclue.

Trois tests ciblés couvrent la violation de contrainte, l'absence de preuve et le cas où un seul scénario viole la contrainte. Les métriques de reconstruction valident aussi maintenant les dimensions, longueurs, masques, calendriers et types de contrainte avant calcul, avec des tests négatifs associés.

**Statut :** changements publiés sur la branche d'audit. Leur exécution reste à confirmer ; aucun résultat de test n'est revendiqué pour ces nouveaux cas.

## 29. Complétude calendaire des métriques annuelles

La validation des métriques annuelles se basait auparavant sur le seul nombre de lignes (12). Douze observations pouvaient donc être interprétées comme une année complète même si un mois était dupliqué et qu'un autre était absent.

Les calculs de réconciliation annuelle, de profil saisonnier, de cibles de désagrégation et d'arrondi de Hamilton exigent maintenant exactement une observation pour chacun des mois 1 à 12. Un test synthétique vérifie qu'une année contenant un mois dupliqué ne produit ni erreur de réconciliation ni profil saisonnier présenté comme complet. Test ajouté, exécution à confirmer.

## 30. Continuité calendaire dans Denton–Cholette et les diagnostics de rupture

La fonction d'application Denton–Cholette exige désormais un bloc mensuel strictement consécutif, sans doublon, avec cohérence entre `Date`, `Annee` et `Mois`. Les contraintes annuelles et l'arrondi de Hamilton ne sont appliqués qu'aux années contenant exactement les douze mois distincts. Deux tests vérifient le refus des blocs lacunaires ou dupliqués sans mutation des données.

Le diagnostic des sauts Décembre → Janvier dans la comparaison Original/Candidat calcule maintenant les variations uniquement entre deux mois calendaires consécutifs et deux valeurs positives finies. Un test injecte une lacune qui aurait auparavant créé un faux changement mensuel.

La sensibilité des trajectoires reconstruites par rapport à l'IPC carburants applique la même règle aux corrélations différenciées ; les transitions traversant des lacunes sont exclues. Les cibles annuelles des trajectoires exigent également douze mois distincts.

**Statut :** corrections et tests publiés ; exécution à confirmer par CI ou dans l'environnement local.

## 31. Trajectoires de sensibilité — intégrité des calendriers et des corrélations différenciées

La génération des trajectoires réconciliées vérifie maintenant que les séries, années et mois ont des dimensions et longueurs cohérentes, que les dates calendaires sont valides et que les valeurs centrales sont finies. La réconciliation annuelle est limitée aux années contenant exactement les douze mois distincts ; un groupe de douze lignes avec un mois dupliqué n'est plus traité comme une année complète.

Les corrélations différenciées entre trajectoires et IPC carburants excluent également les transitions qui traversent des lacunes. Si le nombre de transitions consécutives ou la variabilité est insuffisant, la métrique est explicitement déclarée non calculable plutôt que de produire une corrélation artificielle.

Deux tests couvrent les calendriers dupliqués et les longueurs incohérentes. Tests ajoutés, exécution à confirmer.

## 32. Trajectoires réconciliées — contrainte annuelle en cas de résidus insuffisants

La génération de trajectoires retournait auparavant immédiatement des copies de la série centrale lorsque moins de quatre résidus empiriques étaient disponibles. Ce raccourci pouvait contourner la réconciliation annuelle pourtant annoncée par la fonction.

Le comportement est maintenant conservateur : en l'absence d'un échantillon de résidus suffisant, la série centrale est conservée sans perturbation aléatoire, mais les contraintes annuelles mesurables sont tout de même appliquées. Le nombre de trajectoires demandé est également validé comme entier strictement positif. Deux tests couvrent la conservation des totaux avec peu de résidus et le rejet d'un nombre de trajectoires non entier. Tests ajoutés, exécution à confirmer.



## 33. Intégrité calendaire des diagnostics de sauts et de réconciliation TCSP

- Le diagnostic de saut décembre→janvier calcule désormais les variations uniquement entre deux mois calendaires consécutifs. Une lacune ne peut plus être comprimée et présentée comme une variation mensuelle.
- La comparaison des profils saisonniers annuels ne calcule une corrélation que pour deux années civiles consécutives et complètes.
- Les totaux annuels Tramway, Busway et TCSP combiné ne sont affichés comme comparables que si les 12 mois sont observés. Les écarts mensuels sont calculés uniquement sur les mois où les trois séries sont simultanément disponibles.
- La sélection des méthodes de désagrégation annuelle exige maintenant une preuve de réconciliation finie pour chaque scénario évalué ; une preuve partielle ne suffit pas à rendre une méthode admissible.
- Des tests de non-régression couvrent les transitions janvier après lacune, les années manquantes dans les profils et les preuves annuelles partielles.
