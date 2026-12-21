# Méthodologie de prévision et d'intelligence prédictive — Mobility Insights Casablanca–Settat

Ce document décrit le protocole scientifique du module `09 — Prévisions et intelligence prédictive` (`src/forecasting/` et `pages/forecasting.py`).

---

## 1. Préparation des données et limitation majeure de fiabilité

1. **Source intacte** : toutes les séries sont extraites via `src/indicator_registry.py` (`extract_clean_indicator_frame`) depuis leurs **segments natifs**, en excluant `TCSP_Casa_Combine`, les benchmarks nationaux et les 49 zéros pré-ouverture.
2. **Limitation centrale (93,1 % de données non directes)** : environ 93,1 % des observations du dataset consolidé proviennent de désagrégations mensuelles sur bilans annuels officiels (`Mixte_Reelle_Estimee`), d'interpolations intercensitaires (`Interpolee`) ou de modèles calibrés (`Estimee_Modele`). Seules certaines séries (notamment `IPC Transport` et `IPC Carburants` HCP à 100 % officiels, et partiellement `Postes permanents` à 50 % et `Bus_Casa` à 25 %) contiennent des relevés mensuels directs.
3. **Gestion des lacunes et variables constantes** :
   - Les lacunes supérieures à 2 périodes consécutives (ex. 24 mois sur `Bus_Casa`) ne sont jamais imputées artificiellement : le moteur sélectionne le **bloc continu le plus récent** et documente la troncature.
   - Les variables constantes ou en paliers (`Tarif_Moyen_MAD`, `Temps_Trajet_Moyen_Min` sur Tramway/Busway/TNR) sont automatiquement déclarées inéligibles.
4. **Règle d'éligibilité des modèles par taille d'échantillon** :
   - $n < 12$ mois : prévision refusée.
   - $12 \le n < 24$ mois (ex. `Busway_Casa`, 22 mois) : uniquement `Naive`, `Moving Average`, `Exponential Smoothing (SES)`.
   - $24 \le n < 36$ mois : ajout de `Seasonal Naive`, `Holt-Winters amorti`, `ARIMA`.
   - $n \ge 36$ mois : ajout de `SARIMA` et `SARIMAX` (si variables exogènes alignées à ≥ 75 %).
   - $n \ge 48$ mois : ajout des régresseurs Machine Learning récursifs (`Random Forest`, `XGBoost / GBDT régularisé L2`).

---

## 2. Contrôles temporels et limites des variables exogènes

- **Lags de la cible** : les lags (`lag_1, 2, 3, 6, 12`), moyennes/écarts-types mobiles (`3, 6, 12`), indicateurs de croissance et variables calendaires sont construits à partir de l'historique de la cible disponible avant la date à prédire.
- **Variables exogènes historiques — nuance importante** : les lignes supervisées ML et la régression exogène SARIMAX utilisent les valeurs observées des prédicteurs à la même date que la cible historique. Pour les dates futures, ces valeurs ne sont pas connues et sont remplacées par des projections causales calculées uniquement à partir de l'historique transmis au modèle. Le pipeline filtre les exogènes sur les dates d'entraînement avant chaque ajustement, ce qui évite d'injecter directement les valeurs exogènes des fenêtres futures dans un fold ; toutefois, l'entraînement sur exogènes observées et la prévision sur exogènes projetées créent un décalage d'information et une source d'erreur supplémentaire. Il ne faut donc pas qualifier l'ensemble des features de strictement disponibles à $t-1$.
- **Prévision récursive multi-pas** : pour les modèles ML (`Random Forest`, `XGBoost/GBDT`), la prévision $\hat{y}_{T+1}$ est réinjectée comme lag pour prédire $T+2$, et ainsi de suite.
- **Exogènes futures** : les prédicteurs macroéconomiques/démographiques (`IPC Carburants`, `IPC Transport`, `Chômage`, `Population`) sont projetés par lissage exponentiel à tendance amortie ($\phi = 0,85$), calibré sur les observations exogènes disponibles dans l'échantillon d'entraînement. Leur erreur est maintenant évaluée dans chaque fold rolling-origin par comparaison postérieure aux valeurs exogènes observées, sans injecter celles-ci dans les prévisions du fold. Les MAE/sMAPE par variable sont affichées comme diagnostics ; elles ne corrigent pas le décalage train–forecast et ne sont pas utilisées pour sélectionner le modèle.

---

## 3. Protocole de validation, backtesting et métriques

1. **Séparation chronologique stricte en 3 blocs** :
   - **Train** : apprentissage initial.
   - **Validation** : sélection des hyperparamètres et choix du modèle gagnant.
   - **Test final intact** : évaluation hors échantillon stricte, jamais consultée pendant le tuning.
2. **Validation des entrées modèle** : `fit_and_forecast` refuse les horizons non positifs, les vecteurs non finis ou mal dimensionnés, les dates invalides/dupliquées et les séries calendaires irrégulières.
3. **Rolling-Origin Backtesting imbriqué (fenêtre expansive)** : jusqu'à 4 origines pré-test ; les dates doivent être régulières, uniques et sans lacune. À chaque origine, les hyperparamètres sont retunés sur une validation interne située strictement avant la fenêtre évaluée. Si l'historique antérieur ne permet pas de constituer un entraînement interne minimal adapté à la famille (12 mois pour les modèles simples, 24 pour ML, 30 pour SARIMA/SARIMAX, 4 années en annuel), le fold est ignoré plutôt que de réutiliser un réglage appris sur une Validation future. Le nombre de folds demandés, terminés et ignorés est exposé.
4. **Diagnostics résiduels hors échantillon** : les résidus des folds imbriqués sont examinés avec Ljung–Box (autocorrélation), ARCH LM (hétéroscédasticité conditionnelle) et Jarque–Bera (normalité). Les p-values sont descriptives, ne constituent pas une preuve des hypothèses et ne sont pas utilisées pour sélectionner le modèle.
5. **Sélection du modèle** : elle repose exclusivement sur la métrique de Validation globale et la règle de parcimonie ; les colonnes Backtest MASE et sa dispersion restent des diagnostics et ne participent pas au score de sélection. Le Test final reste réservé à l'évaluation après sélection.
6. **Métriques calculées** : `MAE`, `RMSE`, `MAPE` (désactivé si valeurs nulles), `sMAPE`, `MASE` (rapport MAE / échelle naïve saisonnière en échantillon lorsque la fréquence est mensuelle, lag 12 ; lag 1 sinon), `R²` (complémentaire) et couverture empirique des intervalles (`PICP 80 %`, `PICP 95 %`).
7. **Parcimonie** : si un modèle complexe améliore le meilleur modèle de référence simple de moins de 2 % sur la Validation (15 % pour les séries majoritairement reconstruites), le modèle simple est privilégié.


---

## 4. Incertitude, sensibilité et projections 2030

- **Intervalles heuristiques affichés aux niveaux nominaux 80 % et 95 %** : échelle résiduelle pré-test combinant résidus de backtesting, Validation et ajustement, puis élargissement en $h^{\gamma}$ ($\gamma \in [0,42 ; 0,50]$). Les multiplicateurs normaux ne constituent pas une calibration conformelle et la couverture nominale n'est pas garantie. Les résidus de Validation peuvent avoir participé au tuning ; la calibration peut donc être optimiste. La contrainte de non-négativité est appliquée aux volumes/taux positifs.
- **Couverture empirique (PICP)** : proportion de valeurs Test comprises dans les intervalles, rapportée séparément des niveaux nominaux. Avec 12 observations Test, chaque observation représente 8,3 points de pourcentage ; avec 4 observations, 25 points. Ces taux sont descriptifs et ne prouvent pas une couverture à long terme de 80 % ou 95 %.
- **Sensibilité aux données reconstruites** : comparaison systématique entre les modes `1. Officielles uniquement`, `2. Officielles + Mixtes` et `3. Toutes observations`.
- **Projections annuelles 2030** : autorisées uniquement si la série se termine $\ge 2022$, respecte le minimum de base ($n \ge 36$ mois ou $\ge 6$ ans) et si la longueur de l'historique observé est au moins égale à l'horizon restant jusqu'en 2030. Une série de 36 mois ne peut donc pas justifier à elle seule une extrapolation de 52 mois. L'agrégation respecte **Flux (`sum`) vs Stock (`last`) vs Taux/Indice (`mean`)**. Il s'agit d'une extrapolation conditionnelle d'un modèle unique, pas d'un scénario socio-économique ni d'une prévision garantie.
- **Intervalles annuels des flux mensuels** : pour agréger les mois projetés en cumul ou moyenne pondérée, le moteur simule 500 trajectoires avec une corrélation AR(1) centrale $\rho=0,70$. La table expose aussi les bornes IC95 sous $\rho=0,00$ et $\rho=0,90$, avec le pourcentage de variation de largeur entre les deux hypothèses. Ces valeurs de corrélation restent des scénarios heuristiques, non estimés sur les résidus ; elles quantifient la sensibilité, pas une probabilité garantie.
- **Portabilité Windows / Linux** : les algorithmes utilisent nativement `xgboost`/`prophet` lorsqu'ils sont installés et autorisés par la politique système, et disposent d'implémentations mathématiques exactes en NumPy/SciPy pur lorsque des extensions Cython sont bloquées.


## 5. Stationnarité et ruptures structurelles — portée réelle des contrôles

- **Tests ADF/KPSS disponibles dans l'analyse temporelle, mais pas intégrés au pipeline de prévision** : `compute_stationarity_tests` teste le niveau et la première différence sur le plus long bloc calendaire mensuel ou annuel contigu. Les ordres ARIMA/SARIMA du pipeline restent néanmoins prédéfinis/sélectionnés par Validation ; aucun test ADF/KPSS n'est exécuté automatiquement à chaque origine de prévision.
- **Interprétation prudente** : ADF (H0 racine unitaire) et KPSS (H0 stationnarité) ont des hypothèses nulles opposées ; leurs résultats conjoints peuvent être indéterminés, surtout sur petits échantillons, ruptures et séries reconstruites. Ils ne prouvent pas la stationnarité future ni la stabilité des paramètres.
- **Détection de chocs, pas test formel de rupture** : `detect_structural_breaks` repère les variations atypiques par Z-score robuste. Il ne réalise ni test formel de rupture de moyenne/variance, ni segmentation multiple, ni estimation statistique de dates de changement. Les variations sont maintenant calculées à l'intérieur de blocs calendaires contigus, sans créer de faux choc en franchissant une lacune.
- **Amélioration recommandée** : ajouter des diagnostics résiduels (ACF/PACF, autocorrélation et hétéroscédasticité) par fenêtre d'entraînement, ainsi qu'une méthode formelle de détection de ruptures adaptée aux petits échantillons. Les tests doivent être recalculés dans chaque fenêtre d'entraînement pour éviter toute fuite temporelle.
