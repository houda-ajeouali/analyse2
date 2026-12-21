# Validation Empirique des Méthodes de Reconstruction Historique

> **Généré automatiquement** le 2026-12-15 12:04 UTC · Graine reproductible `seed=42`  
> **Table brute** : `data/reconstruction/reconstruction_validation_results.csv` (106 expériences évaluées)

---

## 1. Protocole scientifique de validation

Toutes les expériences ci-dessous reposent **exclusivement sur les observations officielles vérifiées** (`Reelle_Officielle` et `Calculee_Donnees_Reelles`) du jeu de données `mobilite_casa_settat_final.csv` :

1. **Reconstruction rétrospective de lacunes** : masquage contrôlé de lacunes intérieures (isolées 1 mois, consécutives 3m, 6m, 12m, 24m) où les observations avant et après la lacune sont légitimement disponibles. Ce protocole est strictement distingué de la prévision temps réel (où aucune information future n'est autorisée).
2. **Désagrégation temporelle annuelle → mensuelle** : agrégation des mois officiels en bilans annuels, masquage complet des mois réels, puis reconstruction avec profils saisonniers **appris strictement hors échantillon** (sur d'autres années officielles).
3. **Validation croisée intercensitaire (RGPH)** : masquage successif des **10 points de recensement intérieurs** des 4 territoires multi-RGPH (`Grand Casablanca`, `Médiouna`, `Nouaceur`, `Mohammadia`).

---

## 2. Résultats — Désagrégation temporelle annuelle → mensuelle (Phase 4.3)

| series | method | n_eval | mae | rmse | smape_pct | annual_reconcil_err_pct | growth_distortion_pp | seasonal_distortion_pp | jan_step_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bus_Casa Officiel (2010–2013, profil OOS 2006–2007) | uniform_baseline | 48 | 582 693.833 | 805 002.252 | 5.822 | 0.000 | 8.297 | 0.560 | 1.904 |
| Bus_Casa Officiel (2010–2013, profil OOS 2006–2007) | proportional_disaggregation | 48 | 635 098.667 | 812 981.249 | 6.276 | 0.000 | 9.241 | 0.559 | 1.047 |
| Bus_Casa Officiel (2010–2013, profil OOS 2006–2007) | denton_cholette_neutral | 48 | 632 238.125 | 869 441.054 | 6.376 | 0.000 | 8.212 | 0.605 | 0.201 |
| Bus_Casa Officiel (2010–2013, profil OOS 2006–2007) | denton_cholette_proportional | 48 | 673 821.833 | 877 131.139 | 6.715 | 0.000 | 9.582 | 0.604 | 1.623 |
| Bus_Casa Officiel (2010–2013, profil OOS 2006–2007) | denton_cholette_additive | 48 | 672 793.917 | 878 301.462 | 6.722 | 0.000 | 9.598 | 0.609 | 1.578 |
| Bus_Casa Officiel (2010–2013, profil OOS 2006–2007) | chow_lin_neutral | 48 | 596 231.708 | 830 685.586 | 5.988 | 0.000 | 8.217 | 0.582 | 0.261 |
| Postes Permanents Officiel (2021–2022, TMJA pondéré jours) | uniform_baseline | 24 | 2 029.475 | 2 452.115 | 11.162 | 0.000 | 8.761 | 0.796 | — |
| Postes Permanents Officiel (2021–2022, TMJA pondéré jours) | proportional_disaggregation | 24 | 3 134.671 | 3 704.124 | 17.418 | 0.000 | 27.142 | 1.471 | 0.532 |
| Postes Permanents Officiel (2021–2022, TMJA pondéré jours) | denton_cholette_neutral | 24 | 2 024.500 | 2 431.511 | 11.133 | 0.000 | 8.863 | 0.779 | 2.001 |
| Postes Permanents Officiel (2021–2022, TMJA pondéré jours) | denton_cholette_proportional | 24 | 3 158.904 | 3 708.508 | 17.553 | 0.000 | 27.296 | 1.471 | 0.610 |
| Postes Permanents Officiel (2021–2022, TMJA pondéré jours) | denton_cholette_additive | 24 | 3 148.914 | 3 695.420 | 17.496 | 0.000 | 27.265 | 1.470 | 0.609 |
| Postes Permanents Officiel (2021–2022, TMJA pondéré jours) | chow_lin_neutral | 24 | 2 030.536 | 2 452.983 | 11.168 | 0.000 | 8.755 | 0.796 | 49.382 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Accidents) | uniform_baseline | 24 | 13.167 | 15.790 | 10.652 | 0.000 | 14.115 | 0.969 | 1.193 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Accidents) | proportional_disaggregation | 24 | 19.667 | 23.927 | 15.805 | 0.000 | 18.906 | 1.538 | 1.786 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Accidents) | denton_cholette_neutral | 24 | 13.833 | 16.181 | 11.189 | 0.000 | 14.386 | 0.998 | 0.207 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Accidents) | denton_cholette_proportional | 24 | 19.333 | 23.422 | 15.518 | 0.000 | 19.018 | 1.504 | 1.489 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Accidents) | denton_cholette_additive | 24 | 19.250 | 23.343 | 15.466 | 0.000 | 18.815 | 1.503 | 1.426 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Accidents) | chow_lin_neutral | 24 | 13.083 | 15.663 | 10.581 | 0.000 | 14.000 | 0.959 | 1.115 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Deces) | uniform_baseline | 24 | 2.583 | 3.227 | 23.832 | 0.000 | 43.620 | 1.587 | 6.851 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Deces) | proportional_disaggregation | 24 | 3.250 | 4.163 | 30.384 | 0.000 | 58.825 | 2.540 | 2.009 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Deces) | denton_cholette_neutral | 24 | 2.583 | 3.227 | 23.727 | 0.000 | 40.647 | 1.728 | 0.000 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Deces) | denton_cholette_proportional | 24 | 3.333 | 4.113 | 31.607 | 0.000 | 56.323 | 2.552 | 1.503 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Deces) | denton_cholette_additive | 24 | 3.333 | 4.173 | 32.375 | 0.000 | 57.424 | 2.670 | 1.366 |
| Sécurité Routière Grand Casa (2012–2013, profil OOS 2007, Nombre_Deces) | chow_lin_neutral | 24 | 2.500 | 3.136 | 22.934 | 0.000 | 41.664 | 1.465 | 4.263 |
| IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants) | uniform_baseline | 108 | 1.903 | 2.681 | 1.709 | 0.000 | 1.191 | 0.088 | — |
| IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants) | proportional_disaggregation | 108 | 1.903 | 2.681 | 1.709 | 0.000 | 1.191 | 0.088 | — |
| IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants) | denton_cholette_neutral | 108 | 1.534 | 2.102 | 1.393 | 0.000 | 0.909 | 0.054 | 1.466 |
| IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants) | denton_cholette_proportional | 108 | 1.534 | 2.102 | 1.393 | 0.000 | 0.909 | 0.054 | 1.466 |
| IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants) | denton_cholette_additive | 108 | 1.534 | 2.102 | 1.393 | 0.000 | 0.909 | 0.054 | 1.466 |
| IPC Transport Casablanca (2017–2025, 9 ans, aux=IPC Carburants) | chow_lin_auxiliary | 108 | 0.679 | 0.867 | 0.611 | 0.000 | 0.368 | 0.027 | 0.779 |


---

## 3. Résultats — Masquage de lacunes intérieures (Phase 4.1)

| series | scenario | method | n_eval | mae | rmse | smape_pct | nrmse_pct | mbe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bus_Casa Officiel (2010–2013, n=48) | Lacunes isolées (1 mois) | linear_interpolation | 35 | 1 032 187.057 | 1 282 118.223 | 10.172 | 12.251 | -70 050.886 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacunes isolées (1 mois) | pchip | 35 | 1 077 873.171 | 1 335 481.994 | 10.645 | 12.761 | -96 499.857 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacunes isolées (1 mois) | seasonal_interpolation | 35 | 541 359.086 | 769 511.828 | 5.281 | 7.353 | -240 472.171 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacunes isolées (1 mois) | kalman_state_space | 35 | 509 690.314 | 698 892.930 | 4.955 | 6.678 | -222 098.886 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 3 mois | linear_interpolation | 9 | 729 222.556 | 979 183.214 | 7.457 | 9.689 | 257 587.000 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 3 mois | pchip | 9 | 818 857.778 | 1 073 005.327 | 8.514 | 10.617 | 155 230.667 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 3 mois | seasonal_interpolation | 9 | 465 917.667 | 682 276.526 | 4.799 | 6.751 | 370 269.889 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 3 mois | kalman_state_space | 9 | 467 707.667 | 660 648.337 | 4.853 | 6.537 | 450 599.667 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 6 mois | linear_interpolation | 18 | 660 562.778 | 756 970.531 | 6.441 | 7.220 | 41 074.889 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 6 mois | pchip | 18 | 685 803.778 | 813 822.258 | 6.773 | 7.763 | 41 074.889 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 6 mois | seasonal_interpolation | 18 | 521 839.833 | 638 327.920 | 5.121 | 6.089 | 158 443.278 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 6 mois | kalman_state_space | 18 | 572 007.056 | 685 049.485 | 5.552 | 6.534 | 194 386.278 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 12 mois | linear_interpolation | 36 | 827 881.472 | 1 064 130.593 | 8.283 | 10.039 | -199 657.528 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 12 mois | pchip | 36 | 1 038 886.139 | 1 326 339.663 | 10.718 | 12.512 | -407 468.250 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 12 mois | seasonal_interpolation | 36 | 689 373.639 | 848 728.071 | 6.792 | 8.007 | -330 621.472 |
| Bus_Casa Officiel (2010–2013, n=48) | Lacune consécutive 12 mois | kalman_state_space | 36 | 598 884.000 | 713 569.752 | 5.853 | 6.732 | -153 272.833 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacunes isolées (1 mois) | linear_interpolation | 15 | 1 023.670 | 1 447.356 | 5.337 | 7.715 | -42.677 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacunes isolées (1 mois) | pchip | 15 | 1 013.702 | 1 500.190 | 5.291 | 7.997 | 18.311 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacunes isolées (1 mois) | seasonal_interpolation | 15 | 1 829.123 | 2 154.371 | 9.532 | 11.484 | 223.320 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacunes isolées (1 mois) | kalman_state_space | 15 | 1 775.779 | 2 089.355 | 9.218 | 11.138 | 325.743 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 3 mois | linear_interpolation | 9 | 1 420.322 | 1 703.921 | 7.467 | 8.901 | 290.217 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 3 mois | pchip | 9 | 1 312.050 | 1 588.074 | 6.914 | 8.296 | 370.586 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 3 mois | seasonal_interpolation | 9 | 2 523.284 | 2 750.273 | 13.120 | 14.367 | 973.790 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 3 mois | kalman_state_space | 9 | 2 635.097 | 2 795.115 | 13.648 | 14.601 | 979.052 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 6 mois | linear_interpolation | 18 | 1 668.221 | 1 952.283 | 8.545 | 9.924 | -440.950 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 6 mois | pchip | 18 | 1 631.361 | 1 907.299 | 8.350 | 9.695 | -434.667 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 6 mois | seasonal_interpolation | 18 | 2 023.389 | 2 318.808 | 10.598 | 11.787 | -703.315 |
| Postes Permanents Officiel (2021–2022, n=24) | Lacune consécutive 6 mois | kalman_state_space | 18 | 1 990.572 | 2 242.355 | 10.314 | 11.399 | -438.168 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacunes isolées (1 mois) | linear_interpolation | 15 | 19.400 | 22.758 | 15.485 | 18.014 | -2.333 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacunes isolées (1 mois) | pchip | 15 | 18.733 | 21.524 | 14.993 | 17.037 | -3.133 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacunes isolées (1 mois) | seasonal_interpolation | 15 | 12.667 | 16.733 | 9.602 | 13.245 | -5.467 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacunes isolées (1 mois) | kalman_state_space | 15 | 12.800 | 16.488 | 9.789 | 13.051 | -4.933 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 3 mois | linear_interpolation | 9 | 15.778 | 18.631 | 12.520 | 14.480 | -5.111 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 3 mois | pchip | 9 | 15.222 | 18.562 | 12.049 | 14.427 | -6.111 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 3 mois | seasonal_interpolation | 9 | 13.444 | 15.780 | 10.345 | 12.264 | -1.000 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 3 mois | kalman_state_space | 9 | 12.222 | 14.652 | 9.396 | 11.387 | -0.889 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 6 mois | linear_interpolation | 18 | 18.056 | 23.597 | 14.848 | 18.778 | -8.833 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 6 mois | pchip | 18 | 19.611 | 25.707 | 16.318 | 20.456 | -10.389 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 6 mois | seasonal_interpolation | 18 | 11.778 | 14.341 | 9.209 | 11.412 | -2.667 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Accidents) | Lacune consécutive 6 mois | kalman_state_space | 18 | 11.944 | 14.551 | 9.374 | 11.579 | -3.944 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacunes isolées (1 mois) | linear_interpolation | 15 | 4.467 | 5.260 | 39.742 | 50.902 | 1.533 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacunes isolées (1 mois) | pchip | 15 | 4.800 | 5.704 | 41.904 | 55.198 | 1.600 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacunes isolées (1 mois) | seasonal_interpolation | 15 | 5.600 | 6.356 | 48.851 | 61.511 | 2.800 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacunes isolées (1 mois) | kalman_state_space | 15 | 5.067 | 6.000 | 43.839 | 58.065 | 2.667 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 3 mois | linear_interpolation | 9 | 3.444 | 5.044 | 33.191 | 44.508 | -3.222 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 3 mois | pchip | 9 | 3.444 | 5.044 | 33.283 | 44.508 | -3.444 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 3 mois | seasonal_interpolation | 9 | 4.333 | 5.897 | 41.498 | 52.035 | -4.111 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 3 mois | kalman_state_space | 9 | 4.222 | 5.831 | 39.957 | 51.450 | -3.778 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 6 mois | linear_interpolation | 18 | 4.556 | 5.416 | 39.768 | 51.581 | 1.000 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 6 mois | pchip | 18 | 4.833 | 5.622 | 42.412 | 53.546 | 1.167 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 6 mois | seasonal_interpolation | 18 | 4.944 | 5.995 | 42.881 | 57.099 | 1.500 |
| Sécurité Routière Grand Casa (2012–2013, Nombre_Deces) | Lacune consécutive 6 mois | kalman_state_space | 18 | 4.444 | 5.437 | 40.013 | 51.776 | 0.667 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacunes isolées (1 mois) | linear_interpolation | 85 | 0.956 | 1.529 | 0.826 | 1.367 | -0.236 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacunes isolées (1 mois) | pchip | 85 | 0.900 | 1.444 | 0.776 | 1.291 | -0.250 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacunes isolées (1 mois) | seasonal_interpolation | 85 | 1.178 | 1.642 | 1.027 | 1.468 | -0.235 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacunes isolées (1 mois) | kalman_state_space | 85 | 1.248 | 1.780 | 1.087 | 1.591 | -0.246 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 3 mois | linear_interpolation | 9 | 0.644 | 0.733 | 0.575 | 0.663 | 0.133 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 3 mois | pchip | 9 | 0.668 | 0.735 | 0.597 | 0.665 | 0.184 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 3 mois | seasonal_interpolation | 9 | 0.758 | 0.834 | 0.685 | 0.755 | 0.236 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 3 mois | kalman_state_space | 9 | 0.819 | 0.971 | 0.739 | 0.878 | 0.196 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 6 mois | linear_interpolation | 18 | 1.217 | 1.447 | 1.116 | 1.309 | -0.339 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 6 mois | pchip | 18 | 1.315 | 1.568 | 1.199 | 1.419 | -0.283 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 6 mois | seasonal_interpolation | 18 | 1.409 | 1.705 | 1.284 | 1.542 | -0.259 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 6 mois | kalman_state_space | 18 | 1.440 | 1.688 | 1.294 | 1.528 | 0.052 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 12 mois | linear_interpolation | 36 | 1.744 | 2.327 | 1.584 | 2.097 | 1.231 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 12 mois | pchip | 36 | 1.284 | 1.666 | 1.172 | 1.502 | 0.339 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 12 mois | seasonal_interpolation | 36 | 1.335 | 1.689 | 1.204 | 1.523 | 0.300 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 12 mois | kalman_state_space | 36 | 2.283 | 2.930 | 2.050 | 2.641 | 1.784 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 24 mois | linear_interpolation | 72 | 2.498 | 3.288 | 2.246 | 2.949 | 1.617 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 24 mois | pchip | 72 | 2.441 | 3.372 | 2.178 | 3.024 | 1.545 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 24 mois | seasonal_interpolation | 72 | 2.418 | 3.077 | 2.160 | 2.760 | 0.910 |
| IPC Transport Casablanca (2017–2026, n=116) | Lacune consécutive 24 mois | kalman_state_space | 72 | 2.995 | 4.200 | 2.671 | 3.767 | 2.333 |


---

## 4. Résultats — Validation croisée démographique RGPH (Leave-One-Interior-Census-Out)

| series | scenario | method | n_eval | mae | rmse | smape_pct | nrmse_pct | mbe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Contexte_Demographique (4 territoires multi-RGPH) | Leave-One-Interior-Census-Out (10 RGPH) | linear_interpolation | 10 | 45 446.900 | 57 541.507 | 9.075 | 4.589 | 19 253.300 |
| Contexte_Demographique (4 territoires multi-RGPH) | Leave-One-Interior-Census-Out (10 RGPH) | log_linear | 10 | 55 942.200 | 76 248.005 | 9.971 | 6.081 | -31 132.800 |
| Contexte_Demographique (4 territoires multi-RGPH) | Leave-One-Interior-Census-Out (10 RGPH) | pchip | 10 | 47 242.300 | 56 653.679 | 11.973 | 4.518 | 10 090.500 |
| Contexte_Demographique (4 territoires multi-RGPH) | Leave-One-Interior-Census-Out (10 RGPH) | log_pchip | 10 | 44 214.000 | 56 284.356 | 11.329 | 4.489 | 4 908.600 |


---

## 5. Analyse de transférabilité et limites (Phase 4.5)

| Famille d'indicateurs | Banc officiel direct disponible | Statut de transférabilité | Limite méthodologique |
| --- | --- | --- | --- |
| **Demande TC (`Voyageurs_Mois`)** | `Bus_Casa` (72 mois officiels, 6 ans) | **Validation directe** sur Bus ; **transférée même domaine** sur Tramway/ONCF/TCSP | Le Tramway et le TNR n'ont pas de série mensuelle officielle pluriannuelle directe ; leurs chocs d'extension (T2, T3/T4) diffèrent du bus historique. |
| **Trafic routier (`Usagers_ou_Vehicules_Jour_Estime`)** | `Postes Permanents` (42 mois réels) | **Validation directe** sur Postes Permanents ; **transférée** sur A3–A31 et ADM | L'effectif continu de référence est limité à 24 mois consécutifs (2021–2022) + 10 mois (2024). |
| **Sécurité routière (`Nombre_Accidents`, `Nombre_Deces`, blessés)** | `Grand Casablanca` (36 mois officiels : 2007, 2012–2013) | **Validation directe** sur Accidents et Décès ; **transférée** sur Blessés graves/légers | Seules 3 années mensuelles officielles existent (rupture 2008–2011 et changement de nomenclature 2016–2020). |
| **Démographie (`Population_Totale`)** | 30 points RGPH (10 holdouts intérieurs) | **Validation directe** sur 4 territoires multi-RGPH ; **limitée** sur 5 provinces à 2 points (2014–2024) | Entre 2 points uniques (2014–2024), toute courbe lisse dépend d'une hypothèse de régime de croissance (linéaire vs géométrique). |
| **Indices économiques (`IPC_Transport`, `IPC_Carburants`)** | 232 mois officiels (Casablanca & Settat) | **100 % officiel (non modifié)** — non transférable à la demande de mobilité | Une méthode performante sur l'IPC ne garantit pas sa validité sur la fréquentation TC ou les accidents. |
| **Immatriculations (`Immatriculations_Nouvelles`)** | Aucun mois officiel direct dans le CSV | **Transférée / faiblement validée** (bilan annuel NARSA contraint) | Aucune validation mensuelle directe disponible : seules les contraintes annuelles et la continuité interannuelle (Denton-Cholette) sont garanties. |
| **Tarifs, infrastructures, opérationnels (`Tarif_Moyen_MAD`, `Temps_Trajet`, `Frequence`, `Recettes`, `Parc_Auto`, `PIB_Regional_MDH`)** | Paliers discrets / constants | **Non validé — conservé à l'identique** | Aucune variabilité mensuelle artificielle n'est fabriquée. |

---

## 6. Limites explicites des lacunes longues et des ancres RGPH

Le banc empirique publié ci-dessus masque des lacunes intérieures jusqu'à **24 mois**. Il ne constitue donc pas une validation directe des reconstructions plus longues suivantes :

| Série | Lacune de production | Horizon du banc de référence | Statut à afficher |
| --- | ---: | ---: | --- |
| Bus_Casa, Grand Casablanca (2014–2018) | 60 mois | 12 mois | Validation extrapolée — transfert du banc Bus officiel, pas une validation directe sur 60 mois. |
| Sécurité routière, Grand Casablanca (2008–2011) | 48 mois | 6 mois | Validation extrapolée — transfert du banc officiel, pas une validation directe sur 48 mois. |

Les intervalles issus de la variance a posteriori de Kalman sur ces longues lacunes ne doivent pas être interprétés comme une couverture empirique démontrée sur 48 ou 60 mois. Le pipeline force désormais le statut extrapolé lorsque la lacune dépasse l'horizon du banc associé. Le fichier de métadonnées existant doit être régénéré avec scripts/regenerate_reconstruction_metadata.py.

### Ancres démographiques indépendamment contrôlées

Les neuf valeurs provinciales Population_Totale au mois du recensement (2014-09 et 2024-09) sont comparées aux tableaux détaillés du HCP. Les sommes contrôlées sont respectivement **6 861 739** et **7 688 967** habitants. Le tableau national détaillé RGPH 2024 concorde avec le CSV ; une page régionale HCP affiche séparément **7 866 967**, soit un écart de 178 000. Ce conflit de publication est documenté et doit être clarifié avec le HCP avant toute correction de valeur.

