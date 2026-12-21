# Audit de provenance et de reconstruction — Mobility Insights

**Périmètre :** uniquement les deux chantiers « provenance des données » et « reconstruction statistique ».  
**Branche :** audit/data-provenance-clarity  
**Principe :** aucune valeur du CSV de production n'est modifiée par cet audit ; les références publiques et les limites sont documentées séparément.

## 1. Ancres démographiques RGPH contrôlées

Les observations officielles du mois de recensement sont comparées au tableau HCP détaillé pour les neuf provinces/préfectures de Casablanca–Settat. Les territoires agrégés qui recouvrent ces provinces (par exemple « Grand Casablanca ») ne sont pas additionnés une seconde fois.

| Recensement | Total HCP détaillé | Total des 9 observations du CSV | Écart |
| --- | ---: | ---: | ---: |
| 2014-09 | 6 861 739 | 6 861 739 | 0 |
| 2024-09 | 7 688 967 | 7 688 967 | 0 |

Références HCP :
- [RGPH 2014 — tableau détaillé Casablanca-Settat](https://www.hcp.ma/reg-casablanca/attachment/613321/)
- [RGPH 2024 — tableau national détaillé, Maroc en chiffres 2025](https://www.hcp.ma/file/246113/#page=16)
- [Page régionale HCP RGPH 2024](https://www.hcp.ma/reg-casablanca/RGPH-2024_r14.html)

**Conflit documentaire à ne pas masquer :** le tableau national détaillé RGPH 2024 indique 7 688 967 habitants pour Casablanca–Settat, et les neuf lignes provinciales du CSV donnent exactement ce total. La page régionale HCP affiche 7 866 967, soit 178 000 de plus. L'audit ne présume pas de la cause ; le tableau détaillé est retenu comme référence de rapprochement car ses neuf valeurs provinciales s'additionnent exactement. Une clarification écrite du HCP reste souhaitable. Aucune correction du CSV n'est autorisée sur la seule base de la page contradictoire.

Les tests de non-régression contrôlent les neuf valeurs par province, pas uniquement le total régional.

## 2. Autres références publiques retrouvées

Ces liens renforcent la traçabilité et le contexte. Ils ne remplacent pas les fichiers sources bruts archivés, les pages/tableaux exacts ni la correspondance cellule-à-cellule.

| Source | Référence publique retrouvée | Portée réellement étayée | Limite restante |
| --- | --- | --- | --- |
| NARSA — sécurité routière | [Rapport sécurité routière 2020](https://prevention.ltc.ma/sites/default/files/2022-02/Rapport%20de%20la%20SR%202020%20V7.pdf) ; [catalogue open data NARSA](https://www.data.gov.ma/data/fr/organization/narsa) | Rapport NARSA 2020 et jeux de données récents 2021–2024. | Le PDF est hébergé sur un portail tiers ; les tableaux provinciaux 2016–2017 et les valeurs mensuelles ne sont pas reproduits intégralement par ces liens. |
| Casa Transports / RATP Dev | [Dossier de presse tramway 2012–2022](https://casatransport.ma/storage/presses/24-02/BAzBepIpWVAE2h6RgXNYY5k08ymaCArTBXypg84H.pdf) ; [RATP Dev Casablanca](https://www.ratpdev.com/fr/casablanca/) | Fréquentation annuelle du tramway 2012–2022 ; total réseau tram + bus supérieur à 110 M de voyages en 2025. | Ne valide pas la ventilation mensuelle par mode du CSV ni toutes les années 1997–2025. |
| HCP — IPC | [Note IPC Casablanca/Settat septembre 2026](https://www.hcp.ma/reg-casablanca/docs/docs/Note_IPC_09_2026%20-%20Fr.pdf) ; [page IPC régionale](https://www.hcp.ma/reg-casablanca/indice-des-prix-a-la-consommation_a121.html) | Méthode et observations publiées de l'IPC urbain base 2017. | L'export brut et la date d'extraction de l'ensemble de la série 2017–2026 ne sont pas archivés dans le dépôt. |
| Cour des Comptes — transport délégué | [Synthèse gestion déléguée](https://www.courdescomptes.ma/wp-content/uploads/2023/01/synthese-GD-FR.pdf) | Contexte historique et constats sur les opérateurs urbains, dont M'dina Bus. | Ce n'est pas une source complète de comptages mensuels voyageurs 1997–2018. |
| ADM — autoroutes | [A3 Casablanca–Agadir](https://www.adm.co.ma/fr/nos-autoroutes/a3-casablanca-agadir) ; [Rapport financier annuel 2024](https://www.adm.co.ma/fr/publications/rapport-financier-annuel-2024) | Géométrie/chronologie du corridor A3 et contexte de trafic annuel ADM 2024. | Les indicateurs annuels d'entreprise ne constituent pas une série mensuelle directe A3–A31. |

## 3. Statut des artefacts de source

Le registre SOURCE_REGISTER.csv conserve les statuts de vérification antérieurs. Les liens ajoutés sont des **références publiques externes**, pas des copies archivées. Les colonnes Primary_Artifact_Available_In_Repo restent donc à No pour les sources non archivées. Pour fermer réellement la provenance, chaque source doit encore être accompagnée de :

1. fichier primaire téléchargé et conservé dans le dépôt (ou lien d'archive pérenne) ;
2. émetteur, titre exact, date de publication, page/tableau/feuille ;
3. période, géographie et définition de l'indicateur ;
4. correspondance entre valeur source et cellules du CSV ;
5. transformations appliquées, script/version, et empreinte SHA-256 ;
6. statut de vérification indépendant, distinct du libellé interne du CSV.

Les sources NARSA historiques, MEE/DGR, ONCF, les séries de parc automobile et de taxis, ainsi que les bilans annuels RATC/ECI Al Baida/Casabus nécessitent toujours les pièces primaires exactes.

## 4. Reconstruction : validation directe versus extrapolation

Le banc empirique existant comporte 106 expériences reproductibles et masque des lacunes intérieures jusqu'à 24 mois. Il comprend aussi la désagrégation annuelle→mensuelle hors échantillon et le masquage de 10 points de recensement intérieurs. Ces résultats ne valident pas automatiquement des lacunes plus longues.

| Série reconstruite | Lacune réelle | Horizon du banc utilisé | Interprétation correcte |
| --- | ---: | ---: | --- |
| Bus_Casa, Grand Casablanca, 2014–2018 | 60 mois | 12 mois | **Validation extrapolée**, non validation directe sur 60 mois. |
| Sécurité routière, Grand Casablanca, 2008–2011 | 48 mois | 6 mois | **Validation extrapolée**, non validation directe sur 48 mois. |

Une variance a posteriori Kalman peut fournir une dispersion conditionnelle du modèle ; elle ne prouve pas une couverture empirique correcte sur 48 ou 60 mois. Le pipeline force désormais le statut extrapolé lorsque la lacune dépasse l'horizon du banc associé.

**Régénération locale requise :** le fichier historique data/reconstruction/reconstruction_metadata.csv n'a pas pu être remplacé via l'API GitHub car il dépasse la limite de transfert du connecteur. Le script scripts/regenerate_reconstruction_metadata.py le reconstruit dans un répertoire temporaire puis remplace uniquement ce fichier de métadonnées ; il ne touche pas au CSV de production. Il faut exécuter ce script après synchronisation avant de relancer la suite de tests.

## 5. Garde-fous et validation à refaire

- Le CSV de production mobilite_casa_settat_final.csv n'est pas modifié.
- Les 9 ancres RGPH 2014 et les 9 ancres RGPH 2024 sont protégées par un test de rapprochement HCP.
- Le test sur les métadonnées attend explicitement les libellés « Validation extrapolée » pour les lacunes 60 et 48 mois.
- Dernier résultat complet rapporté avant ces changements : 215 tests réussis, 0 échec, 67 % de couverture. Deux tests supplémentaires ont été ajoutés ; le nouveau total attendu est 217, à confirmer après régénération locale.
- Aucun résultat GitHub Actions n'est revendiqué dans cet audit.
