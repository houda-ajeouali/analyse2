# Accessibilité piétonne — Casablanca

## Objectif

Compléter les buffers euclidiens existants (400/500/800 m à vol d'oiseau) par
une analyse fondée sur les distances de plus court chemin dans un réseau viaire
piéton OpenStreetMap (OSM). Le périmètre initial est Casablanca.

## Installation

La dépendance `osmnx` est déclarée dans `requirements.txt`. Depuis
l'environnement Python du projet :

```powershell
python -m pip install -r requirements.txt
python scripts/collect_pedestrian_network.py
```

L'extraction nécessite une connexion Internet et interroge les services
OpenStreetMap/Nominatim. Elle est exécutée manuellement, jamais au démarrage
de Streamlit. Le graphe GraphML et son fichier de métadonnées sont écrits dans
`data/geographic/pedestrian/`.

## Méthode

- Extraction du réseau `walk` OSM pour Casablanca.
- Projection métrique en EPSG:32629.
- Accrochage de chaque station au nœud piéton le plus proche.
- Calcul des distances par Dijkstra sur les longueurs d'arêtes OSM.
- Budgets temporels par défaut : 5, 10 et 15 minutes, à 4,5 km/h.
- Comptage des nœuds et arêtes atteignables dans chaque budget.
- Géométrie de service cartographique : tampon des segments accessibles.

## Interprétation et limites

Les distances réseau sont plus pertinentes que les buffers euclidiens pour
étudier les cheminements, mais elles restent conditionnées par l'exhaustivité
et le balisage OSM (accès piéton, barrières, passages, escaliers, travaux).
La vitesse de 4,5 km/h est une hypothèse paramétrable, pas une mesure terrain.

Les polygones produits par `build_station_service_area` sont des corridors
tamponnés autour des arêtes accessibles. Ils ne sont pas des isochrones exactes,
ne représentent pas la population couverte et ne doivent pas être présentés
comme une couverture réelle sans validation complémentaire.

Les résultats ne doivent pas être comparés à des années historiques : le graphe
OSM décrit le réseau cartographié au moment de l'extraction. La géométrie
historique du réseau piéton n'est pas reconstruite.

## Licence et provenance

Données © OpenStreetMap contributors, licence ODbL 1.0. Conserver l'attribution
OSM et le fichier de métadonnées avec chaque extraction. Respecter les
conditions d'utilisation des services de géocodage et de téléchargement.
