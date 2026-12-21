# Couche analytique dérivée — proposition intégrée

## Objectif

Cette couche reprend le principe utile observé dans le dépôt Zakaria-codes/analyse :
séparer les valeurs publiées dans le CSV de production et les calculs analytiques
complémentaires. Elle est adaptée à l'architecture existante de `analyse2`.

## Garanties

- `mobilite_casa_settat_final.csv` n'est jamais écrit ni modifié.
- Les lignes `Reelle_Officielle` et `Calculee_Donnees_Reelles` ne sont jamais
  corrigées par la réconciliation du taux d'urbanisation.
- Les valeurs historiques `Variation_Mensuelle_Pct` et
  `Variation_Annuelle_Pct` restent intactes.
- Les colonnes recalculées portent des noms distincts et sont produites sur une copie.
- Les variations mensuelles et annuelles utilisent des décalages calendaires exacts
  (1 et 12 mois), sans franchir les lacunes.
- Aucune donnée dérivée ni manifeste pré-calculé n'est livré : les résultats doivent
  être produits à partir du CSV présent dans le dépôt.

## Utilisation

```python
import pandas as pd
from src.derived_layer import apply_derived_analytical_layer

raw = pd.read_csv("mobilite_casa_settat_final.csv", low_memory=False)
analytical, report = apply_derived_analytical_layer(raw)

# raw reste inchangé ; analytical contient les colonnes dérivées.
print(report["urbanization_cells_recalculated"])
```

## Limites et prochaine étape

Cette première intégration expose une API isolée et testée. Elle n'est pas branchée
automatiquement au chargeur UI : l'application continue donc d'afficher les données
de production existantes jusqu'à une revue méthodologique et une décision explicite
sur les vues/exportations qui doivent consommer les indicateurs dérivés.
