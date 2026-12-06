# Régression linéaire par moindres carrés : trois méthodes numériques

Projet de data science réalisé par **ABOUE Kuassi Epiphane Cédric Cyrus** (génie mathématiques et modélisation, UNSTIM/ENSGMM).

## Objectif

Prédire la progression du diabète un an après le diagnostic à partir de 10 mesures cliniques (jeu de données *Diabetes* de scikit-learn, 442 patients), en résolvant le problème de moindres carrés

    min_beta ||y - X beta||^2

de trois façons : équations normales, factorisation QR et décomposition en valeurs singulières (SVD). On compare ensuite leur stabilité numérique et on termine par une régression ridge dont le paramètre est choisi par validation croisée.

## Contenu du projet

- `projet_moindres_carres_diabetes.ipynb` : le notebook complet (code, résultats et graphiques)
- `requirements.txt` : les bibliothèques nécessaires

## Étapes

1. Exploration des données et matrice de corrélation
2. Séparation apprentissage / test (80 % / 20 %)
3. Résolution par équations normales, QR et SVD, et vérification contre scikit-learn
4. Évaluation du modèle (RMSE, R², analyse des résidus)
5. Expérience sur la stabilité numérique : ajustement polynomial de exp(x), où les équations normales perdent en précision alors que QR et SVD restent exactes
6. Régression ridge calculée par SVD, avec choix de lambda par validation croisée à 5 blocs

## Principaux résultats

- Les trois méthodes donnent les mêmes coefficients sur ce jeu de données (écart de l'ordre de 1e-11).
- Modèle linéaire : R² = 0,45 et RMSE = 53,9 sur le jeu de test.
- Expérience polynomiale : à partir du degré 8 environ, les équations normales stagnent autour de 1e-8 alors que QR et SVD atteignent 1e-15, car cond(A^T A) = cond(A)^2.
- Ridge : lambda optimal d'environ 0,002, gain négligeable (RMSE test 53,79 contre 53,85).

## Exécution

```
pip install -r requirements.txt
jupyter notebook projet_moindres_carres_diabetes.ipynb
```

## Pistes d'amélioration

Modèles non linéaires (forêts aléatoires), lasso pour la sélection de variables, validation croisée répétée.
