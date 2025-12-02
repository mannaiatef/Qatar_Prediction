🏆 Qatar Football 2025 – Match Prediction ML
Description

Ce projet est un modèle de Machine Learning capable de prédire les résultats des matchs de football pour la Coupe Arabe / Coupe d’Asie 2025 au Qatar.
Le modèle utilise des données historiques (plus de 20 ans de résultats internationaux) pour estimer les probabilités de victoire, nul ou défaite pour chaque équipe.

Il fournit également un message clair indiquant le vainqueur prédit selon les données.

⚙️ Fonctionnalités

Analyse des performances des équipes sur leurs 5 derniers matchs

Calcul des stats offensives, défensives et taux de victoire

Modèle XGBoost pour classification multi-classes

Prévision des probabilités de victoire à domicile, nul, victoire à l’extérieur

Affichage du winner prédictif basé sur les probabilités

📦 Installation

Cloner le dépôt ou copier les fichiers dans votre dossier local :

git clone <votre_repo_url>


Installer les dépendances :

pip install pandas numpy scikit-learn xgboost


Placer le fichier results.csv (dataset des résultats internationaux) dans le même dossier que le script.

🏃 Exécution

Exécuter le script depuis VS Code ou le terminal :

python Qatar_Prediction_2025.py


Exemple de sortie :

Accuracy: 0.72
Log loss: 0.85
The predicted outcome is: Home win (Tunisia) (with 98.34% probability).
Based on the data, the predicted winner is: Tunisia.

🔧 Utilisation

Vous pouvez prédire un match entre deux équipes en modifiant la dernière ligne du script :

print(get_winner_from_prediction("Tunisia", "Qatar"))


Le script affichera :

Les probabilités pour Home Win, Draw, Away Win

Le vainqueur prédit basé sur les probabilités

📊 Tech Stack

Python 3.x

Pandas & NumPy (prétraitement des données)

Scikit-Learn (train/test split, métriques)

XGBoost (classification multi-classes)

⚠️ Limites

Ce modèle prédit uniquement les probabilités, pas le score exact.

Les résultats réels peuvent diverger du modèle, car le football reste imprévisible.

Les performances peuvent être améliorées en ajoutant plus de features : blessures, joueurs clés, lieu du match, etc.
