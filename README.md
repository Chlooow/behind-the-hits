# Behind the Hits

Prédiction de la popularité Spotify d'un morceau avec **PySpark** et **Spark MLlib**.

## Démo
Dashboard Databricks : [Dashboard AI/BI](https://dbc-2f9e4ce0-c928.cloud.databricks.com/dashboardsv3/01f200ae53a415a3bbf35701480edf20/published?o=7474648936950420)

## Prérequis
- Python 3.11 et [uv](https://docs.astral.sh/uv/)
- Un JDK, avec la variable `JAVA_HOME` définie (nécessaire à Spark)
- Un accès réseau (Kaggle et Wikidata)

## Installation
```bash
git clone 
```
une fois dans le repo faire:
```bash
uv sync
```

## Lancement
 
`main.py` est le point d'entrée du pipeline. Deux façons de le lancer : avec `make`, ou directement avec `uv`.
 
### Option 1 : avec make (macOS / Linux)
| Commande | Effet |
|---|---|
| `make install` | Installe les dépendances |
| `make test` | Lance les tests |
| `make quick` | Données, baseline et régression linéaire |
| `make all` | Pipeline complet (**plusieurs heures**) |
 
Sur macOS, si `make` est absent : `xcode-select --install`.
 
### Option 2 : sans make (tous systèmes)
```bash
uv run python main.py                        # vérifie que Spark démarre
uv run python main.py --steps silver,split   # étapes séparées par des virgules, sans espace
```
 
| Ordre | Étape | Rôle |
|---|---|---|
| 1 | `download` | Téléchargement des données (Kaggle) |
| 2 | `bronze` | Lecture et écriture en Parquet |
| 3 | `silver` | Nettoyage |
| 4 | `split` | Découpage train / test |
| 5 | `wikidata` | Collecte des métadonnées des artistes |
| 6 | `enrich` | Table enrichie |
| 7 | `baseline` | Prédiction par la moyenne |
| 8 | `linear`, `rf`, `gbt` | Modèles, Spotify seul |
| 9 | `*_enriched` | Avec Wikidata |
| 10 | `*_history` | Avec la notoriété de l'artiste |
| 11 | `*_combined` | Modèle combiné |
| 12 | `curves` | Courbes d'apprentissage |
| 13 | `bootstrap` | Test du gain apporté par Wikidata |
| 14 | `dashboard` | Export des tables pour Databricks |
 
`*` vaut `linear`, `rf` ou `gbt`. `linear_debug`, `rf_debug` et `gbt_debug` entraînent sur 1 % des données pour un essai rapide.
 
### Tout le pipeline
Préparation des données, à lancer en premier :
```bash
uv run python main.py --steps download,bronze,silver,split,wikidata,enrich
```
Puis les entraînements, à lancer un par un (certains durent plus d'une heure), par exemple :
```bash
uv run python main.py --steps baseline
uv run python main.py --steps linear
```
 
### Tests
```bash
uv run python -m unittest discover -s tests -t .
```

## Configuration
Fichier `configs/config.toml` :
- section `spark` : `master`, `app_name`, `driver_memory`, `shuffle_partitions`, `ui_enabled` (réduire `driver_memory` si la machine a peu de mémoire) ;
- section `paths` : dossiers des données et des modèles.

## Bibliothèques
Versions dans `pyproject.toml` et `uv.lock`.

| Bibliothèque | Usage |
|---|---|
| `pyspark` | Traitements et modèles (Spark MLlib) |
| `kagglehub` | Téléchargement des données |
| `dlt`, `requests` | Collecte Wikidata |
| `matplotlib` | Graphiques de résultats |

## Architecture
```
Kaggle ─► Raw ─► Bronze ─► Silver ─► Découpage ─┐
                                                ├─► Gold ─► Modèles ─► Export ─► Databricks
Wikidata (SPARQL + dlt) ────────────────────────┘
```

## Organisation du code
```
behind-the-hits/
├── configs/              # config.toml
├── data/                 # produit par le pipeline, non versionné
├── models/               # modèles sauvegardés, non versionné
├── notebooks/            # exploration, facultatif
├── src/
│   ├── eda.py
│   ├── config.py
│   ├── spark.py
│   ├── ingestion.py      # données brutes, Bronze, Wikidata
│   ├── preprocessing.py  # Silver et table enrichie
│   ├── split.py
│   ├── baseline.py
│   ├── features.py
│   ├── models.py
│   ├── dashboard.py
│   └── utils/
├── tests/
├── main.py               # point d'entrée
├── Makefile
└── pyproject.toml
```
## dépendances

Elle sont dans pyproject.toml

```bash
requires-python = ">=3.11"
dependencies = [
    "dlt[filesystem,parquet]>=1.34.0",
    "kagglehub>=1.0.3",
    "matplotlib>=3.11.2",
    "pyspark>=3.5,<3.6",
    "requests>=2.34.2",
]

[dependency-groups]
dev = [
    "ipykernel>=7.4.0",
    "pytest>=9.2.0",
    "ruff>=0.17.8",
]
