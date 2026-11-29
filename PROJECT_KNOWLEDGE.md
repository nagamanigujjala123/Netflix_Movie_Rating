# Netflix TV Show Clustering - Reverse-Engineered Knowledge

## Purpose

This repository contains an exploratory clustering study for grouping Netflix TV shows from catalogue attributes. It is not a movie-rating prediction model and it does not model viewer preferences or watch behavior.

The source material is a public Netflix catalogue snapshot whose titles were available through January 2021. The study answers one unsupervised-learning question: do TV shows form meaningful groups when represented only by structural and maturity attributes?

## Repository Contents

- `tv_groups_kmeans_vs_hierarchical.ipynb`: complete data preparation, clustering, visualization, comparison, and recommendation workflow.
- `README.md`: short project description.
- `.gitattributes`: standard Git text normalization configuration.

The repository does not contain `netflix_titles.csv`, although the notebook requires it. A matching Kaggle-style Netflix Movies and TV Shows dataset must be placed in the repository root before the notebook can run.

## Data Contract

The notebook expects a CSV with the following relevant columns:

| Column | Use |
|---|---|
| `type` | Filter to `TV Show` |
| `duration` | Parse `n Season(s)` into a numeric season count |
| `release_year` | Preserve the original release year |
| `rating` | Map maturity categories to a numeric ordinal |
| `listed_in` | Count comma-separated genres and identify the `Kids' TV` tag |
| `country` | Count comma-separated countries |
| `title` | Label entries in the 40-show dendrogram |

The analysis starts with 7,787 catalogue records. It filters to 2,410 TV shows and removes two records with unmapped maturity ratings, leaving 2,408 rows.

## Feature Pipeline

The model uses five features:

1. `seasons`
2. `release_year`
3. `maturity`
4. `n_genres`
5. `n_countries`

Feature derivation:

- `seasons = first integer in duration`
- `maturity = mapped age/rating ordinal`
- `n_genres = comma count + 1`
- `n_countries = 1 when country is missing/blank; otherwise comma count + 1`

The maturity mapping is:

- Kids: `TV-Y`, `TV-Y7`, `TV-Y7-FV`, `G`, `TV-G`
- Parental guidance: `PG`, `TV-PG`
- Teens: `PG-13`, `TV-14`
- Adults or not rated: `R`, `TV-MA`, `NC-17`, `UR`, `NR`

The maturity values are ordinal (`0` to `3`), not ratio measurements. Interpret differences cautiously.

## Modeling Decisions

### Why scaling matters

The notebook first runs K-Means on unscaled features. `release_year` dominates Euclidean distance because it is measured in hundreds while the other features are measured in small numbers. This produces release-year bands rather than balanced groups across all attributes.

`StandardScaler` is therefore applied to all five features. It produces a mean of zero and standard deviation of one for each feature. The main and comparison models use this scaled matrix.

### K-Means

- Algorithm: `KMeans`
- Candidate values: `k = 1..8`
- Selected value: `k = 4`
- Seed: `42`
- `n_init`: `10`

The elbow curve has no sharp inflection, so `k = 4` is a judgment rather than an automatic optimum. The increase for four clusters is still useful, and four groups are easier to interpret than larger solutions.

At `k = 4`, K-Means profiles are:

| Group | Size | Seasons | Release year | Maturity | Genres | Countries | Kids tag |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent adult one-season shows | 1,586 | 1.4 | 2017.0 | 2.5 | 2.6 | 1.1 | 0.9% |
| Kids and family shows | 596 | 1.7 | 2016.0 | 0.5 | 1.6 | 1.1 | 58.9% |
| Long-running older series | 160 | 6.3 | 2010.4 | 2.1 | 2.2 | 1.1 | 8.8% |
| International co-productions | 66 | 2.0 | 2013.9 | 1.2 | 2.0 | 3.5 | 51.5% |

The group names are derived by the human reader; clustering supplies only labels.

### Hierarchical clustering

- Algorithm: `AgglomerativeClustering`
- Linkage: `Ward`
- Clusters: `4`
- Deterministic for the same data and configuration
- A 40-show random sample is used to draw the dendrogram

Ward clustering minimizes the increase in within-cluster variance during merges. It provides a tree that can be cut at different numbers of clusters, unlike K-Means, but it is more expensive for larger catalogues.

At `k = 4`, Ward profiles are:

| Group | Size | Seasons | Release year | Maturity | Genres | Countries | Kids tag |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,167 | 1.3 | 2016.5 | 2.3 | 2.9 | 1.1 | 3.2% |
| 1 | 1,009 | 1.6 | 2017.2 | 1.5 | 1.6 | 1.1 | 32.0% |
| 2 | 167 | 5.9 | 2009.1 | 2.0 | 2.3 | 1.1 | 11.4% |
| 3 | 65 | 1.9 | 2013.8 | 1.2 | 1.9 | 3.5 | 52.3% |

## Evaluation

Both methods are compared on the scaled data using:

- Silhouette score: higher is better
- Davies-Bouldin score: lower is better
- Calinski-Harabasz score: higher is better
- Adjusted Rand Index: compares the two labelings independently of label numbers

At `k = 4`, measured results are:

| Metric | K-Means | Hierarchical Ward |
|---|---:|---:|
| Silhouette | 0.367 | 0.289 |
| Davies-Bouldin | 1.127 | 1.303 |
| Calinski-Harabasz | 670.990 | 581.387 |
| Adjusted Rand Index | 0.389 across methods | 0.389 across methods |

K-Means performs better on all three internal cluster metrics. The Adjusted Rand Index shows partial but not strong agreement.

The models agree most strongly on the international co-production and long-running older-series groups. They substantially disagree in the large adult/kids side of the catalogue.

## Feature-Sensitivity Finding

A final K-Means run removes `n_countries`.

- With `n_countries`: `[1586, 596, 160, 66]`
- Without `n_countries`: `[1594, 593, 162, 59]`

This indicates that `n_countries` contributes little to the overall partition except making the small international co-production group more distinctive.

## Business Interpretation

The strongest operational recommendation is to use the K-Means kids/family group as a candidate source for a manually reviewed kids catalogue row.

This is appropriate only as a starting aid:

- Clusters are descriptive, not known customer segments.
- The catalogue does not contain user ratings, watch sessions, watch time, retention, or preference feedback.
- The group percentages include catalogue availability, not audience demand.
- The kid tag is used only for interpretation after clustering.
- The `0.9%` and `58.9%` tag percentages are descriptive concentrations, not classifier accuracy.
- A human should review titles before production use.

## Reproducibility and Quality Gaps

The notebook is a proof of concept, not a production pipeline:

- The input CSV is missing.
- There is no `requirements.txt`, `environment.yml`, or pinned dependency set.
- There is no train/test split because unsupervised clustering does not require one.
- The notebook mixes transformation, fitting, analysis, and presentation in a single script.
- Cluster IDs are remapped by descending cluster size for presentation. This is not a stable public API contract.
- Random seed and `n_init` are fixed, but only K-Means is reseeded.
- The 40-show dendrogram sample depends on pandas/sample behavior and a fixed seed.
- Missing countries are converted to a count of one rather than excluded or marked as missing.
- Maturity is a manually defined ordinal approximation.
- Genre and country fields are treated as count features, losing individual names and interactions.
- A few maturity ratings do not map and are dropped.
- The notebook does not persist labels or model artifacts.
- Internal clustering metrics do not establish that the clusters represent real customer behavior.

## Recommended Future Architecture

1. Add a versioned, documented data source and data provenance.
2. Add pinned dependencies and a tested Python environment.
3. Separate data loading, cleaning, feature engineering, fitting, evaluation, and export.
4. Persist a preprocessing pipeline containing `StandardScaler` plus the model.
5. Store feature names and cluster profiles in a machine-readable artifact.
6. Give cluster IDs stable, semantic names through a separately versioned interpretation map.
7. Add automated tests for:
   - maturity mapping completeness
   - season parsing
   - missing-country handling
   - scaled feature dimensions and means
   - K-Means determinism
   - expected cluster-count bounds
   - profile and export schemas
8. Test alternative encodings instead of maturity ordinals and raw genre/country counts.
9. Compare additional candidate features such as explicit genre vectors, language, runtime, or catalogue text.
10. Add stability analysis across bootstrap samples or random seeds.
11. Add sensitivity analysis across feature subsets and scaling choices.
12. Keep K-Means as the baseline unless repeated validation shows a meaningful gain from another method.

## Known Technical Constraints

- K-Means is suitable for approximately spherical, equal-scale clusters but can be sensitive to outliers.
- `seasons` and `release_year` remain influential after scaling, and `seasons` has an extreme maximum of 16.
- Hierarchical Ward memory and runtime grow quickly with catalogue size.
- Euclidean distance on ordinal and count features is a modeling assumption.
- Missingness and zero/one counts can reflect catalogue data quality rather than real content properties.
- Cluster groups may change substantially when the source snapshot or feature definition changes.

## Safe Interpretation

Use the resulting groups only as:

- A catalogue segmentation aid
- A starting point for human-curated rows or collections
- A comparison of unsupervised algorithms
- A way to study whether simple catalogue attributes create interpretable patterns

Do not use them as:

- Viewer recommendation evidence
- Ratings or watch propensity predictions
- Proof that genres or maturity categories imply customer behavior
- Ground truth for supervised label generation
