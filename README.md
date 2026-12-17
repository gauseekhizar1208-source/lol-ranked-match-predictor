# Ranked Match Predictor: LoL at 10 Minutes

Predict the winner of a League of Legends Diamond ranked game using only the statistics from the first 10 minutes.

- **Type:** binary classification (`blueWins` = 1 if the blue team wins, 0 otherwise)
- **Model:** Random Forest (scikit-learn `RandomForestClassifier`)
- **Dataset:** [League of Legends Diamond Ranked Games (10 min)](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min) on Kaggle: 9,879 games × 40 columns, balanced classes (50.1% / 49.9%)

## Files

| File | Contents |
|---|---|
| `D14_P06_GauseeKhizar.ipynb` | Full notebook: all 13 steps with code and outputs |
| `high_diamond_ranked_10min.csv` | Dataset |
| `D14_P06_GauseeKhizar_Report.pdf` | Project report |

## Steps

1. **Cleaning:** no missing values and no duplicates. Dropped `gameId` and 11 mirror or derived columns. Outliers were found with the 1.5 × IQR rule. The impossible wards-placed values (up to 276 in 10 minutes) were capped at the 99th percentile.
2. **EDA:** gold and XP difference are the strongest signals. First blood and the first dragon help. Wards barely matter.
3. **Features:** added KDA, CS difference, dragon difference and ward difference. `SelectKBest(f_classif, k=15)` keeps the 15 best features.
4. **Model:** 80/20 stratified split. Nine Random Forest settings were compared (number of trees, depth, leaf size).

## Results

Final model: `RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10)`

| Accuracy | Precision | Recall | F1 | Specificity | AUC |
|---|---|---|---|---|---|
| 0.722 | 0.723 | 0.717 | 0.720 | 0.726 | 0.800 |

The model is well above the 50% chance level. Most of the remaining errors come from what happens after minute 10.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook D14_P06_GauseeKhizar.ipynb
```

## Project Guide
This project was completed under the guidance of
*Dr. Anjum Y. Mansuri*, Assistant Professor, Computer Applications,
LJ Institute of Computer Applications, LJ University, Ahmedabad.
GitHub: [@anjum-mansuri](https://github.com/anjum-mansuri)

Course: ML-I Lab (IMCA Sem V) | Project ID: P06
