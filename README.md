# Income Level Predictor
Predict whether a person's income exceeds $50K/year based on census data using Decision Trees and Random Forest.
Dataset
**Source:** [Adult Census Income Dataset](https://www.kaggle.com/datasets/uciml/adult-census-income) (UCI ML Repository)

**Features (15 total):**
- **Demographic:** age, race, gender, native-country
- **Work-related:** workclass, occupation, hours-per-week
- **Education:** education, education-num
- **Financial:** capital-gain, capital-loss, fnlwgt
- **Personal:** marital-status, relationship

**Target:** 
- Income: `<=50K` or `>50K`

**Dataset size:** ~30,000 samples (after cleaning)

---

## Approach

### 1. Data Preprocessing
- Removed missing values (marked as `?`)
- One-hot encoded categorical features
- Binary encoding for target variable
- Train-test split (80-20) with stratification

### 2. Manual Decision Tree Implementation
Built a simplified decision tree from scratch using:
- Entropy calculation for measuring impurity
- Information gain for selecting best splits
- Recursive node splitting (single-feature demonstration)

**Note:** Manual implementation uses simplified logic for demonstration. Full multi-feature implementation done via sklearn.

### 3. Sklearn Decision Tree
- `DecisionTreeClassifier` with max_depth=5
- Feature importance analysis
- Confusion matrix evaluation

### 4. Random Forest
- Ensemble of 100 decision trees
- max_depth=10 for better generalization
- Feature importance ranking
- Performance comparison

---

## Key Insights

### Top Predictive Features (Random Forest):
1. **marital-status_Married-civ-spouse** — Married people earn more
2. **education-num** — Years of education strongly correlate with income
3. **capital-gain** — Investment income is a strong indicator
4. **age** — Experience/seniority matters
5. **hours-per-week** — More hours = higher income potential

### Model Comparison:
- **Manual Tree:** ~60-65% accuracy (single-feature baseline)
- **Sklearn Tree:** ~82-85% accuracy (full features, depth=5)
- **Random Forest:** ~85-88% accuracy (ensemble improvement!)

**Key Takeaway:** 
- Education and marital status are the strongest predictors of income >$50K
- Random Forest's ensemble approach provides 3-5% improvement over single tree
- Capital gain/loss features show that existing wealth predicts higher income

---

## Results

All visualizations saved in `results/` folder:

- `imp_features_sklearn.png` — Feature importance from single decision tree
- `top_imp_features_sklearn.png` — Top 10 features (sklearn tree)
- `imp_features_rf.png` — Feature importance from Random Forest
- `model_comparison.png` — Accuracy comparison across models

---

## Project Structure
```
Income-Level-Predictor/
├── Data/
│   └── adult.csv
├── Income_level_pred_Decision_trees.ipynb
├── results/
│   ├── imp_features_sklearn.png
│   ├── top_imp_features_sklearn.png
│   └── imp_features_rf.png
└── README.md
```

---

## What I Learned

1. **Decision Trees** are interpretable can see exact rules!
2. **Feature importance** reveals socioeconomic patterns
3. **Random Forests** improve accuracy through voting
4. **One-hot encoding** necessary for categorical features
5. **Real-world data** has missing values and needs cleaning

---

**Built with:** Python, pandas, scikit-learn, matplotlib, NumPy