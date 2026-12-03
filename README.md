# Geospatial Pedestrian Activity Engine (GPAE)

[![Paper DOI](https://img.shields.io/badge/Paper-10.1016%2Fj.tbs.2026.101422-blue)](https://doi.org/10.1016/j.tbs.2026.101422)
[![Dataset DOI](https://img.shields.io/badge/Dataset-10.17028%2Frd.lboro.33122717.v1-green)](https://doi.org/10.17028/rd.lboro.33122717.v1)

An end-to-end GeoAI framework for predicting high-resolution, city-wide pedestrian flows to support pedestrian-centric urban regeneration. Developed at **Loughborough University**, this engine integrates multi-source spatial data, built-environment features, and observational pedestrian counts across a $10\text{ m} \times 10\text{ m}$ spatial grid.

---

## 📖 Associated Research Paper:

This repository documents the methodology and analytical architecture introduced in:

> **Shamroukh, M., Natapov, A., & Larimian, T. (2026).** A predictive geospatial engine for city-wide pedestrian-centric urban regeneration. *Travel Behaviour and Society*, 46, 101422. [https://doi.org/10.1016/j.tbs.2026.101422](https://doi.org/10.1016/j.tbs.2026.101422)

---

## 📊 Produced Dataset & Model Architecture

The engine was applied to generate high-resolution pedestrian flow predictions across a densified $10\text{-meter}$ road network grid in **Loughborough Town, UK**.

* **Model Architecture:** LightGBM Regression validated via leakage-safe spatial Leave-One-Out Cross-Validation (29-site LOOCV)
* **Predictive Accuracy:** $R^2 = 0.89$, Mean Absolute Error ($\text{MAE} = 400$)
* **Sampling Resolution:** Densified road network grid at $10\text{-meter}$ intervals ($\text{EPSG:27700}$)
* **Dataset Repository:** [Loughborough University Research Repository](https://doi.org/10.17028/rd.lboro.33122717.v1)
* **Funding:** UK Government’s Towns Fund as part of the *Loughborough Town Deal Project*

---

## ⚙️ GPFE Analytical Pipeline (Pseudocode)

Because primary spatial and observational datasets contain sensitive/licensed municipal records, the core workflow is documented below as an end-to-end analytical pseudocode pipeline:

```text
Step 1:  Begin
Step 2:  Import spatial and observational datasets, harmonize CRS to EPSG:27700, 
         and clip layers to the study-area boundary.
Step 3:  Clean vector layers for streets, greenspace, pavements, and buildings by 
         removing invalid or duplicate geometries.
Step 4:  Categorize Points of Interest (POIs) by matching standardized text 
         attributes against ordered keyword dictionaries.
Step 5:  Preprocess observational pedestrian count data from WiFi scanners and 
         video surveys by de-duplicating, filtering outliers, and aggregating temporally.
Step 6:  Generate a 10x10m spatial grid across the study area and extract 
         built-environment, accessibility, and contextual features for each cell centroid.
Step 7:  Align observed pedestrian survey counts to spatial grid cells to separate 
         labelled and unlabelled sets.
Step 8:  Handle missing values using median imputation and construct composite 
         predictors including environmental entropy, composite accessibility indices, 
         and remoteness penalty.
Step 9:  Normalize continuous predictors and export the engineered dataset.
Step 10: Apply the zero-mask rule to classify grid cells into pedestrian-active 
         and non-active sets, assigning zero flow to non-active cells.
Step 11: Prepare regression targets on active cells using a log transformation (log1p).
Step 12: Evaluate candidate regression models (Linear Regression, Poly+Interactions, 
         Decision Tree, Random Forest, XGBoost, LightGBM) using leakage-safe spatial 
         29-site LOOCV with dynamic IDW recalculation.
Step 13: Select the optimal model that minimizes cross-validated error metrics 
         (LightGBM) and perform post-hoc SHAP interpretability analysis.
Step 14: Predict flow values for active grid cells across the full town grid, 
         back-transform predictions to original scale, and construct the town-wide 
         flow surface.
Step 15: Export final town-wide prediction maps, raster outputs, validation 
         performance metrics, and interpretation figures.
Step 16: End
```

---

## 📐 Core Mathematical Formulations

### 1. Environmental Entropy (Shannon's Entropy)
Quantifies land-use diversity and mixed-use intensity within each spatial unit (Shannon, 1948):

$$H = -\sum_{i=1}^{n} p(i) \ln p(i)$$

* $H$: Entropy value (higher values indicate a more diverse, mixed-use environment).
* $p(i)$: Proportion of functional category $i$ relative to all categories in the local area.
* $n = 5$: Total number of functional categories (*Daily necessity*, *Social & leisure*, *Institutional*, *Transit*, and *Residential*).

### 2. Functional Composite Index
Applied independently across all five functional categories to capture both proximity and local agglomeration:

$$\text{Composite Index} = (1 - \text{Scaled Distance Decay}) \times \text{Scaled Density}$$

* **Accessibility Score $(1 - \text{Scaled Distance Decay})$:** Inverts Euclidean distance to the nearest category feature so that $1$ represents maximum accessibility.
* **Concentration Score $(\text{Scaled Density})$:** Normalized count of relevant features within a $100\text{-metre}$ radius.

### 3. Zero Geospatial Mask & Final Prediction
Non-viable pedestrian zones (e.g., restricted areas exceeding physical distance thresholds $\text{Dist}_{\text{Feature}, i}$) are filtered prior to regression inference using a binary indicator mask $M_i \in \{0, 1\}$:

$$\hat{y}_i = (1 - M_i) \cdot \left(\exp(\hat{z}_i) - 1\right)$$

* $\hat{y}_i$: Predicted pedestrian footfall for grid cell $i$.
* $\exp(\hat{z}_i) - 1$: Back-transformed count prediction from the $\log(1 + y)$ scale using feature vector $\mathbf{x}_i$.
* $M_i$: Binary filter ($M_i = 1 \implies \hat{y}_i = 0$ in non-viable cells; $M_i = 0 \implies$ active prediction).

---

## 🧠 Candidate Model Hyperparameters

All models were benchmarked under identical spatial 29-site LOOCV conditions:

| Model | Hyperparameters |
| :--- | :--- |
| **Linear Regression** | Default `scikit-learn` implementation, no regularisation |
| **Linear Regression (Poly+Interactions)** | Polynomial `degree = 2` (interaction terms included, no bias term); Ridge regularisation, `alpha = 1.0` |
| **Decision Tree** | `max_depth = 6`; `min_samples_split = 15`; `min_samples_leaf = 7`; `min_impurity_decrease = 0.005` |
| **Random Forest** | `n_estimators = 75`; `max_depth = 8`; `min_samples_split = 12`; `min_samples_leaf = 6`; `max_features = 'sqrt'`; `min_impurity_decrease = 0.005` |
| **XGBoost** | `n_estimators = 60`; `max_depth = 4`; `learning_rate = 0.05`; `min_child_weight = 5`; `gamma = 0.2`; `subsample = 0.75`; `colsample_bytree = 0.75`; `reg_alpha = 0.2`; `reg_lambda = 1.0`; `early_stopping_rounds = 8` |
| **LightGBM (Selected)** | `n_estimators = 60`; `max_depth = 4`; `learning_rate = 0.05`; `min_child_samples = 12`; `min_split_gain = 0.01`; `reg_alpha = 0.2`; `reg_lambda = 1.0`; `subsample = 0.75`; `colsample_bytree = 0.75`; `num_leaves = 20`; `early_stopping_rounds = 8` |

---

## 👥 Contact & Authors

* **Mohamed Shamroukh** | Loughborough University | [m.shamroukh@lboro.ac.uk](mailto:m.shamroukh@lboro.ac.uk)
* **Dr. Asya Natapov** | Loughborough University
* **Dr. Taimaz Larimian** | Loughborough University

---

## 📚 Citation

If you use this methodology, codebase structure, or the Loughborough pedestrian dataset in your academic work, please cite both the paper and the dataset:

### Journal Article
```bibtex
@article{Shamroukh2026Engine,
  author  = {Shamroukh, Mohamed and Natapov, Asya and Larimian, Taimaz},
  title   = {A predictive geospatial engine for city-wide pedestrian-centric urban regeneration},
  journal = {Travel Behaviour and Society},
  volume  = {46},
  pages   = {101422},
  year    = {2026},
  doi     = {10.1016/j.tbs.2026.101422},
  url     = {https://doi.org/10.1016/j.tbs.2026.101422}
}
```

### Dataset
```bibtex
@dataset{Shamroukh2026Pedestrian,
  author    = {Mohamed Shamroukh and Asya Natapov and Taimaz Larimian},
  title     = {Pedestrian flow predictions dataset for Loughborough Town, UK},
  publisher = {Loughborough University},
  year      = {2026},
  doi       = {10.17028/rd.lboro.33122717.v1},
  url       = {https://doi.org/10.17028/rd.lboro.33122717.v1}
}
```
> Shamroukh, Mohamed; Natapov, Asya; Larimian, Taimaz (2026). *Pedestrian flow predictions dataset for Loughborough Town, UK*. Loughborough University. Dataset. [https://doi.org/10.17028/rd.lboro.33122717.v1](https://doi.org/10.17028/rd.lboro.33122717.v1)
