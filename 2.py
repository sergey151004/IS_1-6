import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score
)

from sklearn.model_selection import GridSearchCV

# ==========================================
# 1. ЗАГРУЗКА ДАННЫХ
# ==========================================

df = pd.read_csv("telecom_churn.csv")

# ==========================================
# 2. РАЗДЕЛЕНИЕ НА X И Y
# ==========================================

X = df.drop("churn", axis=1)
y = df["churn"]

# ==========================================
# 3. ПОИСК ЧИСЛОВЫХ И КАТЕГОРИАЛЬНЫХ ПОЛЕЙ
# ==========================================

categorical_features = X.select_dtypes(
    include=["object", "string"]
).columns

numeric_features = X.select_dtypes(
    include=["number"]
).columns

# ==========================================
# 4. TRAIN / TEST
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# ==========================================
# 5. АНАЛИЗ ДИСБАЛАНСА КЛАССОВ
# ==========================================

print("\nРаспределение классов:")
print(y.value_counts())

print("\nДоли классов:")
print(y.value_counts(normalize=True))

# ==========================================
# 6. PIPELINE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        )
    )
])

# ==========================================
# 7. БАЗОВАЯ МОДЕЛЬ
# ==========================================

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Базовая модель")
plt.show()

# ==========================================
# 9. GRID SEARCH
# ==========================================

param_grid = {

    "model__max_depth": [
        5,
        10,
        15,
        20,
        None
    ],

    "model__min_samples_split": [
        2,
        5,
        10
    ],

    "model__min_samples_leaf": [
        1,
        2,
        4
    ],

    "model__criterion": [
        "gini",
        "entropy"
    ]
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid.fit(X_train, y_train)

# ==========================================
# 10. ЛУЧШИЕ ПАРАМЕТРЫ
# ==========================================

print("\nЛучшие параметры:")
print(grid.best_params_)

print("\nЛучший F1:")
print(grid.best_score_)

# ==========================================
# 11. ФИНАЛЬНАЯ МОДЕЛЬ
# ==========================================

best_model = grid.best_estimator_

best_model.fit(X_train, y_train)

y_pred_final = best_model.predict(X_test)

# ==========================================
# 12. ИТОГОВЫЕ МЕТРИКИ
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred_final
)

precision = precision_score(
    y_test,
    y_pred_final
)

recall = recall_score(
    y_test,
    y_pred_final
)

f1 = f1_score(
    y_test,
    y_pred_final
)

print("\nФИНАЛЬНЫЕ МЕТРИКИ")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-score :", round(f1, 4))

print("\nПолный отчет")

print(
    classification_report(
        y_test,
        y_pred_final
    )
)

# ==========================================
# 13. ROC CURVE
# ==========================================

y_proba = best_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_proba
)

auc = roc_auc_score(
    y_test,
    y_proba
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.show()

print("\nAUC-ROC:", round(auc, 4))

# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred_final
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Оптимизированная модель")

plt.show()

# ==========================================
# 15. ВАЖНОСТЬ ПРИЗНАКОВ
# ==========================================

model = best_model.named_steps["model"]

feature_names = (
    best_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nТОП-10 ВАЖНЕЙШИХ ПРИЗНАКОВ")

print(
    importance_df.head(10)
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title(
    "Топ-10 важных признаков"
)

plt.show()

# ==========================================
# 16. СРАВНЕНИЕ СО СТАРОЙ МОДЕЛЬЮ
# ==========================================

comparison = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ],

    "Old Model": [
        0.9496,
        np.nan,
        np.nan,
        np.nan
    ],

    "New Model": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

print("\nСРАВНЕНИЕ МОДЕЛЕЙ")

print(comparison)