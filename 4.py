# ==========================================================
# Практическая работа №4
# ==========================================================



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import (
    train_test_split,
    learning_curve,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    f1_score,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE

# ==========================================================
# 1. Загрузка данных
# ==========================================================

wine = datasets.load_wine()

X = wine.data
y = wine.target

print("=" * 60)
print("ДАТАСЕТ WINE")
print("=" * 60)

print(f"Количество объектов: {X.shape[0]}")
print(f"Количество признаков: {X.shape[1]}")
print(f"Количество классов: {len(wine.target_names)}")

# ==========================================================
# 2. Разделение данных
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ==========================================================
# Функция оценки
# ==========================================================

def evaluate_model(model, model_name):

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        target_names=wine.target_names,
        output_dict=True
    )

    macro_f1 = report["macro avg"]["f1-score"]

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=wine.target_names
        )
    )

    print(f"Macro F1 = {macro_f1:.4f}")

    fig, ax = plt.subplots(figsize=(6, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=wine.target_names,
        cmap="Blues",
        ax=ax
    )

    plt.title(model_name)
    plt.show()

    return macro_f1

# ==========================================================
# Базовая модель
# ==========================================================

print("\nБАЗОВАЯ МОДЕЛЬ")

baseline_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

baseline_f1 = evaluate_model(
    baseline_model,
    "Базовый Random Forest"
)

# ==========================================================
# Random Forest + class_weight
# ==========================================================

balanced_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

balanced_f1 = evaluate_model(
    balanced_model,
    "Random Forest + class_weight"
)

# ==========================================================
# Применение SMOTE
# ==========================================================

print("\nПРИМЕНЕНИЕ SMOTE")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nРазмер до SMOTE:")
print(X_train.shape)

print("\nРазмер после SMOTE:")
print(X_train_smote.shape)

rf_smote = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_smote.fit(X_train_smote, y_train_smote)

y_pred_smote = rf_smote.predict(X_test)

print("\nRandom Forest + SMOTE")

print(
    classification_report(
        y_test,
        y_pred_smote,
        target_names=wine.target_names
    )
)

smote_f1 = f1_score(
    y_test,
    y_pred_smote,
    average="macro"
)

print(f"Macro F1 = {smote_f1:.4f}")

# ==========================================================
# Выбор лучшей модели
# ==========================================================

scores = {
    "Baseline": baseline_f1,
    "ClassWeight": balanced_f1,
    "SMOTE": smote_f1
}

best_name = max(scores, key=scores.get)

print("\n" + "=" * 60)
print("ЛУЧШАЯ МОДЕЛЬ")
print("=" * 60)

print(best_name)
print(f"Macro F1 = {scores[best_name]:.4f}")

if best_name == "SMOTE":
    best_model = rf_smote
elif best_name == "ClassWeight":
    best_model = balanced_model
else:
    best_model = baseline_model

# ==========================================================
# Кривые обучения
# ==========================================================

print("\nПОСТРОЕНИЕ КРИВЫХ ОБУЧЕНИЯ")

train_sizes, train_scores, val_scores = learning_curve(
    estimator=best_model,
    X=X,
    y=y,
    cv=3,
    scoring="f1_macro",
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(9, 6))

plt.plot(
    train_sizes,
    train_mean,
    marker="o",
    label="Train F1"
)

plt.plot(
    train_sizes,
    val_mean,
    marker="o",
    label="Validation F1"
)

plt.title("Learning Curve")
plt.xlabel("Размер обучающей выборки")
plt.ylabel("Macro F1")
plt.legend()
plt.grid(True)

plt.show()

# ==========================================================
# Анализ кривых обучения
# ==========================================================

gap = train_mean[-1] - val_mean[-1]

print("\nАНАЛИЗ КРИВЫХ ОБУЧЕНИЯ")

if gap > 0.1:
    print("Есть признаки переобучения.")
else:
    print("Сильного переобучения не обнаружено.")

if val_mean[-1] > val_mean[0]:
    print("Модель продолжает улучшаться при росте данных.")
else:
    print("Дополнительные данные вряд ли сильно помогут.")

# ==========================================================
# Pipeline
# ==========================================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(random_state=42))
])

# ==========================================================
# GridSearchCV
# ==========================================================

param_grid = {
    "rf__n_estimators": [50, 100],
    "rf__max_depth": [5, 10, None]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("\n" + "=" * 60)
print("ЛУЧШИЕ ПАРАМЕТРЫ")
print("=" * 60)

print(grid.best_params_)

# ==========================================================
# Итоговая модель
# ==========================================================

best_grid_model = grid.best_estimator_

y_pred_grid = best_grid_model.predict(X_test)

grid_f1 = f1_score(
    y_test,
    y_pred_grid,
    average="macro"
)

print("\nОТЧЕТ ЛУЧШЕЙ МОДЕЛИ")

print(
    classification_report(
        y_test,
        y_pred_grid,
        target_names=wine.target_names
    )
)

print(f"Итоговый Macro F1 = {grid_f1:.4f}")

# ==========================================================
# Итоговая таблица
# ==========================================================

results = pd.DataFrame({
    "Шаг": [
        "Базовая модель (Практика 3)",
        "+ SMOTE / class_weight",
        "+ GridSearchCV"
    ],
    "Макро-F1 (test)": [
        round(baseline_f1, 4),
        round(max(smote_f1, balanced_f1), 4),
        round(grid_f1, 4)
    ]
})

print("\n" + "=" * 60)
print("ИТОГОВАЯ ТАБЛИЦА")
print("=" * 60)

print(results)

# ==========================================================
# Итоговый вывод
# ==========================================================

best_final = max(
    baseline_f1,
    smote_f1,
    balanced_f1,
    grid_f1
)

print("\n" + "=" * 60)
print("ИТОГОВЫЙ ВЫВОД")
print("=" * 60)

print(f"Лучшее значение Macro-F1 = {best_final:.4f}")

if best_final == grid_f1:
    print("Лучший результат получен после GridSearchCV.")
elif best_final == smote_f1:
    print("Лучший результат получен после применения SMOTE.")
elif best_final == balanced_f1:
    print("Лучший результат получен после class_weight='balanced'.")
else:
    print("Базовая модель оказалась лучшей.")

print("\nПрактическая работа №4 завершена.")