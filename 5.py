# ==========================================
# Практическая работа №5
# Интеллектуальные системы
# Решение задачи регрессии для прогнозирования
# Оценка стоимости домов (California Housing)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. Загрузка датасета
# ==========================================

housing = fetch_california_housing(as_frame=True)

df = housing.frame

print("Размер датасета:", df.shape)
print("\nПервые 5 строк:")
print(df.head())

print("\nОписание данных:")
print(df.describe())

# ==========================================
# 2. Исследование целевой переменной
# ==========================================

target = "MedHouseVal"

plt.figure(figsize=(8, 5))
sns.histplot(df[target], bins=30, kde=True)
plt.title("Гистограмма целевой переменной (MedHouseVal)")
plt.xlabel("Стоимость дома")
plt.ylabel("Количество объектов")
plt.grid(True)
plt.show()

# ==========================================
# 3. Выбор наиболее понятных признаков
# ==========================================
# MedInc - средний доход района
# AveRooms - среднее количество комнат
# HouseAge - возраст дома

features = ["MedInc", "AveRooms", "HouseAge"]

for feature in features:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=df,
        x=feature,
        y=target,
        alpha=0.5
    )
    plt.title(f"Связь {feature} и стоимости дома")
    plt.xlabel(feature)
    plt.ylabel("MedHouseVal")
    plt.grid(True)
    plt.show()

# ==========================================
# Подготовка данных
# ==========================================

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Линейная регрессия
# ==========================================

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

y_pred_linear = linear_model.predict(X_test)

# ==========================================
# Метрики линейной модели
# ==========================================

mae_linear = mean_absolute_error(y_test, y_pred_linear)
mse_linear = mean_squared_error(y_test, y_pred_linear)
r2_linear = r2_score(y_test, y_pred_linear)

print("\n" + "=" * 50)
print("ЛИНЕЙНАЯ РЕГРЕССИЯ")
print("=" * 50)

print(f"MAE = {mae_linear:.4f}")
print(f"MSE = {mse_linear:.4f}")
print(f"R2  = {r2_linear:.4f}")

# ==========================================
# Коэффициенты модели
# ==========================================

print("\nКоэффициенты модели:")

for feature, coef in zip(features, linear_model.coef_):
    print(f"{feature}: {coef:.4f}")

print(f"\nСвободный член (intercept): {linear_model.intercept_:.4f}")

# ==========================================
# Интерпретация коэффициентов
# ==========================================

print("\nИнтерпретация коэффициентов:")

for feature, coef in zip(features, linear_model.coef_):

    if coef > 0:
        print(
            f"При увеличении признака {feature} на 1 единицу "
            f"прогнозируемая стоимость дома увеличивается "
            f"в среднем на {coef:.4f} единиц."
        )
    else:
        print(
            f"При увеличении признака {feature} на 1 единицу "
            f"прогнозируемая стоимость дома уменьшается "
            f"в среднем на {abs(coef):.4f} единиц."
        )

# ==========================================
# Дерево решений
# ==========================================

tree_model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

tree_model.fit(X_train, y_train)

y_pred_tree = tree_model.predict(X_test)

# ==========================================
# Метрики дерева решений
# ==========================================

mae_tree = mean_absolute_error(y_test, y_pred_tree)
r2_tree = r2_score(y_test, y_pred_tree)

print("\n" + "=" * 50)
print("ДЕРЕВО РЕШЕНИЙ")
print("=" * 50)

print(f"MAE = {mae_tree:.4f}")
print(f"R2  = {r2_tree:.4f}")

# ==========================================
# Сравнение моделей
# ==========================================

print("\n" + "=" * 50)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 50)

comparison = pd.DataFrame({
    "Модель": ["Linear Regression", "Decision Tree"],
    "MAE": [mae_linear, mae_tree],
    "R2": [r2_linear, r2_tree]
})

print(comparison)

# ==========================================
# Выбор лучшей модели
# ==========================================

if r2_linear >= r2_tree:
    best_model_name = "Linear Regression"
    best_predictions = y_pred_linear
else:
    best_model_name = "Decision Tree"
    best_predictions = y_pred_tree

print(f"\nЛучшая модель по R2: {best_model_name}")

# ==========================================
# Визуализация качества предсказаний
# ==========================================

plt.figure(figsize=(8, 8))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

min_val = min(y_test.min(), best_predictions.min())
max_val = max(y_test.max(), best_predictions.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    'r--',
    linewidth=2,
    label='Идеальная линия y=x'
)

plt.xlabel("Реальная стоимость")
plt.ylabel("Предсказанная стоимость")
plt.title(f"Реальные vs Предсказанные значения\n({best_model_name})")
plt.legend()
plt.grid(True)
plt.show()

# ==========================================
# Заключение
# ==========================================

print("\nЗАКЛЮЧЕНИЕ:")

if r2_linear > r2_tree:
    print(
        "Линейная регрессия показала лучшее качество "
        "по коэффициенту детерминации R2."
    )
else:
    print(
        "Дерево решений показало лучшее качество "
        "по коэффициенту детерминации R2."
    )

print(
    "Чем ближе точки на последнем графике к красной линии y=x, "
    "тем точнее модель предсказывает стоимость домов."
)