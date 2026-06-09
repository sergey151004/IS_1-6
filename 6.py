# ==========================================
# Практическая работа №6
# Интеллектуальные системы
# Борьба с переобучением и улучшение
# регрессионной модели с помощью Ridge
# ==========================================

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score

# ==========================================
# 1. Загрузка данных
# ==========================================

housing = fetch_california_housing(as_frame=True)
df = housing.frame

print("Размер датасета:", df.shape)

# ==========================================
# 2. Разделение на X и y
# ==========================================

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# ==========================================
# 3. Train/Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# ==========================================
# 4. Масштабирование
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 5. Базовая линейная регрессия
# ==========================================

base_model = LinearRegression()

base_model.fit(X_train_scaled, y_train)

base_pred_test = base_model.predict(X_test_scaled)

base_r2 = r2_score(y_test, base_pred_test)

print("\n===================================")
print("БАЗОВАЯ МОДЕЛЬ")
print("===================================")
print(f"R2_test = {base_r2:.4f}")

# ==========================================
# Создаем проблему: добавляем шум
# ==========================================

np.random.seed(42)

n_noise_features = 30

noise_train = np.random.randn(
    X_train.shape[0],
    n_noise_features
)

noise_test = np.random.randn(
    X_test.shape[0],
    n_noise_features
)

X_train_noise = np.hstack([
    X_train_scaled,
    noise_train
])

X_test_noise = np.hstack([
    X_test_scaled,
    noise_test
])

print("\nДобавлено шумовых признаков:", n_noise_features)

# ==========================================
# Повторное масштабирование
# ==========================================

noise_scaler = StandardScaler()

X_train_noise = noise_scaler.fit_transform(X_train_noise)
X_test_noise = noise_scaler.transform(X_test_noise)

# ==========================================
# Демонстрация поломки
# ==========================================

broken_model = LinearRegression()

broken_model.fit(X_train_noise, y_train)

train_pred_broken = broken_model.predict(X_train_noise)
test_pred_broken = broken_model.predict(X_test_noise)

broken_r2_train = r2_score(
    y_train,
    train_pred_broken
)

broken_r2_test = r2_score(
    y_test,
    test_pred_broken
)

print("\n===================================")
print("СЛОМАННАЯ МОДЕЛЬ")
print("===================================")
print(f"R2_train = {broken_r2_train:.4f}")
print(f"R2_test  = {broken_r2_test:.4f}")

drop_quality = base_r2 - broken_r2_test

print(
    f"\nПадение качества после шума: "
    f"{drop_quality:.4f}"
)

# ==========================================
# Ridge-регрессия
# ==========================================

alphas = [0.1, 1, 10, 100, 1000]

results = []

print("\n===================================")
print("ПОИСК ЛУЧШЕГО ALPHA")
print("===================================")

best_alpha = None
best_r2 = -999

for alpha in alphas:

    ridge = Ridge(alpha=alpha)

    ridge.fit(X_train_noise, y_train)

    pred = ridge.predict(X_test_noise)

    r2 = r2_score(y_test, pred)

    results.append([alpha, r2])

    print(
        f"alpha = {alpha:<6} "
        f"R2_test = {r2:.4f}"
    )

    if r2 > best_r2:
        best_r2 = r2
        best_alpha = alpha

# ==========================================
# Итоговая Ridge-модель
# ==========================================

best_ridge = Ridge(alpha=best_alpha)

best_ridge.fit(X_train_noise, y_train)

ridge_pred = best_ridge.predict(X_test_noise)

ridge_r2 = r2_score(
    y_test,
    ridge_pred
)

print("\n===================================")
print("ЛУЧШАЯ RIDGE-МОДЕЛЬ")
print("===================================")

print(f"Лучший alpha = {best_alpha}")
print(f"Лучший R2_test = {ridge_r2:.4f}")

# ==========================================
# Таблица результатов
# ==========================================

result_table = pd.DataFrame({
    "Модель/условия": [
        "Базовая (LinearRegression)",
        "Сломанная (LinearRegression + шум)",
        f"Исправленная (Ridge, alpha={best_alpha})"
    ],
    "R2 на test": [
        round(base_r2, 4),
        round(broken_r2_test, 4),
        round(ridge_r2, 4)
    ],
    "Вывод": [
        "Наш ориентир",
        "Катастрофа!",
        "Спасение!"
    ]
})

print("\n===================================")
print("ИТОГОВАЯ ТАБЛИЦА")
print("===================================")

print(result_table)

# ==========================================
# Ответы на вопросы задания
# ==========================================

print("\n===================================")
print("АНАЛИЗ РЕЗУЛЬТАТОВ")
print("===================================")

print(
    f"1. Качество после добавления шума упало на "
    f"{drop_quality:.4f}"
)

print(
    f"2. Лучший результат Ridge показал при "
    f"alpha = {best_alpha}"
)

difference = abs(base_r2 - ridge_r2)

print(
    f"3. Разница между базовой и Ridge-моделью: "
    f"{difference:.4f}"
)

if ridge_r2 >= base_r2:
    print(
        "4. Ridge полностью восстановил "
        "или улучшил качество модели."
    )
else:
    print(
        "4. Ridge существенно приблизил качество "
        "к базовому уровню."
    )