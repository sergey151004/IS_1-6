# ==========================================
# Практическая работа №1
# Базовый конвейер ML: от данных до модели классификации
# ==========================================
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================
# 1. ЗАГРУЗКА И АНАЛИЗ ДАННЫХ
# ==========================================

df = pd.read_csv("telecom_churn.csv")

print("=" * 60)
print("ИНФОРМАЦИЯ О ДАТАСЕТЕ")
print("=" * 60)

print("\nРазмер датасета:")
print(f"Строк: {df.shape[0]}")
print(f"Столбцов: {df.shape[1]}")

print("\nПервые 5 строк:")
print(df.head())

print("\nТипы данных:")
print(df.dtypes)

print("\nПропуски:")
print(df.isnull().sum())

# Категориальные и числовые признаки
categorical_features = df.select_dtypes(include=["object"]).columns.tolist()
numeric_features = df.select_dtypes(exclude=["object"]).columns.tolist()

# Удаляем целевую переменную из списка числовых
if 'churn' in numeric_features:
    numeric_features.remove('churn')

print("\nКатегориальные признаки:")
print(categorical_features)

print("\nЧисловые признаки:")
print(numeric_features)

# ==========================================
# АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
# ==========================================

print("\nРаспределение целевой переменной (churn):")
print(df["churn"].value_counts())

plt.figure(figsize=(6, 4))
sns.countplot(x="churn", data=df)
plt.title("Распределение клиентов по оттоку")
plt.xlabel("Отток")
plt.ylabel("Количество клиентов")
plt.show()

# ==========================================
# 2. ПОДГОТОВКА ДАННЫХ
# ==========================================

X = df.drop("churn", axis=1)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("\nРазмер обучающей выборки:", X_train.shape)
print("Размер тестовой выборки:", X_test.shape)

# ==========================================
# ПРЕДОБРАБОТКА
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# ==========================================
# 3. ОБУЧЕНИЕ МОДЕЛЕЙ
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier()
}

results = {}

best_model = None
best_name = None
best_accuracy = 0

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("\n" + "=" * 50)
    print(name)
    print(f"Accuracy: {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline
        best_name = name

# ==========================================
# 4. СРАВНЕНИЕ ACCURACY
# ==========================================

results_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": list(results.values())
})

print("\n")
print("=" * 60)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)
print(results_df)

plt.figure(figsize=(8, 5))
sns.barplot(
    x="Model",
    y="Accuracy",
    data=results_df
)

plt.title("Сравнение Accuracy моделей")
plt.ylim(0.8, 1.0)

for i, acc in enumerate(results_df["Accuracy"]):
    plt.text(i, acc + 0.003, f"{acc:.4f}", ha="center")

plt.show()

# ==========================================
# 5. ЛУЧШАЯ МОДЕЛЬ
# ==========================================

print("\n")
print("=" * 60)
print("ЛУЧШАЯ МОДЕЛЬ")
print("=" * 60)

print(f"Модель: {best_name}")
print(f"Accuracy: {best_accuracy:.4f}")

# ==========================================
# 6. МАТРИЦА ОШИБОК
# ==========================================

y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)

print("\nМатрица ошибок:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nРасшифровка:")
print(f"True Negative (TN): {tn}")
print(f"False Positive (FP): {fp}")
print(f"False Negative (FN): {fn}")
print(f"True Positive (TP): {tp}")

print("\nОшибочно предсказаны как ушедшие (FP):", fp)
print("Ошибочно предсказаны как лояльные (FN):", fn)

# Визуализация матрицы ошибок

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Остался", "Ушел"],
    yticklabels=["Остался", "Ушел"]
)

plt.title(f"Матрица ошибок ({best_name})")
plt.xlabel("Предсказание")
plt.ylabel("Истинное значение")

plt.show()

# ==========================================
# ИТОГОВАЯ ТАБЛИЦА
# ==========================================

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 60)
print("ИТОГОВЫЙ РЕЙТИНГ МОДЕЛЕЙ")
print("=" * 60)
print(results_df)