# Практическая работа №3


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. Загрузка и исследование данных
# ==========================================

wine = datasets.load_wine()

X = wine.data
y = wine.target

print("=" * 60)
print("ИНФОРМАЦИЯ О ДАТАСЕТЕ")
print("=" * 60)

print(f"Количество объектов: {X.shape[0]}")
print(f"Количество признаков: {X.shape[1]}")
print(f"Количество классов: {len(wine.target_names)}")
print(f"Названия классов: {wine.target_names}")

# Создаем DataFrame для удобства
df = pd.DataFrame(X, columns=wine.feature_names)
df["target"] = y

# ==========================================
# 2. Базовый EDA
# ==========================================

print("\n" + "=" * 60)
print("РАСПРЕДЕЛЕНИЕ КЛАССОВ")
print("=" * 60)

class_counts = pd.Series(y).value_counts().sort_index()

for class_id, count in class_counts.items():
    print(
        f"Класс {class_id} ({wine.target_names[class_id]}): "
        f"{count} объектов"
    )

print("\nДоли классов:")

class_percent = class_counts / len(y) * 100

for class_id, percent in class_percent.items():
    print(
        f"Класс {class_id}: {percent:.2f}%"
    )

# График распределения классов
plt.figure(figsize=(7, 5))
plt.bar(
    wine.target_names,
    class_counts.values
)
plt.title("Распределение классов в датасете Wine")
plt.xlabel("Класс винограда")
plt.ylabel("Количество объектов")
plt.grid(axis="y", alpha=0.3)
plt.show()

print("\nВывод по балансу классов:")

if class_counts.max() - class_counts.min() < 20:
    print("Сильного дисбаланса классов не наблюдается.")
else:
    print("Наблюдается дисбаланс классов.")

# ==========================================
# 3. Разделение данных
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 60)
print("РАЗДЕЛЕНИЕ ДАННЫХ")
print("=" * 60)

print(f"Train: {X_train.shape[0]} объектов")
print(f"Test : {X_test.shape[0]} объектов")

# ==========================================
# Функция оценки модели
# ==========================================

def evaluate_model(model, model_name):

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy = {acc:.4f}")

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=wine.target_names,
        output_dict=True
    )

    report_text = classification_report(
        y_test,
        y_pred,
        target_names=wine.target_names
    )

    print("\nClassification Report:")
    print(report_text)

    # Матрица ошибок
    fig, ax = plt.subplots(figsize=(6, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=wine.target_names,
        cmap="Blues",
        ax=ax
    )

    plt.title(f"Матрица ошибок: {model_name}")
    plt.show()

    # Поиск худшего класса по recall
    recalls = {}

    for class_name in wine.target_names:
        recalls[class_name] = report_dict[class_name]["recall"]

    worst_class = min(recalls, key=recalls.get)

    print(
        f"\nХудший класс по Recall: "
        f"{worst_class} "
        f"(Recall = {recalls[worst_class]:.4f})"
    )

    macro_f1 = report_dict["macro avg"]["f1-score"]

    print(f"Macro F1 = {macro_f1:.4f}")

    return {
        "model": model_name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "worst_class": worst_class,
        "worst_recall": recalls[worst_class]
    }

# ==========================================
# 4. Random Forest
# ==========================================

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_results = evaluate_model(
    rf,
    "Random Forest"
)

# ==========================================
# 5. Logistic Regression
# ==========================================

lr = LogisticRegression(
    max_iter=5000,
    random_state=42
)

lr_results = evaluate_model(
    lr,
    "Logistic Regression"
)

# ==========================================
# 6. Random Forest с балансировкой классов
# ==========================================

rf_balanced = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_balanced_results = evaluate_model(
    rf_balanced,
    "Random Forest (class_weight='balanced')"
)

# ==========================================
# 7. Сравнение моделей
# ==========================================

print("\n" + "=" * 60)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)

comparison = pd.DataFrame([
    rf_results,
    lr_results,
    rf_balanced_results
])

print(
    comparison[
        [
            "model",
            "accuracy",
            "macro_f1",
            "worst_class",
            "worst_recall"
        ]
    ]
)

best_model = comparison.loc[
    comparison["macro_f1"].idxmax()
]

print("\nЛучшая модель по Macro F1:")
print(best_model["model"])
print(f"Macro F1 = {best_model['macro_f1']:.4f}")

# ==========================================
# 8. Автоматический анализ
# ==========================================

print("\n" + "=" * 60)
print("АНАЛИЗ РЕЗУЛЬТАТОВ")
print("=" * 60)

print(
    f"""
1. Сравнение моделей показало различия в качестве
предсказания отдельных классов.

2. Худший класс определяется по минимальному Recall.
Низкий Recall означает, что часть объектов данного класса
ошибочно относится к другим классам.

3. Macro-F1 учитывает качество работы по всем классам
одинаково и является хорошей метрикой для многоклассовой
классификации.

4. Добавление параметра class_weight='balanced'
компенсирует различия в размерах классов и может повысить
Recall для наиболее сложного класса.

5. Если основной целью является не пропустить объекты
редкого класса, рекомендуется выбирать модель с максимальным
Recall для худшего класса и высоким значением Macro-F1.
"""
)

print("\nРабота завершена.")