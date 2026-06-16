class Node:

    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        value=None
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None

import numpy as np


class MyDecisionTree:

    def __init__(
        self,
        max_depth=10,
        min_samples_split=2
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    # -------------------
    # Обучение
    # -------------------

    def fit(self, X, y):

        self.root = self._grow_tree(
            X,
            y,
            depth=0
        )

    # -------------------
    # Построение дерева
    # -------------------

    def _grow_tree(
        self,
        X,
        y,
        depth
    ):

        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        best_feature, best_threshold = (
            self._best_split(X, y)
        )

        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left_idxs, right_idxs = (
            self._split(
                X[:, best_feature],
                best_threshold
            )
        )

        left = self._grow_tree(
            X[left_idxs],
            y[left_idxs],
            depth + 1
        )

        right = self._grow_tree(
            X[right_idxs],
            y[right_idxs],
            depth + 1
        )

        return Node(
            feature=best_feature,
            threshold=best_threshold,
            left=left,
            right=right
        )

    # -------------------
    # Поиск лучшего разбиения
    # -------------------

    def _best_split(
        self,
        X,
        y
    ):

        best_gain = -1

        split_idx = None
        split_threshold = None

        n_features = X.shape[1]

        for feature_idx in range(
            n_features
        ):

            feature_values = X[:, feature_idx]

            thresholds = np.unique(
                feature_values
            )

            for threshold in thresholds:

                gain = self._information_gain(
                    y,
                    feature_values,
                    threshold
                )

                if gain > best_gain:

                    best_gain = gain

                    split_idx = feature_idx
                    split_threshold = threshold

        return split_idx, split_threshold

    # -------------------
    # Gini
    # -------------------

    def _gini(self, y):

        classes = np.unique(y)

        gini = 1

        for cls in classes:

            p = np.sum(
                y == cls
            ) / len(y)

            gini -= p ** 2

        return gini

    # -------------------
    # Information Gain
    # -------------------

    def _information_gain(
        self,
        y,
        feature_column,
        threshold
    ):

        parent_gini = self._gini(y)

        left_idxs, right_idxs = (
            self._split(
                feature_column,
                threshold
            )
        )

        if (
            len(left_idxs) == 0
            or len(right_idxs) == 0
        ):
            return 0

        n = len(y)

        n_left = len(left_idxs)
        n_right = len(right_idxs)

        gini_left = self._gini(
            y[left_idxs]
        )

        gini_right = self._gini(
            y[right_idxs]
        )

        child_gini = (
            n_left / n * gini_left
            + n_right / n * gini_right
        )

        gain = (
            parent_gini
            - child_gini
        )

        return gain

    # -------------------
    # Разбиение
    # -------------------

    def _split(
        self,
        feature_column,
        threshold
    ):

        left_idxs = np.argwhere(
            feature_column <= threshold
        ).flatten()

        right_idxs = np.argwhere(
            feature_column > threshold
        ).flatten()

        return left_idxs, right_idxs

    # -------------------
    # Самый частый класс
    # -------------------

    def _most_common_label(
        self,
        y
    ):

        values, counts = np.unique(
            y,
            return_counts=True
        )

        return values[
            np.argmax(counts)
        ]

    # -------------------
    # Предсказание
    # -------------------

    def predict(self, X):

        return np.array([
            self._traverse_tree(
                x,
                self.root
            )
            for x in X
        ])

    def _traverse_tree(
        self,
        x,
        node
    ):

        if node.is_leaf():
            return node.value

        if x[node.feature] <= node.threshold:

            return self._traverse_tree(
                x,
                node.left
            )

        return self._traverse_tree(
            x,
            node.right
        )

# ==========================================
# Практическая работа №1
# Базовый конвейер ML: от данных до модели классификации
# Самостоятельная реализация моделей
# ==========================================

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================
# СОБСТВЕННАЯ ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ
# ==========================================

class MyLogisticRegression:

    def __init__(self, lr=0.01, n_iters=2000):
        self.lr = lr
        self.n_iters = n_iters

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):

            linear_model = np.dot(X, self.weights) + self.bias

            y_pred = self.sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(
                X.T,
                (y_pred - y)
            )

            db = (1 / n_samples) * np.sum(
                y_pred - y
            )

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):

        linear_model = np.dot(
            X,
            self.weights
        ) + self.bias

        y_pred = self.sigmoid(
            linear_model
        )

        return (y_pred >= 0.5).astype(int)


# ==========================================
# СОБСТВЕННЫЙ KNN
# ==========================================

class MyKNN:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):

        self.X_train = X
        self.y_train = y

    def predict(self, X):

        predictions = []

        for x in X:

            distances = np.sqrt(
                np.sum(
                    (self.X_train - x) ** 2,
                    axis=1
                )
            )

            k_indices = np.argsort(
                distances
            )[:self.k]

            k_labels = self.y_train[
                k_indices
            ]

            prediction = np.bincount(
                k_labels
            ).argmax()

            predictions.append(
                prediction
            )

        return np.array(predictions)


# ==========================================
# ЗАГРУЗКА ДАННЫХ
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

# ==========================================
# ПРИЗНАКИ
# ==========================================

categorical_features = (
    df.select_dtypes(
        include=["object"]
    )
    .columns
    .tolist()
)

numeric_features = (
    df.select_dtypes(
        exclude=["object"]
    )
    .columns
    .tolist()
)

if "churn" in numeric_features:
    numeric_features.remove(
        "churn"
    )

print("\nКатегориальные признаки:")
print(categorical_features)

print("\nЧисловые признаки:")
print(numeric_features)

# ==========================================
# ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
# ==========================================

print(
    "\nРаспределение целевой переменной:"
)
print(
    df["churn"].value_counts()
)

plt.figure(figsize=(6, 4))

sns.countplot(
    x="churn",
    data=df
)

plt.title(
    "Распределение клиентов по оттоку"
)

plt.show()

# ==========================================
# РАЗДЕЛЕНИЕ ДАННЫХ
# ==========================================

X = df.drop(
    "churn",
    axis=1
)

y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print(
    "\nРазмер обучающей выборки:",
    X_train.shape
)

print(
    "Размер тестовой выборки:",
    X_test.shape
)

# ==========================================
# ПРЕДОБРАБОТКА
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
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)

# ==========================================
# ПРЕОБРАЗОВАНИЕ ДАННЫХ
# ==========================================

X_train_processed = (
    preprocessor.fit_transform(
        X_train
    )
)

X_test_processed = (
    preprocessor.transform(
        X_test
    )
)

# переводим sparse matrix в обычную

X_train_processed = (
    X_train_processed.toarray()
)

X_test_processed = (
    X_test_processed.toarray()
)

y_train = y_train.values
y_test_array = y_test.values

# ==========================================
# ОБУЧЕНИЕ МОДЕЛЕЙ
# ==========================================

models = {
    "My Logistic Regression":
        MyLogisticRegression(
            lr=0.01,
            n_iters=3000
        ),

    "My Decision Tree":
        MyDecisionTree(
            max_depth=10,
            min_samples_split=5
        ),

    "My KNN":
        MyKNN(k=5)
}

results = {}

best_model = None
best_name = None
best_accuracy = 0

for name, model in models.items():

    model.fit(
        X_train_processed,
        y_train
    )

    y_pred = model.predict(
        X_test_processed
    )

    accuracy = accuracy_score(
        y_test_array,
        y_pred
    )

    results[name] = accuracy

    print("\n" + "=" * 50)
    print(name)
    print(
        f"Accuracy: {accuracy:.4f}"
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_name = name
        best_model = model

# ==========================================
# СРАВНЕНИЕ МОДЕЛЕЙ
# ==========================================

results_df = pd.DataFrame({
    "Model":
        list(results.keys()),
    "Accuracy":
        list(results.values())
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

plt.title(
    "Сравнение Accuracy моделей"
)

for i, acc in enumerate(
    results_df["Accuracy"]
):
    plt.text(
        i,
        acc + 0.003,
        f"{acc:.4f}",
        ha="center"
    )

plt.show()

# ==========================================
# ЛУЧШАЯ МОДЕЛЬ
# ==========================================

print("\n")
print("=" * 60)
print("ЛУЧШАЯ МОДЕЛЬ")
print("=" * 60)

print(
    f"Модель: {best_name}"
)

print(
    f"Accuracy: {best_accuracy:.4f}"
)

# ==========================================
# МАТРИЦА ОШИБОК
# ==========================================

y_pred_best = best_model.predict(
    X_test_processed
)

cm = confusion_matrix(
    y_test_array,
    y_pred_best
)

print("\nМатрица ошибок:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nРасшифровка:")

print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TP: {tp}")

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Остался",
        "Ушел"
    ],
    yticklabels=[
        "Остался",
        "Ушел"
    ]
)

plt.title(
    f"Матрица ошибок ({best_name})"
)

plt.xlabel(
    "Предсказание"
)

plt.ylabel(
    "Истинное значение"
)

plt.show()

# ==========================================
# ИТОГОВЫЙ РЕЙТИНГ
# ==========================================

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 60)
print("ИТОГОВЫЙ РЕЙТИНГ")
print("=" * 60)

print(results_df)