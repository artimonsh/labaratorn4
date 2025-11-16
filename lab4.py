import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# Импортируем ансамблевые модели, необходимые для ЛР №4
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree # Import plot_tree for tree visualization
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, f1_score
)
import warnings
# import graphviz # No longer needed for plot_tree approach


warnings.filterwarnings('ignore')

# --- 1. Загрузка данных и первичный анализ ---
print("--- 1. Загрузка данных и первичный анализ ---")
try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("Ошибка: Файл 'train.csv' не найден. Убедитесь, что файл находится в той же директории, что и скрипт.")
    exit()

print("Первые 5 строк датасета:")
print(df.head())
print("\nИнформация о датасете:")
df.info()
print("\nКоличество пропущенных значений:")
print(df.isnull().sum())
print("\nСтатистика по числовым признакам:")
print(df.describe())

# --- 2. Предварительная обработка данных ---
print("\n--- 2. Предварительная обработка данных ---")

df_processed = df.copy()

# Обработка признака 'Cabin'
# Разделение Cabin на Deck, CabinNum, Side
df_processed[['Deck', 'CabinNum', 'Side']] = df_processed['Cabin'].str.split('/', expand=True)
df_processed.drop('Cabin', axis=1, inplace=True)

# Заполнение пропущенных значений для категориальных признаков модой
for col in ['HomePlanet', 'Destination', 'Deck', 'Side', 'CryoSleep', 'VIP']:
    if col in df_processed.columns and df_processed[col].isnull().any():
        mode_val = df_processed[col].mode()[0]
        df_processed[col].fillna(mode_val, inplace=True)

# Преобразование булевых признаков в int
df_processed['Transported'] = df_processed['Transported'].astype(int)
df_processed['CryoSleep'] = df_processed['CryoSleep'].astype(int)
df_processed['VIP'] = df_processed['VIP'].astype(int)

# Заполнение пропущенных значений для числовых признаков медианой
for col in ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Age', 'CabinNum']:
    if col in df_processed.columns:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
        if df_processed[col].isnull().any():
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)

print("\nКоличество пропущенных значений после обработки:")
print(df_processed.isnull().sum())

# Удаление неиспользуемых идентификаторов и имен
df_processed.drop(['Name', 'PassengerId'], axis=1, inplace=True, errors='ignore')

# Определение числовых и категориальных признаков для классификации
numerical_features = [
    'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck',
    'CabinNum', 'CryoSleep', 'VIP'
]
categorical_features = ['HomePlanet', 'Destination', 'Deck', 'Side']

# Фильтрация признаков, чтобы убедиться, что они существуют в df_processed
numerical_features = [f for f in numerical_features if f in df_processed.columns]
categorical_features = [f for f in categorical_features if f in df_processed.columns]

# Создание препроцессора для стандартизации числовых и One-Hot кодирования категориальных признаков
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough' # Оставляем остальные столбцы как есть (если есть)
)

# --- 3. Разделение датасета на обучающую и тестовую выборки для классификации ---
print("\n--- 3. Разделение датасета на обучающую и тестовую выборки ---")

X = df_processed.drop('Transported', axis=1)
y = df_processed['Transported']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y # stratify=y для сохранения пропорций классов
)
print(f"Размер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")






# --- 4. Задание ЛР4, пункт 2: Классификация с RandomForestClassifier и оценка OOB ---
print("\n--- 4. Задание ЛР4, пункт 2: Классификация с RandomForestClassifier и оценка OOB ---")

# Использование RandomForestClassifier с активацией oob_score
rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('classifier', RandomForestClassifier(random_state=42, oob_score=True))])

# Определение сетки параметров для GridSearchCV
param_grid_rf = {
    'classifier__n_estimators': [100, 200, 300], # Количество деревьев
    'classifier__max_depth': [None, 10, 20],     # Максимальная глубина дерева
    'classifier__min_samples_leaf': [1, 5]       # Минимальное количество выборок в листе
}

# Поиск по сетке для RandomForestClassifier
grid_search_rf = GridSearchCV(rf_pipeline, param_grid_rf, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search_rf.fit(X_train, y_train)

best_rf_model = grid_search_rf.best_estimator_
y_pred_rf = best_rf_model.predict(X_test)
y_proba_rf = best_rf_model.predict_proba(X_test)[:, 1]


print("\nОценка RandomForestClassifier:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.2f}")
print(f"F1-Score: {f1_score(y_test, y_pred_rf):.2f}")
print("\nМатрица ошибок:")
cm_rf = confusion_matrix(y_test, y_pred_rf)
print(cm_rf)
print("\nОтчет по классификации:")
print(classification_report(y_test, y_pred_rf))

# Оценка OOB-ошибки для лучшей модели RandomForest (если oob_score=True было установлено)
if hasattr(best_rf_model.named_steps['classifier'], 'oob_score_'):
    print(f"\nOOB Score (Out-of-Bag): {best_rf_model.named_steps['classifier'].oob_score_:.2f}")
    print(f"OOB Error: {1 - best_rf_model.named_steps['classifier'].oob_score_:.2f}")

# --- Визуализация одного из деревьев Random Forest ---
print("\n--- Визуализация одного дерева")

# Получаем предобработанные названия признаков
# Получаем колонки после OneHotEncoder
ohe_transformer = best_rf_model.named_steps['preprocessor'].named_transformers_['cat']
if hasattr(ohe_transformer, 'get_feature_names_out'):
    ohe_feature_names = ohe_transformer.get_feature_names_out(categorical_features)
else: # Для старых версий scikit-learn
    ohe_feature_names = ohe_transformer.get_feature_names(categorical_features)

all_feature_names = numerical_features + list(ohe_feature_names)

# Выбираем первое дерево из ансамбля
if best_rf_model.named_steps['classifier'].estimators_:
    sample_tree = best_rf_model.named_steps['classifier'].estimators_[0]

    plt.figure(figsize=(20, 10))
    plot_tree(sample_tree,
              feature_names=all_feature_names,
              class_names=['Not Transported', 'Transported'],
              filled=True, rounded=True,
              fontsize=8,
              max_depth=3)
    plt.title("Визуализация одного из деревьев Random Forest (max_depth=3)")
    plt.show() # Покажем график
    print("Одно из деревьев Random Forest визуализировано с помощью plot_tree.")
else:
    print("Не удалось получить деревья из RandomForestClassifier.")

# --- 5. Задание ЛР4, пункт 3: Решение задачи классификации методом AdaBoost ---
print("\n--- 5. Задание ЛР4, пункт 3: Классификация с AdaBoostClassifier ---")

ada_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42), random_state=42))])

param_grid_ada = {
    'classifier__n_estimators': [50, 100, 200], # Количество базовых оценщиков
    'classifier__learning_rate': [0.01, 0.1, 1.0] # Вес для каждого базового оценщика
}

# Поиск по сетке для AdaBoostClassifier
grid_search_ada = GridSearchCV(ada_pipeline, param_grid_ada, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search_ada.fit(X_train, y_train)

best_ada_model = grid_search_ada.best_estimator_
y_pred_ada = best_ada_model.predict(X_test)
y_proba_ada = best_ada_model.predict_proba(X_test)[:, 1]


print("\nОценка AdaBoostClassifier:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_ada):.2f}")
print(f"F1-Score: {f1_score(y_test, y_pred_ada):.2f}")
print("\nМатрица ошибок:")
cm_ada = confusion_matrix(y_test, y_pred_ada)
print(cm_ada)
print("\nОтчет по классификации:")
print(classification_report(y_test, y_pred_ada))

# --- 6. Задание ЛР4, пункт 3: Решение задачи классификации методом градиентного бустинга ---
print("\n--- 6. Задание ЛР4, пункт 3: Классификация с GradientBoostingClassifier ---")

gb_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                             ('classifier', GradientBoostingClassifier(random_state=42))])

param_grid_gb = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__learning_rate': [0.01, 0.1, 0.2],
    'classifier__max_depth': [3, 5, 7]
}

# Поиск по сетке для GradientBoostingClassifier
grid_search_gb = GridSearchCV(gb_pipeline, param_grid_gb, cv=5, scoring='f1', n_jobs=-1, verbose=1)
grid_search_gb.fit(X_train, y_train)

best_gb_model = grid_search_gb.best_estimator_
y_pred_gb = best_gb_model.predict(X_test)
y_proba_gb = best_gb_model.predict_proba(X_test)[:, 1]


print("\nОценка GradientBoostingClassifier:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_gb):.2f}")
print(f"F1-Score: {f1_score(y_test, y_pred_gb):.2f}")
print("\nМатрица ошибок:")
cm_gb = confusion_matrix(y_test, y_pred_gb)
print(cm_gb)
print("\nОтчет по классификации:")
print(classification_report(y_test, y_pred_gb))

# --- 7. Задание ЛР4, пункт 4: Оценка работы моделей и построение ROC-кривых ---
print("\n--- 7. Задание ЛР4, пункт 4: Построение ROC-кривых для всех моделей ---")

# Собираем данные для ROC-кривых
roc_data = {
    'RandomForest': {'y_test': y_test, 'y_proba': y_proba_rf},
    'AdaBoost': {'y_test': y_test, 'y_proba': y_proba_ada},
    'GradientBoosting': {'y_test': y_test, 'y_proba': y_proba_gb},
}

plt.figure(figsize=(10, 8))
for name, data in roc_data.items():
    fpr, tpr, _ = roc_curve(data['y_test'], data['y_proba'])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'ROC curve ({name}, area = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('Receiver Operating Characteristic (ROC) Curves for Ensemble Models')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
