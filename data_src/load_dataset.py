from pmlb import fetch_data
from sklearn.model_selection import train_test_split

# 1. Загружаем датасет
dataset_name = '1595_poker'
df = fetch_data(dataset_name)

# 2. Разделяем признаки и целевую переменную
X = df.drop('target', axis=1)
y = df['target']

# 3. Разбиваем на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Убедимся, что все готово к обучению
print(f"Размер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")
print(f"Распределение классов в обучающей выборке:\n{y_train.value_counts(normalize=True)}")