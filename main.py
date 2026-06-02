import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

RANDOM_STATE = 42

# Загружаем исходный набор данных
df = pd.read_csv('customer_journey.csv')

# Агрегация данных на уровне сессий
# Преобразуем просмотры страниц в один объект сессии, чтобы предсказывать покупку для всей сессии
session_df = df.groupby('SessionID').agg({
    'DeviceType': 'first',
    'Country': 'first',
    'ReferralSource': 'first',
    'TimeOnPage_seconds': 'sum',
    'ItemsInCart': 'max',
    'PageType': 'count',
    'Purchased': 'max'
}).reset_index()

FEATURES = ['DeviceType', 'Country', 'ReferralSource', 'TimeOnPage_seconds', 'ItemsInCart']
CAT_FEATURES = ['DeviceType', 'Country', 'ReferralSource']

X = session_df[FEATURES]
y = session_df['Purchased']

# Разделяем данные на тренировочную и тестовую выборки.
# Стратификация по целевой переменной помогает сохранить баланс классов.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def train(features, balanced=False):
    cats = [f for f in CAT_FEATURES if f in features]
    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        eval_metric='AUC',
        auto_class_weights='Balanced' if balanced else None,
        random_seed=RANDOM_STATE,
        verbose=0
    )
    model.fit(
        X_train[features], y_train,
        cat_features=cats,
        eval_set=(X_test[features], y_test),
        early_stopping_rounds=50
    )
    return model


def report(model, features, title):
    """Полный набор метрик на отложенной тестовой выборке."""
    proba = model.predict_proba(X_test[features])[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f'\n{title}')
    print(f'ROC-AUC   : {roc_auc_score(y_test, proba):.4f}')
    print(f'Precision : {precision_score(y_test, pred, zero_division=0):.4f}')
    print(f'Recall    : {recall_score(y_test, pred, zero_division=0):.4f}')
    print(f'F1        : {f1_score(y_test, pred, zero_division=0):.4f}')

# Обучаем и оцениваем основную модель на полном наборе признаков.
model_plain = train(FEATURES, balanced=False)
report(model_plain, FEATURES, 'Базовая модель (без балансировки)')

model_balanced = train(FEATURES, balanced=True)
report(model_balanced, FEATURES, 'С балансировкой классов')

features_no_items = [f for f in FEATURES if f != 'ItemsInCart']
report(train(features_no_items), features_no_items, 'без ItemsInCart')

report(train(CAT_FEATURES), CAT_FEATURES,
       'только категориальные (без поведенческих признаков)')

print('\nВажность признаков (базовая модель):')
print(model_plain.get_feature_importance(prettified=True))

# Используем итоговую модель для подсчета вероятности покупки на всех сессиях.
score_model = model_plain
session_df['Purchase_Probability'] = (score_model.predict_proba(X)[:, 1] * 100).round(1)
session_df['Dropoff_Risk'] = (100 - session_df['Purchase_Probability']).round(1)
# Для практического вывода переименовываем PageType в PagesVisited.
session_df.rename(columns={'PageType': 'PagesVisited'}, inplace=True)

# Добавляем предсказанную вероятность и риск оттока к исходным данным и сохраняем результат.
final_df = df.merge(
    session_df[['SessionID', 'Purchase_Probability', 'Dropoff_Risk', 'PagesVisited']],
    on='SessionID',
    how='left'
)
final_df.to_csv('customer_journey_scored.csv', index=False)