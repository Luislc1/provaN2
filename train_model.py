# train_model.py
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("--- Iniciando Treinamento e Salvamento do Modelo ---\n")

try:
    df = sns.load_dataset('penguins')
    print("Dataset 'penguins' carregado com sucesso.")
except Exception as e:
    print(f"Erro ao carregar o dataset: {e}")
    print("Tentando carregar de CSV local (certifique-se de ter 'penguins.csv').")
    df = pd.read_csv('penguins.csv')

print("2. Pré-processando e limpando dados...")
df.dropna(inplace=True)
if '.' in df['sex'].unique():
    df = df[df['sex'] != '.']

df['bill_ratio'] = df['bill_length_mm'] / df['bill_depth_mm']
df['flipper_mass_ratio'] = df['flipper_length_mm'] / df['body_mass_g']

features = [
    'bill_length_mm',
    'bill_depth_mm',
    'flipper_length_mm',
    'body_mass_g',
    'island',
    'sex',
    'bill_ratio',
    'flipper_mass_ratio'
]
target = 'species'
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numerical_features = [
    'bill_length_mm',
    'bill_depth_mm',
    'flipper_length_mm',
    'body_mass_g',
    'bill_ratio',
    'flipper_mass_ratio'
]
categorical_features = ['island', 'sex']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Acurácia do modelo: {accuracy:.2f}\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, 'penguin_species_predictor_model.pkl')
joblib.dump(features, 'model_features.pkl')
joblib.dump(model.classes_, 'model_classes.pkl')

print("--- Treinamento e Salvamento Concluídos ---")
