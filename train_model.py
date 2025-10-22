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

# 1) Carregar dataset (Palmer Penguins)
# Tenta via seaborn; em caso de falha, usa um CSV local 'penguins.csv'.
try:
    df = sns.load_dataset('penguins')
    print("Dataset 'penguins' carregado via seaborn.")
except Exception as e:
    print(f"Falha ao carregar via seaborn: {e}")
    print("Tentando carregar de CSV local: 'penguins.csv' ...")
    df = pd.read_csv('penguins.csv')

# 2) Limpeza simples
print("2) Limpando dados (dropna e removendo 'sex' inválido, se existir)...")
df = df.dropna().copy()
if "sex" in df.columns and "." in df["sex"].astype(str).unique():
    df = df[df["sex"].astype(str) != "."]

print(f"   Dados após limpeza: {df.shape[0]} linhas, {df.shape[1]} colunas.\n")

# 3) Features (X) e alvo (y)
features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm',
            'body_mass_g', 'island', 'sex']
target = 'species'
X = df[features].copy()
y = df[target].copy()

print(f"   Features: {features}")
print(f"   Alvo: {target}\n")

# 4) Split treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Split: treino={X_train.shape[0]} | teste={X_test.shape[0]}\n")

# 5) Pré-processador e modelo
numeric_features = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
categorical_features = ['island', 'sex']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

print("   Pipeline configurado (StandardScaler + OneHotEncoder + LogisticRegression).\n")

# 6) Treinamento
print("6) Treinando...")
model.fit(X_train, y_train)
print("   Modelo treinado!\n")

# 7) Avaliação
print("7) Avaliando...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"   Acurácia: {accuracy:.3f}\n")
print("   Relatório de classificação:\n")
print(classification_report(y_test, y_pred))

# 8) Persistência
joblib.dump(model, 'penguin_species_predictor_model.pkl')
joblib.dump(features, 'model_features.pkl')
joblib.dump(model.classes_, 'model_classes.pkl')
print("\n8) Artefatos salvos:")
print("   - penguin_species_predictor_model.pkl")
print("   - model_features.pkl")
print("   - model_classes.pkl")

print("\n--- Concluído ---")
