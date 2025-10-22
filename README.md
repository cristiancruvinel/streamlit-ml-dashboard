# Dashboard Interativo com Streamlit + Machine Learning (Pinguins)

Este projeto cria um **dashboard web** com Streamlit que prevê a **espécie de um pinguim** (Adelie, Chinstrap, Gentoo)
a partir de medidas e atributos (comprimento/profundidade do bico, comprimento da nadadeira, massa corporal, ilha, sexo).

## Estrutura
```text
streamlit_ml_dashboard/
├─ app.py                      # App Streamlit
├─ train_model.py             # Treinamento e salvamento do modelo (pipeline)
├─ requirements.txt           # Dependências
├─ README.md                  # Instruções
└─ .gitignore
```

## 1) Ambiente
```bash
mkdir streamlit_ml_dashboard
cd streamlit_ml_dashboard

# Windows
python -m venv venv_dashboard
.\venv_dashboard\Scripts\activate

# Linux/macOS
# python3 -m venv venv_dashboard
# source venv_dashboard/bin/activate

pip install -r requirements.txt
```

## 2) Treinar o modelo
- Internet habilitada: o script usa `seaborn.load_dataset('penguins')`.
- Sem internet: baixe `penguins.csv` de
  https://github.com/allisonhorst/palmerpenguins/raw/master/inst/extdata/penguins.csv
  e coloque-o na raiz do projeto, lado a lado com `train_model.py`.

```bash
python train_model.py
```

Isso gera:
- `penguin_species_predictor_model.pkl`
- `model_features.pkl`
- `model_classes.pkl`

## 3) Executar o dashboard
```bash
streamlit run app.py
```
Abra o endereço mostrado (geralmente http://localhost:8501).

## Observações
- O pipeline usa `ColumnTransformer` (padronização numérica + one-hot para categóricas) e `LogisticRegression (multiclasse)`.
- Os arquivos `.pkl` ficam na raiz (não comite no Git).
- Para deploy, uma rota simples é o Streamlit Community Cloud ou um container Docker.
