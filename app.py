# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(page_title="Preditor de Pinguins", page_icon="🐧", layout="wide")

# 1) Carregar modelo/artefatos com cache
@st.cache_resource
def load_model_assets():
    model = joblib.load('penguin_species_predictor_model.pkl')
    features = joblib.load('model_features.pkl')
    classes = joblib.load('model_classes.pkl')
    return model, features, classes

try:
    model, model_features, model_classes = load_model_assets()
except Exception as e:
    st.error("Arquivos do modelo não encontrados. Rode `python train_model.py` primeiro.")
    st.stop()

# Título e descrição
st.title('🐧 Preditor de Espécie de Pinguim')
st.write('Use os controles na barra lateral para fornecer as características e prever a espécie.')

# 2) Entrada do usuário (sidebar)
st.sidebar.header('Parâmetros do Pinguim')

bill_length_mm = st.sidebar.slider('Comprimento do Bico (mm)', 30.0, 60.0, 45.0, step=0.1)
bill_depth_mm = st.sidebar.slider('Profundidade do Bico (mm)', 10.0, 25.0, 17.0, step=0.1)
flipper_length_mm = st.sidebar.slider('Comprimento da Nadadeira (mm)', 170.0, 240.0, 200.0, step=1.0)
body_mass_g = st.sidebar.slider('Massa Corporal (g)', 2500.0, 6500.0, 4000.0, step=10.0)
island = st.sidebar.selectbox('Ilha', ['Torgersen', 'Biscoe', 'Dream'])
sex = st.sidebar.selectbox('Sexo', ['Male', 'Female'])

user_input_df = pd.DataFrame([[bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g, island, sex]],
                             columns=model_features)

st.subheader('Dados de Entrada')
st.dataframe(user_input_df, use_container_width=True)

# 3) Previsão
if st.sidebar.button('Prever Espécie'):
    st.subheader('Resultado')
    try:
        pred = model.predict(user_input_df)
        proba = model.predict_proba(user_input_df)[0]

        st.success(f'**Espécie prevista:** {pred[0]}')

        proba_df = pd.DataFrame({
            'Espécie': model_classes,
            'Probabilidade': proba
        }).set_index('Espécie')

        st.write("Probabilidades por espécie:")
        st.dataframe(proba_df.style.format({"Probabilidade": "{:.2%}"}))

        fig, ax = plt.subplots()
        ax.bar(proba_df.index, proba_df['Probabilidade'])
        ax.set_ylabel('Probabilidade')
        ax.set_title('Probabilidade por Espécie')
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Erro ao prever: {e}")
        st.info("Verifique se o modelo foi treinado corretamente e se as entradas estão válidas.")

# 4) Visualizações de contexto (opcional)
st.markdown("---")
st.subheader('Contexto dos Dados (amostra do dataset original)')
try:
    original_df = sns.load_dataset('penguins').dropna()
    if 'sex' in original_df.columns:
        original_df = original_df[original_df['sex'] != '.']

    col1, col2 = st.columns(2)
    with col1:
        fig_scatter, ax_scatter = plt.subplots()
        sns.scatterplot(data=original_df, x='bill_length_mm', y='bill_depth_mm', hue='species', ax=ax_scatter)
        ax_scatter.set_title('Comprimento vs Profundidade do Bico')
        st.pyplot(fig_scatter)

    with col2:
        fig_hist, ax_hist = plt.subplots()
        sns.histplot(original_df, x='flipper_length_mm', hue='species', kde=True, ax=ax_hist)
        ax_hist.set_title('Distribuição do Comprimento da Nadadeira')
        st.pyplot(fig_hist)
except Exception as e:
    st.warning(f"Não foi possível carregar o dataset de exemplo: {e}")
