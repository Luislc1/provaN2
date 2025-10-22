# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

@st.cache_resource
def load_model_assets():
    try:
        model = joblib.load('penguin_species_predictor_model.pkl')
        features = joblib.load('model_features.pkl')
        classes = joblib.load('model_classes.pkl')
        return model, features, classes
    except FileNotFoundError:
        st.error("Erro: Arquivos do modelo não encontrados. Por favor, execute 'train_model.py' primeiro.")
        st.stop()

model, model_features, model_classes = load_model_assets()

st.title('Preditor de Espécie de Pinguim')
st.write('Este aplicativo prevê a espécie de um pinguim com base em suas medidas físicas.')

st.sidebar.header('Parâmetros de Entrada do Pinguim')
bill_length_mm = st.sidebar.slider('Comprimento do Bico (mm)', 30.0, 60.0, 45.0)
bill_depth_mm = st.sidebar.slider('Profundidade do Bico (mm)', 10.0, 25.0, 17.0)
flipper_length_mm = st.sidebar.slider('Comprimento da Nadadeira (mm)', 170.0, 240.0, 200.0)
body_mass_g = st.sidebar.slider('Massa Corporal (g)', 2500.0, 6500.0, 4000.0)
island = st.sidebar.selectbox('Ilha', ['Torgersen', 'Biscoe', 'Dream'])
sex = st.sidebar.selectbox('Sexo', ['Male', 'Female'])

bill_ratio = bill_length_mm / bill_depth_mm
flipper_mass_ratio = flipper_length_mm / body_mass_g

user_input_df = pd.DataFrame(
    [[bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g, island, sex, bill_ratio, flipper_mass_ratio]],
    columns=model_features
)

st.subheader('Dados de Entrada do Usuário')
st.write(user_input_df)

if st.sidebar.button('Prever Espécie'):
    st.subheader('Resultado da Previsão')
    try:
        prediction = model.predict(user_input_df)
        prediction_proba = model.predict_proba(user_input_df)
        st.success(f'A espécie prevista para este pinguim é: {prediction[0]}')
        st.write('Probabilidades para cada espécie:')
        proba_df = pd.DataFrame(prediction_proba, columns=model_classes).transpose()
        proba_df.columns = ['Probabilidade']
        st.dataframe(proba_df.style.format({"Probabilidade": "{:.2%}"}))
        fig, ax = plt.subplots()
        ax.bar(model_classes, proba_df['Probabilidade'])
        ax.set_ylabel('Probabilidade')
        ax.set_title('Probabilidade por Espécie')
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Ocorreu um erro ao fazer a previsão: {e}")
        st.write("Verifique se os dados de entrada são válidos e se o modelo foi treinado corretamente.")

st.subheader('Contexto dos Dados de Pinguins (Amostra)')
st.write('Abaixo, uma visualização dos dados originais para entender as distribuições.')
try:
    original_df = sns.load_dataset('penguins')
    original_df.dropna(inplace=True)
    if '.' in original_df['sex'].unique():
        original_df = original_df[original_df['sex'] != '.']
    fig_scatter, ax_scatter = plt.subplots()
    sns.scatterplot(data=original_df, x='bill_length_mm', y='bill_depth_mm', hue='species', ax=ax_scatter)
    ax_scatter.set_title('Comprimento vs. Profundidade do Bico por Espécie')
    st.pyplot(fig_scatter)
    fig_hist, ax_hist = plt.subplots()
    sns.histplot(original_df, x='flipper_length_mm', hue='species', kde=True, ax=ax_hist)
    ax_hist.set_title('Distribuição do Comprimento da Nadadeira por Espécie')
    st.pyplot(fig_hist)
except Exception as e:
    st.warning(f"Não foi possível carregar os dados originais para visualização: {e}")
