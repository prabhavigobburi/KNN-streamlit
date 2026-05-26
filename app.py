import streamlit as st
import pandas as pd
from data_preprocessing import preprocess_data
from model_training import train_knn_model
from visualization import show_visualizations
from prediction import prediction_section

st.set_page_config(page_title="High-Tech KNN App", page_icon="🚀", layout="wide")

st.title("🚀 High-Tech KNN Classification App")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    target_column = st.selectbox("Select Target Column", df.columns)

    X_train, X_test, y_train, y_test, scaler, X, y = preprocess_data(df, target_column)

    best_model, grid_search, y_pred, accuracy = train_knn_model(X_train, X_test, y_train, y_test)

    show_visualizations(df, target_column, X, grid_search, y_test, y_pred, accuracy)

    prediction_section(X, scaler, best_model)
