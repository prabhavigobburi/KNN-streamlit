import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.metrics import classification_report, confusion_matrix

def show_visualizations(df, target_column, X, grid_search, y_test, y_pred, accuracy):

    st.subheader("Model Accuracy")
    st.metric("Accuracy", f"{accuracy*100:.2f}%")

    st.subheader("Best Parameters")
    st.json(grid_search.best_params_)

    feature_option = st.selectbox("Select Feature", X.columns)

    fig = px.histogram(
        df,
        x=feature_option,
        color=target_column,
        title='Feature Distribution'
    )

    st.plotly_chart(fig, use_container_width=True)

    report = classification_report(y_test, y_pred, output_dict=True)

    report_df = pd.DataFrame(report).transpose()

    st.subheader("Classification Report")
    st.dataframe(report_df)

    cm = confusion_matrix(y_test, y_pred)

    fig_cm = px.imshow(cm, text_auto=True, title='Confusion Matrix')

    st.plotly_chart(fig_cm, use_container_width=True)

    results = pd.DataFrame(grid_search.cv_results_)

    fig_results = px.line(
        results,
        x='param_n_neighbors',
        y='mean_test_score',
        color='param_metric',
        markers=True,
        title='GridSearchCV Results'
    )

    st.plotly_chart(fig_results, use_container_width=True)
