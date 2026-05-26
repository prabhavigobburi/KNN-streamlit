import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

def prediction_section(X, scaler, best_model):

    st.subheader("Make Prediction")

    input_data = []

    cols = st.columns(2)

    for i, col in enumerate(X.columns):

        with cols[i % 2]:
            value = st.number_input(
                f"Enter {col}",
                value=float(X[col].mean())
            )
            input_data.append(value)

    if st.button("Predict"):

        input_array = np.array(input_data).reshape(1, -1)

        input_scaled = scaler.transform(input_array)

        prediction = best_model.predict(input_scaled)

        st.success(f"Predicted Class: {prediction[0]}")

        probabilities = best_model.predict_proba(input_scaled)[0]

        prob_df = pd.DataFrame({
            'Class': range(len(probabilities)),
            'Probability': probabilities
        })

        fig_prob = px.bar(
            prob_df,
            x='Class',
            y='Probability',
            title='Prediction Probabilities'
        )

        st.plotly_chart(fig_prob, use_container_width=True)
