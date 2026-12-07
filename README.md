# Predicting MI or Fatal CHD: Framingham Heart Study

An interactive machine learning application exploring cardiovascular risk factors and predicting myocardial infarction (MI) or fatal coronary heart disease (CHD).

## About the Project

This project uses data from the Framingham Heart Study to explore cardiovascular risk factors and assess their contribution to predicting MI or fatal CHD.

The application provides three main features:

- **Explore the Cohort:** Visualise participant characteristics, cardiovascular markers and event rates.
- **Risk Estimator:** Estimate cardiovascular risk based on individual clinical and lifestyle characteristics using two machine learning models.
- **About:** Learn about the dataset, research question, modelling approach and limitations.

## Models

Two logistic regression models are implemented:

- **Model A:** Uses smoking status, age and sex.
- **Model C:** Extends Model A by including blood pressure, cholesterol, glucose and BMI.

## Technologies Used

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- Plotly
- Joblib

## How to Run the Application

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Limitations

The models use baseline measurements and a binary outcome over a 24-year follow-up. The Framingham cohort dates from the 1950s, and the model outputs are relative risk scores rather than calibrated absolute probabilities. The application is intended for research and data exploration, not clinical decision-making.
