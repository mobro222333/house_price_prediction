# Ames Home Price Estimator

A Streamlit app that estimates house prices with XGBoost. Unknown details can be left at typical values.

## Run on your computer
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload everything in this folder, keeping the folder structure.
2. Go to https://share.streamlit.io, sign in with GitHub and choose to create an app.
3. Select the repository and branch, and set the main file to `app.py`.
4. In the advanced settings choose Python 3.12, then deploy.

## Files
| File | Purpose |
|---|---|
| app.py | The web app |
| model.json | Trained XGBoost model |
| model_metadata.json | Columns, defaults, options, ranges and test scores |
| house_ready.csv | Data for the insights tab and for retraining |
| train_model.py | Rebuilds model.json and model_metadata.json |
| requirements.txt | Python packages |
| assets/street.svg | Background illustration |
| .streamlit/config.toml | Colors |
