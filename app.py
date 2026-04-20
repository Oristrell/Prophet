from fastapi import FastAPI, UploadFile, File
import pandas as pd
from prophet import Prophet
import json

app = FastAPI()

# OPTIONAL: load holidays once
holidays = None  # or your holidays dataframe

@app.post("/predict/")
async def predict(file: UploadFile = File(...), holidays_json: str = Form(None)):  
    # 1. Read uploaded CSV and rename
    df = pd.read_csv(file.file)
    df = df.rename(columns={"data": "ds", "altes_reals": "y"})
    df["ds"] = pd.to_datetime(df["ds"])

    # 2. Load holidays if provided
    if holidays_json:
        holidays_list = json.loads(holidays_json)

        holidays_df = pd.DataFrame({
            "ds": pd.to_datetime(holidays_list),
            "holiday": "custom"
        })

        holidays_df["lower_window"] = 0
        holidays_df["upper_window"] = 0

        holidays = holidays_df

    # 3. Train model
    model = Prophet(interval_width=0.80, holidays=holidays)
    model.fit(df)

    # 4. Predict
    future = model.make_future_dataframe(periods=7)
    forecast = model.predict(future)

    # 6. Filter & clean (your logic)
    diaactual = df["ds"].max()

    forecast = forecast.loc[forecast["ds"] >= diaactual].copy()
    forecast = forecast.rename(columns={
        "ds": "data",
        "yhat": "prediccions",
        "yhat_lower": "pred_low",
        "yhat_upper": "pred_up"
    })

    forecast.loc[forecast["prediccions"] < 0, "prediccions"] = 0
    forecast.loc[forecast["pred_low"] < 0, "pred_low"] = 0

    # 7. Return JSON
    return json.loads(forecast.to_json(orient="records", date_format="iso"))