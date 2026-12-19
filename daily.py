"""Numerai Classic. Only --send can upload predictions."""
import argparse
import os
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from cryptography.fernet import Fernet
from numerapi import NumerAPI

ID = "numerai_ticker"


def load_model():
    data = Fernet(os.environ["MODEL_KEY"].encode()).decrypt(Path("model.enc").read_bytes())
    return lgb.Booster(model_str=data.decode())


def predict(model, path):
    cols = model.feature_name()
    if "feature_country" in cols or not all(c.startswith("feature_") for c in cols):
        raise ValueError("Unexpected features")
    frame = pd.read_parquet(path, columns=[ID] + cols).set_index(ID)
    if frame.empty or frame.index.hasnans or not frame.index.is_unique:
        raise ValueError("Invalid tickers")
    x = frame[cols].astype("float32")
    if np.isinf(x.to_numpy()).any() or x.isna().all(axis=1).any():
        raise ValueError("Invalid features")
    raw = pd.Series(model.predict(x), index=x.index, name="prediction")
    if not np.isfinite(raw).all() or raw.nunique() < 2:
        raise ValueError("Invalid predictions")
    return raw.rank(pct=True, method="average").to_frame()


def selected(api, num, model_id):
    return bool(api.get_submission_filenames(model_id=model_id, round_num=num,
                                             tournament=api.tournament_id))


def run(api, model, send=False):
    if send and not api.check_round_open():
        print("Sin ronda abierta. No se envió nada.")
        return
    num = api.get_current_round()
    if not num:
        raise RuntimeError("No current round")
    if send:
                models = api.get_models()

        matches = [
            model_id
            for name, model_id in models.items()
            if name.upper() == "SURVIVAL"
        ]

        if len(matches) != 1:
            raise ValueError("SURVIVAL no identificado")

        model_id = matches[0]

        print("Modelo seleccionado: SURVIVAL")
        if selected(api, num, model_id):
            print(f"Ronda {num} con envío seleccionado. Se conserva.")
            return
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "live.parquet")
        api.download_dataset("v6.0/live.parquet", dest_path=path, round_num=num)
        pred = predict(model, path)
        print(f"Ronda {num} | {len(pred)} predicciones verificadas")
        if not send:
            print("Simulación sin envío")
            return
        csv = str(Path(tmp) / "submission.csv")
        pred.to_csv(csv)
        if not api.check_round_open() or num != api.get_current_round():
            raise RuntimeError("Round changed or closed")
        if selected(api, num, model_id):
            print("Se conserva el envío existente.")
            return
        if not api.upload_predictions(csv, model_id=model_id):
            raise RuntimeError("Missing submission ID")
        print("Solicitud recibida por Numerai. Verifica su selección en el panel.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    try:
        run(NumerAPI(), load_model(), args.send)
    except Exception as exc:
        # Public logs must not expose signed URLs, credentials or API responses.
        raise SystemExit(f"Error {type(exc).__name__}. Revisa modelo, secretos, ronda y conexión.") from None
