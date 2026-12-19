"""Numerai Classic - Automated predictions for SURVIVAL."""

import argparse
import os
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from cryptography.fernet import Fernet
from numerapi import NumerAPI


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

ID = "numerai_ticker"
VERSION = "v6.0"
MODEL_NAME = "SURVIVAL"


# ============================================================
# CARGAR Y DESCIFRAR EL MODELO
# ============================================================

def load_model():

    key = os.environ["MODEL_KEY"].encode()

    encrypted_data = Path("model.enc").read_bytes()

    data = Fernet(key).decrypt(encrypted_data)

    model = lgb.Booster(model_str=data.decode())

    print("Modelo descifrado correctamente.")
    print(f"Número de árboles: {model.num_trees()}")
    print(f"Número de variables: {model.num_feature()}")

    return model


# ============================================================
# IDENTIFICAR EL MODELO DE NUMERAI
# ============================================================

def get_model_id(api):

    models = api.get_models()

    matches = [
        model_id
        for name, model_id in models.items()
        if name.upper() == MODEL_NAME
    ]

    if len(matches) != 1:
        raise ValueError(
            f"No se pudo identificar el modelo {MODEL_NAME}"
        )

    model_id = matches[0]

    if not model_id:
        raise ValueError("Identificador de modelo vacío.")

    print("Autenticación correcta.")
    print(f"Modelo seleccionado: {MODEL_NAME}")

    return model_id


# ============================================================
# GENERAR PREDICCIONES
# ============================================================

def predict(model, path):

    cols = model.feature_name()

    if (
        not cols
        or "feature_country" in cols
        or not all(c.startswith("feature_") for c in cols)
    ):
        raise ValueError("Variables inesperadas.")

    frame = pd.read_parquet(
        path,
        columns=[ID] + cols
    ).set_index(ID)

    if (
        frame.empty
        or frame.index.hasnans
        or not frame.index.is_unique
    ):
        raise ValueError("Identificadores inválidos.")

    x = frame[cols].astype("float32")

    if (
        np.isinf(x.to_numpy()).any()
        or x.isna().all(axis=1).any()
    ):
        raise ValueError("Variables inválidas.")

    raw = pd.Series(
        model.predict(x),
        index=x.index,
        name="prediction"
    )

    if (
        not np.isfinite(raw).all()
        or raw.nunique() < 2
    ):
        raise ValueError("Predicciones inválidas.")

    predictions = raw.rank(
        pct=True,
        method="average"
    ).to_frame()

    print("Predicciones generadas correctamente.")
    print(f"Acciones analizadas: {len(predictions):,}")
    print(f"Predicción mínima: {predictions.prediction.min():.6f}")
    print(f"Predicción máxima: {predictions.prediction.max():.6f}")
    print(f"Predicción media: {predictions.prediction.mean():.6f}")
    print(f"Desviación estándar: {predictions.prediction.std():.6f}")

    return predictions


# ============================================================
# VERIFICAR ENVÍOS EXISTENTES
# ============================================================

def selected(api, num, model_id):

    submissions = api.get_submission_filenames(
        model_id=model_id,
        round_num=num,
        tournament=api.tournament_id
    )

    return bool(submissions)


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def run(api, model, send=False, check_account=False):

    print("=" * 60)
    print("NUMERAI CLASSIC - GITHUB AUTOMATION")
    print("=" * 60)

    model_id = None

    # Verificar autenticación cuando corresponda

    if send or check_account:
        model_id = get_model_id(api)

    # Verificar que exista una ronda abierta para enviar

    if send and not api.check_round_open():

        print("Sin ronda abierta.")
        print("No se envió ninguna predicción.")

        return

    # Obtener ronda actual

    num = api.get_current_round()

    if not num:
        raise RuntimeError("No se encontró una ronda actual.")

    print(f"Ronda actual: {num}")

    # Consultar envíos existentes

    if send or check_account:

        already_selected = selected(
            api,
            num,
            model_id
        )

        print("Consulta de envíos realizada correctamente.")

        if already_selected:

            print(f"Ya existe un envío para la ronda {num}.")

            if send:
                print("Se conserva el envío existente.")
                return

    # Descargar datos actuales

    with tempfile.TemporaryDirectory() as tmp:

        path = str(Path(tmp) / "live.parquet")

        print("Descargando datos de Numerai...")

        api.download_dataset(
            f"{VERSION}/live.parquet",
            dest_path=path,
            round_num=num
        )

        print("Descarga completada.")

        # Generar predicciones

        pred = predict(model, path)

        print(
            f"Ronda {num} | "
            f"{len(pred):,} predicciones verificadas"
        )

        # Simulación sin envío

        if not send:

            print("=" * 60)
            print("SIMULACIÓN COMPLETADA")
            print("No se enviaron predicciones.")
            print("=" * 60)

            return

        # Preparar archivo CSV

        csv = str(Path(tmp) / "submission.csv")

        pred.to_csv(csv)

        # Verificar nuevamente la ronda

        if (
            not api.check_round_open()
            or num != api.get_current_round()
        ):
            raise RuntimeError(
                "La ronda cambió o está cerrada."
            )

        # Evitar duplicar un envío seleccionado

        if selected(api, num, model_id):

            print("Se conserva el envío existente.")

            return

        # Enviar predicciones exclusivamente a SURVIVAL

        print(f"Enviando predicciones a {MODEL_NAME}...")

        submission_id = api.upload_predictions(
            csv,
            model_id=model_id
        )

        if not submission_id:
            raise RuntimeError(
                "Numerai no devolvió un identificador de envío."
            )

        print("=" * 60)
        print("SOLICITUD DE ENVÍO RECIBIDA POR NUMERAI")
        print(f"Modelo: {MODEL_NAME}")
        print(f"Ronda: {num}")
        print(f"Predicciones: {len(pred):,}")
        print("Verificar selección en el panel de Numerai.")
        print("=" * 60)


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--send",
        action="store_true",
        help="Enviar predicciones reales a Numerai."
    )

    group.add_argument(
        "--check-account",
        action="store_true",
        help="Verificar autenticación sin enviar predicciones."
    )

    args = parser.parse_args()

    try:

        api = NumerAPI()

        model = load_model()

        run(
            api=api,
            model=model,
            send=args.send,
            check_account=args.check_account
        )

    except Exception as exc:

        # Evitar exponer credenciales en registros públicos.

        raise SystemExit(
            f"Error {type(exc).__name__}. "
            "Revisa modelo, credenciales, ronda y conexión."
        ) from None
