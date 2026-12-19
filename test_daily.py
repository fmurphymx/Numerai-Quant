import os
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import pandas as pd
import numpy as np
import lightgbm as lgb

from cryptography.fernet import Fernet

from daily import (
    ID,
    run,
    load_model,
    get_model_id
)


class TestRun(unittest.TestCase):

    def setUp(self):

        self.frame = pd.DataFrame({
            "feature_x": np.arange(200),
            ID: list(map(str, range(200)))
        })

        self.model = lgb.LGBMRegressor(
            n_estimators=10,
            verbosity=-1,
            n_jobs=2
        ).fit(
            self.frame[["feature_x"]].astype("float32"),
            np.arange(200)
        ).booster_

        self.api = Mock()

        self.api.tournament_id = 8

        self.api.get_current_round.return_value = 12

        self.api.check_round_open.return_value = True

        self.api.get_models.return_value = {
            "SURVIVAL": "demo",
            "SOF": "protected_model",
            "PHOBOS": "other_model"
        }

        self.api.get_submission_filenames.return_value = []

        self.api.download_dataset.side_effect = (
            lambda name, dest_path, round_num:
            self.frame.to_parquet(dest_path)
        )

    # 1. Simulación normal

    def test_dry(self):

        run(self.api, self.model)

        self.api.upload_predictions.assert_not_called()
        self.api.get_models.assert_not_called()

    # 2. Identificación de SURVIVAL

    def test_model_selection(self):

        model_id = get_model_id(self.api)

        self.assertEqual(model_id, "demo")

    # 3. Protección de SOF

    def test_protect_sof(self):

        self.api.get_models.return_value = {
            "SOF": "protected_model"
        }

        with self.assertRaises(ValueError):

            run(self.api, self.model, send=True)

        self.api.upload_predictions.assert_not_called()

    # 4. Autenticación sin envío

    def test_check_account(self):

        run(
            self.api,
            self.model,
            check_account=True
        )

        self.api.get_models.assert_called_once()

        self.api.get_submission_filenames.assert_called_once()

        self.api.upload_predictions.assert_not_called()

    # 5. Evitar envíos duplicados

    def test_skip(self):

        self.api.get_submission_filenames.return_value = [1]

        run(self.api, self.model, send=True)

        self.api.download_dataset.assert_not_called()

        self.api.upload_predictions.assert_not_called()

    # 6. Envío simulado

    def test_send(self):

        def upload(path, model_id):

            df = pd.read_csv(path)

            self.assertEqual(
                list(df.columns),
                [ID, "prediction"]
            )

            self.assertTrue(
                df.prediction.between(0, 1).all()
            )

            self.assertEqual(len(df), 200)

            self.assertEqual(model_id, "demo")

            self.assertNotEqual(
                model_id,
                "protected_model"
            )

            return "ok"

        self.api.upload_predictions.side_effect = upload

        run(self.api, self.model, send=True)

        self.api.upload_predictions.assert_called_once()

    # 7. Cambio de ronda

    def test_change(self):

        self.api.get_current_round.side_effect = [12, 13]

        with self.assertRaises(RuntimeError):

            run(self.api, self.model, send=True)

        self.api.upload_predictions.assert_not_called()

    # 8. Ronda cerrada

    def test_closed(self):

        self.api.check_round_open.return_value = False

        run(self.api, self.model, send=True)

        self.api.upload_predictions.assert_not_called()

    # 9. Acciones duplicadas

    def test_duplicate(self):

        self.frame[ID] = "x"

        with self.assertRaises(ValueError):

            run(self.api, self.model, send=True)

        self.api.upload_predictions.assert_not_called()

    # 10. Cifrado y descifrado

    def test_encrypted(self):

        key = Fernet.generate_key()

        encrypted = Fernet(key).encrypt(
            self.model.model_to_string().encode()
        )

        with patch.dict(
            os.environ,
            MODEL_KEY=key.decode()
        ), patch.object(
            Path,
            "read_bytes",
            return_value=encrypted
        ):

            run(self.api, load_model())

        self.api.upload_predictions.assert_not_called()


if __name__ == "__main__":

    unittest.main()
