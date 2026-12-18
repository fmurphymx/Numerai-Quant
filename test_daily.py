import os
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
import lightgbm as lgb
from cryptography.fernet import Fernet
from daily import ID, run, load_model


@patch.dict(os.environ, {"NUMERAI_MODEL_ID": "demo"})
class TestRun(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"feature_x": np.arange(200), ID: list(map(str, range(200)))})
        self.model = lgb.LGBMRegressor(n_estimators=10, verbosity=-1, n_jobs=2).fit(
            self.frame[["feature_x"]].astype("float32"), np.arange(200)).booster_
        self.api = Mock()
        self.api.get_current_round.return_value = 12
        self.api.get_models.return_value = {"test": "demo"}
        self.api.get_submission_filenames.return_value = []
        self.api.download_dataset.side_effect = lambda name, dest_path, round_num: self.frame.to_parquet(dest_path)

    def test_dry(self):
        run(self.api, self.model)
        self.api.upload_predictions.assert_not_called()

    def test_skip(self):
        self.api.get_submission_filenames.return_value = [1]
        run(self.api, self.model, True)
        self.api.download_dataset.assert_not_called()
        self.api.upload_predictions.assert_not_called()

    def test_send(self):
        def upload(path, model_id):
            df = pd.read_csv(path)
            self.assertEqual(list(df), [ID, "prediction"])
            self.assertTrue(df.prediction.between(0, 1).all())
            self.assertEqual(len(df), 200)
            return "ok"
        self.api.upload_predictions.side_effect = upload
        run(self.api, self.model, True)
        self.api.upload_predictions.assert_called_once()

    def test_change(self):
        self.api.get_current_round.side_effect = [12, 13]
        with self.assertRaises(RuntimeError):
            run(self.api, self.model, True)
        self.api.upload_predictions.assert_not_called()

    def test_closed(self):
        self.api.check_round_open.return_value = False
        run(self.api, self.model, True)
        self.api.upload_predictions.assert_not_called()

    def test_duplicate(self):
        self.frame[ID] = "x"
        with self.assertRaises(ValueError):
            run(self.api, self.model, True)
        self.api.upload_predictions.assert_not_called()

    def test_encrypted(self):
        key = Fernet.generate_key()
        encrypted = Fernet(key).encrypt(self.model.model_to_string().encode())
        with patch.dict(os.environ, MODEL_KEY=key.decode()), patch.object(Path, "read_bytes", return_value=encrypted):
            run(self.api, load_model())
