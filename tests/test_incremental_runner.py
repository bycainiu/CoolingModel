import pandas as pd

from analysis.incremental_runner import IncrementalRunner
from analysis.result_store import ResultStore


def test_upsert_results_is_idempotent(local_tmp_path):
    store = ResultStore(base_dir=local_tmp_path)
    sample_results = pd.DataFrame(
        [
            {
                "time_point": "2026-04-21 12:00:00",
                "device_code": "CHP1",
                "metric_type": "power",
                "y_actual": 12.5,
                "y_predict": 11.9,
            }
        ]
    )
    store.upsert(sample_results)
    store.upsert(sample_results)
    saved = store.load_all()
    assert len(saved) == 1


class StubLoader:
    def __init__(self, df):
        self.df = df
        self.called_with = None

    def __call__(self, start, end):
        self.called_with = (start, end)
        return self.df.copy()


class StubPredictor:
    def predict(self, df, device_type):
        return pd.DataFrame(
            {
                "y_phy": [10.0] * len(df),
                "y_residual": [1.0] * len(df),
                "y_predict": [11.0] * len(df),
                "in_domain": [True] * len(df),
            }
        )


def test_runner_processes_only_new_points(local_tmp_path, sample_point_df):
    store = ResultStore(base_dir=local_tmp_path)
    store.upsert(
        pd.DataFrame(
            [
                {
                    "time_point": "2026-04-21 11:55:00",
                    "device_code": "CHP1",
                    "metric_type": "power",
                    "y_actual": 10.0,
                    "y_predict": 9.5,
                }
            ]
        )
    )
    loader = StubLoader(sample_point_df)
    runner = IncrementalRunner(loader=loader, predictor=StubPredictor(), store=store)

    runner.run()

    assert loader.called_with[0] == "2026-04-21 11:55:00"
    saved = store.load_all()
    assert len(saved) >= 8
    assert set(saved["device_code"]) >= {"CHP1", "MC1"}
