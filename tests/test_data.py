import sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from feature_selection_neat.data import load_telco_churn
from feature_selection_neat.baseline import log_reg_auc, select_kbest_log_reg


def test_loader_and_baselines():
    (train_X, train_y), (val_X, val_y), (test_X, test_y) = load_telco_churn()
    assert not train_X.empty and not val_X.empty and not test_X.empty
    assert train_X.shape[1] == val_X.shape[1] == test_X.shape[1]

    res_all = log_reg_auc(train_X, train_y, val_X, val_y, test_X, test_y)
    assert 0 <= res_all["val_auc"] <= 1
    assert 0 <= res_all["test_auc"] <= 1

    res_kbest = select_kbest_log_reg(
        train_X, train_y, val_X, val_y, test_X, test_y, k=50
    )
    assert res_kbest["n_features"] == 50
