from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def log_reg_auc(train_X, train_y, val_X, val_y, test_X, test_y):
    """
    Train logistic regression on train, evaluate AUC on val and test.
    Returns a dict with val_auc, test_auc, n_features, and the fitted model.
    """

    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=3000),
    )
    model.fit(train_X, train_y)

    val_pred = model.predict_proba(val_X)[:, 1]
    test_pred = model.predict_proba(test_X)[:, 1]

    val_auc = roc_auc_score(val_y, val_pred)
    test_auc = roc_auc_score(test_y, test_pred)

    return {
        "model": model,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "n_features": train_X.shape[1],
    }


def select_kbest_log_reg(train_X, train_y, val_X, val_y, test_X, test_y, k=100):
    """
    Select top-k features with ANOVA F-test, then train logistic regression.
    Returns val/test AUC, feature count, and the fitted pipeline.
    """

    pipeline = make_pipeline(
        VarianceThreshold(threshold=0.0),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=3000),
    )

    pipeline.fit(train_X, train_y)

    val_pred = pipeline.predict_proba(val_X)[:, 1]
    test_pred = pipeline.predict_proba(test_X)[:, 1]

    val_auc = roc_auc_score(val_y, val_pred)
    test_auc = roc_auc_score(test_y, test_pred)

    return {
        "model": pipeline,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "n_features": k,
    }
