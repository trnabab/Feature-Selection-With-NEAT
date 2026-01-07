import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def load_telco_churn(
    path="data/raw/telco_churn.csv",
    val_size=0.15,
    test_size=0.15,
    random_state=42,
):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # Drop ID and missing columns
    df = df.drop(
        columns=[
            "CustomerID",
            "Churn Label",
            "Churn Score",
            "Churn Reason",
        ],
        errors="ignore",
    )

    # Fix Total Charges blanks and convert to float
    df["Total Charges"] = df["Total Charges"].replace(" ", pd.NA)
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())

    # Target and features
    y = df["Churn Value"]
    X = df.drop(columns=["Churn Value"])

    # Split train, val, test set
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=val_size + test_size, stratify=y, random_state=random_state
    )

    rel_test_size = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=rel_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    # Encoding catergoricals
    cat_cols = X_train.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(X_train[cat_cols])

    def encode_split(X):
        cat_encoded = encoder.transform(X[cat_cols])
        cat_feature_names = encoder.get_feature_names_out(cat_cols)
        cat_df = pd.DataFrame(cat_encoded, columns=cat_feature_names, index=X.index)
        num_df = X[num_cols].reset_index(drop=True)
        cat_df = cat_df.reset_index(drop=True)
        return pd.concat([num_df, cat_df], axis=1)

    X_train_enc = encode_split(X_train)
    X_val_enc = encode_split(X_val)
    X_test_enc = encode_split(X_test)

    return (
        (X_train_enc, y_train.reset_index(drop=True)),
        (X_val_enc, y_val.reset_index(drop=True)),
        (X_test_enc, y_test.reset_index(drop=True)),
    )
