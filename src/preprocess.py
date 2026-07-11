import pandas as pd
import numpy as np


def data_preprocessing(df, encoder, scaler):
    df.drop_duplicates(inplace=True)

    features = df.columns.to_numpy()[:-1]

    corr_matrix = df[features].corr(method="spearman")

    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] >= 0.6)]

    df.drop(to_drop, axis=1, inplace=True)

    new_features = df.columns.to_numpy()[:-1]

    df["Air Quality"] = encoder.fit_transform(df["Air Quality"])

    encoded_array = scaler.fit_transform(df[new_features])
    df[new_features] = df[new_features].astype(float)
    df.loc[:, new_features] = pd.DataFrame(encoded_array, columns=new_features)

    df.to_csv("../data/processed/data_processed.csv", index=False)

    return df
