import preprocess
import download_data
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from model import estimators
import lightgbm as lgbm
import sklearn as skl

download_data.get_data()

data = pd.read_csv("../data/row/data.csv")

preprocess.data_preprocessing(data, preprocessing.LabelEncoder(), preprocessing.StandardScaler())

df = pd.read_csv("../data/processed/data_processed.csv")

X_data, y_data = df.iloc[:, :-1], df.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.3, random_state=42)
best_estimators_score = pd.DataFrame(np.array([0.0] * 8).reshape(-1, 1),
                                     index=["RidgeClassifier", "SVC", "Logistic regression", "KNN", "Decision Tree",
                                            "Random Forest", "Gradient Boosting", "LightGBM"], columns=["score"])

for i, est in enumerate(estimators):
    fitted_est = est.fit(X_data, y_data)

    best_estimators_score.iloc[i, 0] = fitted_est.best_score_

train_lgbm = lgbm.Dataset(X_train.to_numpy(), label=y_train.to_numpy())
param = {'objective': 'multiclassova', "metric": ["auc_mu"], "learning_rate": 0.05, "feature_fraction": 0.8,
         "num_class": 4}
lgbm_model = lgbm.train(params=param, train_set=train_lgbm)

pred = lgbm_model.predict(X_test)
y_pred = np.argmax(pred, axis=1)

f1_lgbm = skl.metrics.f1_score(y_test, y_pred, average="macro")

best_estimators_score.iloc[7, 0] = f1_lgbm

num_best_model = np.argmax(best_estimators_score.values)

if num_best_model != 7:
    joblib.dump(estimators[num_best_model].best_estimator_, "..\models\model.pkl")
else:
    joblib.dump(lgbm_model, "..\models\model.pkl")
