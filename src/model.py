import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

estimators = [GridSearchCV(RidgeClassifier(), {"alpha": np.linspace(0.1, 10, 3)}, scoring="f1_macro"),
              GridSearchCV(SVC(), {}, scoring="f1_macro"),
              GridSearchCV(LogisticRegression(), {"max_iter": np.linspace(500, 1500, 3, dtype=int)},
                           scoring="f1_macro"),
              GridSearchCV(KNeighborsClassifier(),
                           {"weights": ["uniform", "distance"], "n_neighbors": np.linspace(3, 5, 3, dtype=int)},
                           scoring="f1_macro"),
              GridSearchCV(DecisionTreeClassifier(), {"max_depth": np.linspace(5, 15, 10, dtype=int)},
                           scoring="f1_macro"),
              GridSearchCV(RandomForestClassifier(),
                           {"n_estimators": np.linspace(50, 150, 3, dtype=int), "max_depth": [8, 10, 3]},
                           scoring="f1_macro"),
              GridSearchCV(GradientBoostingClassifier(), {"max_depth": np.linspace(3, 5, 3, dtype=int),
                                                          "n_estimators": np.linspace(50, 150, 3, dtype=int)},
                           scoring="f1_macro")]
