from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def get_models(seed: int) -> dict:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(random_state=seed)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
    }


def get_param_grids() -> dict:
    return {
        "Logistic Regression": {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
        "SVM (RBF)": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]},
        "KNN": {"kneighborsclassifier__n_neighbors": [3, 5, 7, 11, 15]},
        "Random Forest": {"n_estimators": [200, 400], "max_depth": [None, 10, 20]},
        "Gradient Boosting": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [2, 3],
        },
    }
