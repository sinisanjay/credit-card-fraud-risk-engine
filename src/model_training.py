# model_training.py

"model building, training, hyperparameter tuning"

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from preprocessing import create_preprocessor

def create_logistic_pipeline():
    preprocessor = create_preprocessor()

    return Pipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('model', LogisticRegression(max_iter=1000))
    ])

def create_randomforest_pipeline():
    preprocessor = create_preprocessor()

    return Pipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('model', RandomForestClassifier(
                    n_estimators=100,
                    max_depth=None,
                    random_state=42,
                    n_jobs=-1))
    ])

def create_xgboost_pipeline():

    preprocessor = create_preprocessor()

    return Pipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('model', XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric='aucpr'
        ))
    ])

