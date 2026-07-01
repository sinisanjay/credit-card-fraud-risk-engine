from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def create_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                'numeric_scaler',
                StandardScaler(),
                ['Time', 'Amount']
            )
        ],
        remainder='passthrough'
    )
    return preprocessor

def split_data(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )
    return X_train, X_test, y_train, y_test