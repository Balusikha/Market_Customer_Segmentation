import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(file_path):

    df = pd.read_csv(file_path)

    df['Gender'] = df['Gender'].map({
        'Male': 0,
        'Female': 1
    })

    scaler = StandardScaler()

    features = [
        'Gender',
        'Age',
        'Annual Income (k$)',
        'Spending Score (1-100)'
    ]

    scaled_data = scaler.fit_transform(df[features])

    return df, scaled_data