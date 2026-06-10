import os

from src.data_preprocessing import load_and_preprocess
from src.rfm_analysis import create_rfm
from src.pca_analysis import perform_pca
from src.clustering import find_clusters
from src.visualization import (
    plot_elbow,
    plot_clusters,
    plot_pca
)

os.makedirs("outputs", exist_ok=True)

df, scaled_data = load_and_preprocess(
    "dataset/Mall_Customers.csv"
)

# RFM

rfm = create_rfm(df)

# Elbow Method

plot_elbow(scaled_data)

# Clustering

labels, model = find_clusters(
    scaled_data,
    k=5
)

df['Cluster'] = labels

# PCA

pca_data = perform_pca(scaled_data)

# Visualizations

plot_clusters(df)

plot_pca(
    pca_data,
    labels
)

# Cluster Report

report = df.groupby('Cluster').agg({
    'Age': 'mean',
    'Annual Income (k$)': 'mean',
    'Spending Score (1-100)': 'mean'
})

report.to_csv(
    "outputs/cluster_report.csv"
)

print("Project Executed Successfully")