from sklearn.cluster import KMeans


def find_clusters(data, k=5):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(data)

    return labels, kmeans