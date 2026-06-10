import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def plot_elbow(data):

    wcss = []

    for i in range(1, 11):

        kmeans = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        kmeans.fit(data)

        wcss.append(kmeans.inertia_)

    plt.figure(figsize=(8,5))

    plt.plot(range(1,11), wcss, marker='o')

    plt.title("Elbow Method")
    plt.xlabel("Clusters")
    plt.ylabel("WCSS")

    plt.savefig("outputs/elbow_method.png")

    plt.close()


def plot_clusters(df):

    plt.figure(figsize=(8,6))

    plt.scatter(
        df['Annual Income (k$)'],
        df['Spending Score (1-100)'],
        c=df['Cluster']
    )

    plt.xlabel("Income")
    plt.ylabel("Spending Score")

    plt.savefig("outputs/customer_clusters.png")

    plt.close()


def plot_pca(pca_data, labels):

    plt.figure(figsize=(8,6))

    plt.scatter(
        pca_data[:,0],
        pca_data[:,1],
        c=labels
    )

    plt.xlabel("PCA1")
    plt.ylabel("PCA2")

    plt.savefig("outputs/pca_clusters.png")

    plt.close()