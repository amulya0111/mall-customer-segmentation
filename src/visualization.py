import matplotlib.pyplot as plt

def plot_elbow(wcss):
    plt.figure()
    plt.plot(range(1, 11), wcss)
    plt.title('Elbow Method')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.savefig("outputs/elbow_plot.png")
    plt.close()


def plot_clusters(X, y_kmeans, kmeans):
    plt.figure()

    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y_kmeans)
    plt.scatter(kmeans.cluster_centers_[:, 0],
                kmeans.cluster_centers_[:, 1],
                s=200, marker='X')

    plt.xlabel('Annual Income')
    plt.ylabel('Spending Score')
    plt.title('Customer Segments')

    plt.savefig("outputs/clusters.png")
    plt.close()