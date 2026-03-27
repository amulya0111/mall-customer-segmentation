from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

def hierarchical_clustering(X):
    linked = linkage(X, method='ward')

    plt.figure(figsize=(10, 7))
    dendrogram(linked)
    plt.title("Dendrogram")
    plt.xlabel("Customers")
    plt.ylabel("Distance")
    plt.savefig("outputs/dendrogram.png")
    plt.close()