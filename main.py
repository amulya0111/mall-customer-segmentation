from src.data_preprocessing import load_data, select_features
from src.clustering import find_optimal_clusters, apply_kmeans
from src.visualization import plot_elbow, plot_clusters
from src.insights import generate_insights


def main():
    # Load data
    df = load_data("data/Mall_Customers.csv")

    # Select features
    X = select_features(df)

    # Find optimal clusters
    wcss = find_optimal_clusters(X)

    # Plot elbow graph
    plot_elbow(wcss)

    # Apply KMeans
    df, y_kmeans, kmeans = apply_kmeans(df, X, n_clusters=5)

    # Plot clusters
    plot_clusters(X, y_kmeans, kmeans)

    # Save output
    df.to_csv("outputs/segmented_customers.csv", index=False)
    # After clustering
insights = generate_insights(df)

for insight in insights:
    print(insight)
if __name__ == "__main__":
    main()