import os
import pandas as pd
from sklearn.cluster import KMeans

def main():
    csv_file = 'Mall_Customers.csv'
    
    if not os.path.exists(csv_file):
        print(f"Error: '{csv_file}' not found in the directory!")
        print("Please download 'Mall_Customers.csv' and place it in this folder.")
        return

    df = pd.read_csv(csv_file)
    print(f"Dataset successfully loaded! Shape: {df.shape}\n")

    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    print("--- Running Elbow Method to find optimal K ---")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    for k, score in enumerate(wcss, 1):
        print(f"K = {k} | WCSS (Inertia): {score:.2f}")

    optimal_k = 5
    print(f"\nFitting final K-Means model with optimal K = {optimal_k}...")
    
    kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X)

    print("\n================== CLUSTER CENTROIDS ==================")
    centroids = kmeans.cluster_centers_
    for idx, centroid in enumerate(centroids):
        print(f"Cluster {idx}: Avg Income = ${centroid[0]:.2f}k | Avg Spending Score = {centroid[1]:.2f}")
    print("=======================================================\n")

    print("================== CUSTOMER COUNT PER CLUSTER ==================")
    print(df['Cluster'].value_counts().sort_index())
    print("================================================================")

if __name__ == "__main__":
    main()