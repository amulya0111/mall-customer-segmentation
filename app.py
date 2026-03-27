import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Mall Customer Segmentation", layout="wide")

st.title("🛍️ Mall Customer Segmentation App")

# -------------------------------
# Load Data
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/Mall_Customers.csv")

df = load_data()

# -------------------------------
# Sidebar Filters
# -------------------------------
st.sidebar.header("🔍 Filters")

gender_filter = st.sidebar.multiselect(
    "Select Gender",
    options=df['Gender'].unique(),
    default=df['Gender'].unique()
)

age_range = st.sidebar.slider(
    "Select Age Range",
    int(df['Age'].min()),
    int(df['Age'].max()),
    (18, 70)
)

# Apply filters
df_filtered = df[
    (df['Gender'].isin(gender_filter)) &
    (df['Age'].between(age_range[0], age_range[1]))
]

st.subheader("📊 Dataset Preview")
st.write(df_filtered.head())

# -------------------------------
# Feature Selection
# -------------------------------
X = df_filtered[['Annual Income (k$)', 'Spending Score (1-100)']]

# -------------------------------
# Cluster Selection
# -------------------------------
st.subheader("⚙️ Clustering Settings")
k = st.slider("Select number of clusters", 2, 10, 5)

# -------------------------------
# Apply KMeans
# -------------------------------
kmeans = KMeans(n_clusters=k, random_state=42)
df_filtered['Cluster'] = kmeans.fit_predict(X)

# -------------------------------
# Plot Clusters
# -------------------------------
st.subheader("📈 Customer Segments")

fig, ax = plt.subplots()

scatter = ax.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=df_filtered['Cluster'],
    cmap='viridis',
    s=60
)

# Centroids
ax.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=250,
    c='red',
    marker='X',
    label='Centroids'
)

ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("Customer Segmentation")
ax.legend()

st.pyplot(fig)

# -------------------------------
# Cluster Insights
# -------------------------------
st.subheader("🧠 Cluster Insights")

for i in range(k):
    cluster_data = df_filtered[df_filtered['Cluster'] == i]

    avg_income = cluster_data['Annual Income (k$)'].mean()
    avg_score = cluster_data['Spending Score (1-100)'].mean()

    if avg_income > 70 and avg_score > 70:
        label = "💎 Premium Customers (High income, high spending)"
    elif avg_income > 70 and avg_score < 40:
        label = "🧠 Careful Customers (High income, low spending)"
    elif avg_income < 40 and avg_score > 70:
        label = "💳 Impulsive Customers (Low income, high spending)"
    elif avg_income < 40 and avg_score < 40:
        label = "🚫 Low Value Customers"
    else:
        label = "🙂 Average Customers"

    st.markdown(f"### Cluster {i}")
    st.write(f"**Type:** {label}")
    st.write(f"**Customers:** {len(cluster_data)}")
    st.write(f"**Avg Income:** {avg_income:.2f}")
    st.write(f"**Avg Spending Score:** {avg_score:.2f}")
    st.write("---")

# -------------------------------
# Predict Customer Segment
# -------------------------------
st.subheader("🎯 Predict Customer Segment")

income_input = st.number_input("Enter Annual Income (k$)", min_value=0, max_value=150, value=50)
score_input = st.number_input("Enter Spending Score (1-100)", min_value=1, max_value=100, value=50)

if st.button("Predict Cluster"):
    new_data = [[income_input, score_input]]
    cluster = kmeans.predict(new_data)[0]
    st.success(f"This customer belongs to Cluster {cluster}")

# -------------------------------
# Download Data
# -------------------------------
st.subheader("⬇️ Download Segmented Data")

csv = df_filtered.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download CSV",
    data=csv,
    file_name='segmented_customers.csv',
    mime='text/csv'
)