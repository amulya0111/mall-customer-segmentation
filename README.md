# 🛍️ Mall Customer Segmentation

## 📌 Overview
This project uses K-Means clustering to segment mall customers based on their annual income and spending score.

## 📊 Dataset
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## ⚙️ Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## 🧠 Methodology
1. Data preprocessing
2. Feature selection
3. Elbow method to find optimal clusters
4. K-Means clustering
5. Visualization

## 📈 Results
Customers are segmented into 5 clusters:
- High income, high spending
- High income, low spending
- Low income, high spending
- Low income, low spending
- Average customers

## 🚀 How to Run

```bash
pip install -r requirements.txt
python main.py