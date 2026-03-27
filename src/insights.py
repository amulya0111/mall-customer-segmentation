def generate_insights(df):
    insights = []

    grouped = df.groupby('Cluster').mean()

    for cluster in grouped.index:
        income = grouped.loc[cluster, 'Annual Income (k$)']
        score = grouped.loc[cluster, 'Spending Score (1-100)']

        if income > 70 and score > 70:
            insights.append(f"Cluster {cluster}: High value customers (target with premium offers)")
        elif income > 70 and score < 40:
            insights.append(f"Cluster {cluster}: Rich but low spenders (focus on engagement)")
        elif income < 40 and score > 70:
            insights.append(f"Cluster {cluster}: Low income high spenders (impulsive buyers)")
        else:
            insights.append(f"Cluster {cluster}: Average customers")

    return insights