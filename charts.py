"""Part C Task 5: Chart-drawing functions returning matplotlib Figures (Agg backend)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bar chart of mean resolution hours across the four metro cities."""
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#2b5c8f", "#4a7eb5", "#d95f02", "#7570b3"])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_xlabel("Metro City")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h vs Bengaluru {means['Bengaluru']:.1f}h"
    )
    return fig


def chart_resolution_hist(tickets):
    """Histogram of closed-ticket resolution_hours."""
    closed = tickets[tickets["resolution_hours"].notna()]
    vals = closed["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#3b75af", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Ticket Count")
    ax.set_title(
        f"Resolution times are right-skewed (median {vals.median():.1f}h, n={len(vals)})"
    )
    return fig


def chart_corr_heatmap(features):
    """Correlation heatmap of numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number").drop(columns=[], errors="ignore")
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"Feature correlation matrix across {len(features)} subscribers")
    return fig
