import os
import re
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

# File configuration
DATA_FILE = "ipl_sales_records.csv"


def generate_mock_dataset():
    """Scrapes baseline records and uses NumPy to assemble a robust sample dataset

    containing both Sales and IPL-style contextual features.
    """
    print(
        f"'{DATA_FILE}' not found. Generating an integrated dataset via web scraping..."
    )
    url = "https://toscrape.com"

    try:
        response = requests.get(url, timeout=10)
        response.encoding = "utf-8"
        soup = BeautifulSoup(response.text, "html.parser")
        book_pods = soup.find_all("article", class_="product_pod")
        titles = [pod.h3.a["title"] for pod in book_pods]
    except Exception:
        # Fallback names if network requests are blocked
        titles = [f"Product/Item Asset {i}" for i in range(1, 21)]

    # ADD THIS SAFETY NET LINE RIGHT HERE:
    if not titles:
        titles = [f"Product/Item Asset {i}" for i in range(1, 21)]

    np.random.seed(42)
    rows = 50

    # Repeat or slice base scraped text array to fit target dimensions
    base_items = (titles * ((rows // len(titles)) + 1))[:rows]

    # Structural regional and team matrices
    regions = ["North", "South", "East", "West", "Central"]
    teams = ["MI", "CSK", "RCB", "KKR", "SRH", "DC", "RR", "LSG"]

    # Generate synthetic metrics using NumPy distributions
    sales_units = np.random.randint(10, 150, size=rows)
    unit_prices = np.round(np.random.uniform(15.0, 95.0, size=rows), 2)
    sponsorship_deals = np.random.choice(
        [250000, 500000, 750000, np.nan], size=rows, p=[0.4, 0.3, 0.2, 0.1]
    )
    stadium_attendance = np.random.choice(
        [35000, 42000, 50000, np.nan], size=rows, p=[0.5, 0.25, 0.15, 0.1]
    )

    raw_data = {
        "Transaction_ID": [f"TXN-{1000+i}" for i in range(rows)],
        "Item_Name": base_items,
        "Region": np.random.choice(regions, size=rows),
        "Associated_Team": np.random.choice(teams, size=rows),
        "Units_Sold": sales_units,
        "Unit_Price": unit_prices,
        "Sponsorship_Revenue": sponsorship_deals,
        "Match_Attendance": stadium_attendance,
    }

    df_raw = pd.DataFrame(raw_data)
    df_raw.to_csv(DATA_FILE, index=False)
    print(f"Successfully created and stored dataset as '{DATA_FILE}'!\n")


def load_and_clean_data(filepath):
    """Loads CSV dataset and cleans missing metrics using Pandas and NumPy."""
    df = pd.read_csv(filepath)

    print("=== DATA QUALITY PROFILE (BEFORE CLEANING) ===")
    print(df.isna().sum())
    print("-" * 50)

    # Clean Missing Values: Calculate means via NumPy to fill structural gaps
    mean_sponsorship = np.nanmean(df["Sponsorship_Revenue"])
    df["Sponsorship_Revenue"] = df["Sponsorship_Revenue"].fillna(
        mean_sponsorship
    )

    # Impute missing attendance gaps using the overall median value
    median_attendance = np.nanmedian(df["Match_Attendance"])
    df["Match_Attendance"] = df["Match_Attendance"].fillna(median_attendance)

    # Dynamic Field Creation: Calculate Gross Revenue via NumPy vectorized operations
    df["Gross_Revenue"] = np.multiply(df["Units_Sold"], df["Unit_Price"])

    print("=== DATA QUALITY PROFILE (AFTER CLEANING) ===")
    print(df.isna().sum())
    print("=" * 50 + "\n")

    return df


def answer_business_questions(df):
    """Evaluates 6 fundamental financial and performance questions from the dataframe."""

    # Q1: What is the total combined Gross Revenue generated across all metrics?
    total_rev = np.sum(df["Gross_Revenue"])
    print(f"Q1: Total Combined Dataset Gross Revenue: £{total_rev:,.2f}")

    # Q2: Which performance Region yields the highest average product Unit Price?
    region_price = (
        df.groupby("Region")["Unit_Price"].mean().sort_values(ascending=False)
    )
    print(f"Q2: Top Region by Avg Price: {region_price.index[0]} (£{region_price.iloc[0]:.2f})")

    # Q3: What is the mean Sponsorship Revenue generated per franchised IPL Team?
    team_sponsorship = df.groupby("Associated_Team")["Sponsorship_Revenue"].mean()
    print("\nQ3: Mean Sponsorship Revenue per Team Profile:")
    for team, val in team_sponsorship.items():
        print(f"  - Team {team}: £{val:,.2f}")

    # Q4: Which franchise achieved the maximum overall unit volume sales?
    top_volume_team = (
        df.groupby("Associated_Team")["Units_Sold"].sum().idxmax()
    )
    total_units = df.groupby("Associated_Team")["Units_Sold"].sum().max()
    print(f"\nQ4: Highest Merchandising Volume Franchise: {top_volume_team} ({total_units} units sold)")

    # Q5: What is the average Match Attendance when segmented across territorial Regions?
    region_attendance = df.groupby("Region")["Match_Attendance"].mean()
    print("\nQ5: Average Stadium Match Attendance by Territory Region:")
    for region, att in region_attendance.items():
        print(f"  - {region} Region: {int(att):,} spectators")

    # Q6: What are the details of the top 3 highest-earning individual transactions?
    top_3_txns = df.nlargest(3, "Gross_Revenue")[
        ["Transaction_ID", "Associated_Team", "Gross_Revenue"]
    ]
    print("\nQ6: Top 3 Most Valuable Data Transactions:")
    for idx, row in top_3_txns.iterrows():
        print(f"  - ID: {row['Transaction_ID']} | Team: {row['Associated_Team']} | Revenue: £{row['Gross_Revenue']:,.2f}")


if __name__ == "__main__":
    # Ensure source CSV file matrix is ready
    if not os.path.exists(DATA_FILE):
        generate_mock_dataset()

    # Pipeline Execution
    cleaned_dataframe = load_and_clean_data(DATA_FILE)
    answer_business_questions(cleaned_dataframe)