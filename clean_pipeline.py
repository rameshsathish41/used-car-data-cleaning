import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REF_YEAR = 2026


def clean_listings(df, test_size=0.2, seed=42):
    """Repeat every cleaning step. Returns (clean_df, log_df)."""
    d = df.copy()
    log = []

    def add(step, before, reason):
        log.append({"Step": step, "Rows before": before, "Rows after": len(d), "Reason": reason})

    # 1. Exact duplicates
    n = len(d)
    d = d.drop_duplicates()
    add("Drop exact duplicates", n, "Identical rows add no information")

    # 2. Labels
    n = len(d)
    for c in ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type"]:
        d[c] = d[c].str.strip()
    d["fuel"] = d["fuel"].str.lower().map(
        {"petrol": "Petrol", "diesel": "Diesel", "cng": "CNG", "electric": "Electric"})
    d["transmission"] = d["transmission"].replace({"M": "Manual", "A": "Automatic"})
    d["city"] = d["city"].str.title().replace({"Bangalore": "Bengaluru", "New Delhi": "Delhi"})
    add("Standardise labels", n, "Case, spaces, short forms and old city names merged")

    # 3. Same car under a new id
    n = len(d)
    d = d.drop_duplicates(subset=[c for c in d.columns if c != "listing_id"])
    add("Drop re-listed cars", n, "All details same, only listing_id differs")

    # 4. Data types
    n = len(d)
    for c in ["year", "km_driven"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["engine_cc", "mileage_kmpl", "price_lakh"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    add("Fix data types", n, "Numeric columns forced to numbers")

    # 5. Impossible price (target)
    n = len(d)
    d = d[d["price_lakh"].between(0.1, 100)]
    add("Drop impossible prices", n, "Price below 0.1 or above 100 lakh is an entry error; target is never filled")

    # 6. Impossible km
    n = len(d)
    d["km_driven"] = d["km_driven"].where(d["km_driven"].between(100, 500000))
    add("Mark impossible km as missing", n, "Below 100 or above 5,00,000 km is not believable for these used cars")

    # Split BEFORE learning any fill value, cap or scale
    train_idx, _ = train_test_split(d.index, test_size=test_size, random_state=seed)
    d["split"] = np.where(d.index.isin(train_idx), "train", "test")
    add("Train/test split (80/20)", len(d), "All values below are learned from train rows only")
    tr = lambda: d[d["split"] == "train"]

    # 7. Missing values
    n = len(d)
    d["owners"] = d["owners"].fillna(tr()["owners"].mode()[0])
    ev = d["fuel"] == "Electric"
    d.loc[ev, ["engine_cc", "mileage_kmpl"]] = 0
    for col, keys in [("km_driven", ["year"]),
                      ("engine_cc", ["make", "body_type"]),
                      ("mileage_kmpl", ["fuel", "body_type"])]:
        med = tr().groupby(keys)[col].median().rename("med")
        fill = d[keys].join(med, on=keys)["med"]
        d[col] = d[col].fillna(fill).fillna(tr()[col].median())
    add("Fill missing values", n, "owners: train mode. km, engine, mileage: group median. Electric: engine and mileage 0")

    # 8. Outliers
    n = len(d)
    q1, q3 = tr()["km_driven"].quantile([0.25, 0.75])
    d["km_driven"] = d["km_driven"].clip(upper=q3 + 1.5 * (q3 - q1))
    add("Cap km outliers (IQR)", n, "Capped, not dropped, to keep the rows")

    # 9. New features (price is not used, to avoid leakage)
    n = len(d)
    d["car_age"] = REF_YEAR - d["year"]
    d["age_group"] = pd.cut(d["car_age"], [0, 5, 10, 100], labels=["New", "Mid", "Old"])
    d["km_per_year"] = d["km_driven"] / d["car_age"]
    d["cc_per_kmpl"] = d["engine_cc"] / d["mileage_kmpl"].replace(0, np.nan)
    d["cc_per_kmpl"] = d["cc_per_kmpl"].fillna(0)
    d["is_first_owner"] = (d["owners"] == "1st").astype(int)
    d["is_metro"] = d["city"].isin(
        ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Hyderabad", "Kolkata"]).astype(int)
    add("Create 6 features", n, "car_age, age_group, km_per_year, cc_per_kmpl, is_first_owner, is_metro")

    # 10. Encoding
    n = len(d)
    d["owners"] = d["owners"].map({"1st": 1, "2nd": 2, "3rd or more": 3})
    d["age_group"] = d["age_group"].map({"New": 0, "Mid": 1, "Old": 2}).astype(int)
    d = pd.get_dummies(d, columns=["make", "body_type", "fuel", "transmission", "city", "seller_type"], dtype=int)
    add("Encode categories", n, "Ordinal: owners, age_group. One-hot: the rest")

    # 11. Scaling
    n = len(d)
    num = ["year", "km_driven", "engine_cc", "mileage_kmpl", "car_age", "km_per_year", "cc_per_kmpl"]
    d[num] = (d[num] - tr()[num].mean()) / tr()[num].std(ddof=0)
    add("Standard scaling", n, "Train mean and std; price (target) not scaled")

    return d.reset_index(drop=True), pd.DataFrame(log)


if __name__ == "__main__":
    clean, log = clean_listings(pd.read_csv("used_car_listings.csv"))
    clean.to_csv("cleaned_used_cars.csv", index=False)
    print(log.to_string(index=False))
