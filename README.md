# Used Car Listings: Data Cleaning and Feature Engineering

Data: `used_car_listings.csv`, synthetic practice data from VirtualWorks.

## Files
- `cleaning.ipynb`: notebook with outputs
- `clean_pipeline.py`: `clean_listings(df)` repeats every step
- `cleaned_used_cars.csv`: cleaned data (4174 rows, 48 columns)

## Cleaning log
| Step | Rows before | Rows after | Reason |
|---|---|---|---|
| Drop exact duplicates | 4269 | 4244 | Identical rows add no information |
| Standardise labels | 4244 | 4244 | Case, spaces, short forms and old city names merged |
| Drop re-listed cars | 4244 | 4180 | All details same, only listing_id differs |
| Fix data types | 4180 | 4180 | Numeric columns forced to numbers |
| Drop impossible prices | 4180 | 4174 | Price below 0.1 or above 100 lakh is an entry error; target is never filled |
| Mark impossible km as missing | 4174 | 4174 | Below 100 or above 5,00,000 km is not believable for these used cars |
| Train/test split (80/20) | 4174 | 4174 | All values below are learned from train rows only |
| Fill missing values | 4174 | 4174 | owners: train mode. km, engine, mileage: group median. Electric: engine and mileage 0 |
| Cap km outliers (IQR) | 4174 | 4174 | Capped, not dropped, to keep the rows |
| Create 6 features | 4174 | 4174 | car_age, age_group, km_per_year, cc_per_kmpl, is_first_owner, is_metro |
| Encode categories | 4174 | 4174 | Ordinal: owners, age_group. One-hot: the rest |
| Standard scaling | 4174 | 4174 | Train mean and std; price (target) not scaled |

## Note
The data is split 80/20 (`split` column). Fill values, outlier cap and scaling are learned from train rows only.
