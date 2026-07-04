# Car Price Prediction

**CodeAlpha Data Science Internship — Task 3**

A regression model that predicts used car selling prices based on features such as present price, age, mileage, fuel type, transmission type, and brand.

## Dataset

301 used car listings with the following features: Car_Name, Year, Selling_Price, Present_Price, Driven_kms, Fuel_Type, Selling_type, Transmission, Owner.

During data cleaning, 101 rows were identified as mislabeled motorcycles/scooters (e.g. Bajaj, Royal Enfield, Hero, Yamaha, TVS, KTM, and several Honda/Suzuki/Mahindra two-wheeler models) and removed, leaving 200 genuine car records.

## Workflow

1. **Data Exploration & Cleaning** — checked for missing values/duplicates (none found), identified and removed non-car vehicle listings, verified outliers.
2. **Feature Engineering** — created `Car_Age` from `Year`; extracted `Brand` from `Car_Name` and grouped rare brands into an "Other" category; one-hot encoded categorical features.
3. **Model Training** — trained and compared Linear Regression and Random Forest Regressor.
4. **Model Evaluation** — compared R², MAE, and RMSE on a held-out test set.
5. **Additional Analysis** — retrained without `Present_Price` to isolate the predictive contribution of brand, age, and other features.

## Results

| Metric | Linear Regression | Random Forest |
|--------|-------------------|----------------|
| R²     | 0.9229             | **0.9565**      |
| MAE    | 1.0303             | **0.7065**      |
| RMSE   | 1.3682             | **1.0269**      |

**Final model: Random Forest Regressor**

Feature importance showed `Present_Price` (0.80) and `Car_Age` (0.13) as dominant predictors. When `Present_Price` was excluded, R² dropped to 0.4974, confirming it captures most of the pricing signal — with `Car_Age` and high-value brand indicators (e.g. Fortuner) becoming the strongest remaining predictors.

## Tools Used

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Files

- `car_price_prediction.ipynb` — full analysis notebook
- `car_data.csv` — dataset
- `car_price_model.pkl` — saved trained model
