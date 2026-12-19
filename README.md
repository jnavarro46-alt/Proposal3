# Car Rental Availability & Fleet Planning Dashboard

Capstone 1 project: **Rental Duration Prediction and Vehicle Utilization Profiling Using Random Forest
Regression and K-Means Clustering** for local car rental businesses of Trento, Agusan del Sur.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Demo mode vs real data
- With no upload, the app uses **synthetic (made-up) demo data** and shows a warning banner. Do not report
  demo results as findings.
- To use real records, upload your bookings CSV (and optionally a maintenance CSV) in the sidebar.
- `sample_data/` holds the same synthetic format so you can test the upload.

## Bookings CSV columns (all required)
`booking_id, vehicle_id, vehicle_type, vehicle_age_band, seats, transmission, customer_type, rental_purpose,
with_driver, booking_date, pickup_date, booked_days, daily_rate, actual_return_date, rental_duration_days,
total_amount, booking_status`

- Optional: `business` (used for the Business filter).
- Dates as `YYYY-MM-DD`. `with_driver` = Yes/No. `booking_status` = Completed/Cancelled.
- `rental_duration_days` = actual_return_date minus pickup_date. Cancelled rows may leave it empty.
- Vehicles by code (V01...). Do not include customer names, contact numbers, addresses, license numbers or
  plate numbers (Data Privacy Act of 2012, RA 10173).

## Maintenance CSV columns (optional)
`vehicle_id, start_date, maintenance_days`

## Dashboard modules
1. Exploration: overview, statistics, trends, duration distribution, missing-value check
2. Mining: Random Forest vs Linear Regression vs baselines (MAE, RMSE, R2, 5-fold CV), permutation importance,
   elbow and silhouette for K-Means, cluster profiles, optional cross-validated tuning
3. Visualization: filters, utilization charts, clusters, availability calendar, vehicle drill-down
4. Insights: plain-language explanations
5. Decision Support: booking estimator (expected and latest likely return), recommendations, maintenance windows
6. Reports: CSV and PDF downloads

## Notes
- The Random Forest is "useful" only if it beats the baselines on MAE and RMSE. The Mining tab says whether it does.
- Predictions for rare combinations (few similar bookings) are unreliable.
- Clustering uses vehicle-month rows to get more observations from a small fleet. Review clusters with the owners.

## Deploy (GitHub + Streamlit Community Cloud)
1. Create a GitHub repository and push this folder (the `.gitignore` keeps real data out).
2. Go to https://share.streamlit.io, sign in with GitHub, choose New app.
3. Select the repository, branch `main`, and main file `app.py`, then Deploy.
