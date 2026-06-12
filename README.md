#Predictive Analytics Using Historical Data

##Project Overview

This project focuses on building a predictive analytics model using Walmart historical sales data. The objective is to analyze past sales trends, identify key business insights, and forecast future sales using Machine Learning techniques.

The project includes data preprocessing, exploratory data analysis (EDA), feature engineering, predictive modeling, and performance evaluation.


##Objectives

- Analyze historical Walmart sales data
- Identify seasonal and holiday sales patterns
- Compare sales performance across stores
- Build predictive models for weekly sales forecasting
- Evaluate model performance using industry-standard metrics



##Dataset

The project uses the Walmart Sales Forecasting dataset containing:

- Store Information
- Weekly Sales
- Holiday Information
- Temperature
- Fuel Price
- CPI
- Unemployment Rate
- Promotional Markdown Data



##Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

##Project Workflow

###1. Data Collection

Loaded the following datasets:

- train.csv
- stores.csv
- features.csv

###2. Data Preprocessing

- Merged multiple datasets
- Handled missing values
- Converted date columns to datetime format
- Created new date-based features

###3. Exploratory Data Analysis (EDA)

Performed detailed analysis including:

- Weekly Sales Trend Analysis
- Holiday vs Non-Holiday Sales Comparison
- Top 10 Performing Stores Analysis
- Seasonal Sales Pattern Identification

###4. Feature Engineering

Created additional features:

- Year
- Month
- Week Number

###5. Predictive Modeling

Implemented two machine learning models:

Linear Regression

Used as a baseline model.

Results:

- MAE: 15,111
- RMSE: 22,461
- R² Score: 0.03

Random Forest Regressor

Used to improve forecasting accuracy.

Results:

- MAE: 1,557
- RMSE: 4,297
- R² Score: 0.965



##Key Findings

- Holiday weeks generated higher average sales compared to non-holiday weeks.
- Significant sales spikes were observed during festive seasons.
- Certain stores consistently outperformed others in total sales.
- Random Forest significantly outperformed Linear Regression in forecasting accuracy.
- Historical sales patterns can effectively predict future business performance.


##Visualizations

The project includes:

- Sales Trend Analysis
- Holiday vs Non-Holiday Sales Comparison
- Top 10 Stores by Sales
- Actual vs Predicted Sales (Random Forest)

All visualizations are available in the Images folder.



##Project Structure

Predictive-Analytics-Using-Historical-Data/
│
├── images/
│   ├── sales_trend.png
│   ├── holiday_vs_nonholiday.png
│   ├── top10_stores.png
│   └── actual_vs_predicted_rf.png
│
├── train.csv
├── stores.csv
├── features.csv
├── test.csv
├── main.py
├── requirements.txt
└── README.md



##Results

Model| MAE| RMSE| R² Score
Linear Regression| 15,111| 22,461| 0.03
Random Forest Regressor| 1,557| 4,297| 0.965



##Future Improvements

- Implement XGBoost and LightGBM models
- Build an interactive Streamlit dashboard
- Deploy the forecasting model on the cloud
- Integrate real-time sales prediction capabilities



##Author

Piyush Royal

Data Analytics | Machine Learning | Predictive Modeling
