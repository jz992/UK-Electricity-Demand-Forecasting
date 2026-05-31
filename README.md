# UK Electricity Demand Forecasting using Machine Learning and Deep Learning

This project forecasts UK electricity demand using historic grid demand data from the National Energy System Operator (NESO). It compares classical machine learning and deep learning models, then produces genuine unseen future forecasts for the next 24 hours and next 7 days.

## Why This Project Matters

Short-term electricity demand forecasting is central to power system operation. Grid operators and energy companies use forecasts to support generation scheduling, balancing, reserve planning, renewable integration and demand-side management.

## Dataset

Dataset: NESO Historic Demand Data

Source: https://www.neso.energy/data-portal/historic-demand-data

Target variable: `ND`, National Demand in MW.

Download the CSV file, rename it to `uk_demand.csv`, and place it in:

```text
data/uk_demand.csv
```

## Models Implemented

1. Persistence Baseline
2. Random Forest
3. XGBoost
4. LSTM
5. CNN
6. CNN-LSTM

## Forecasting Approach

The project contains two forecasting workflows.

First, it evaluates one-step-ahead predictions on a chronological test split. This checks how well each model predicts demand values that occur after the training period.

Second, it creates actual future forecasts beyond the final timestamp in the dataset. The future forecast is recursive: the model predicts the next half-hour demand, adds that prediction to the demand history, then uses the updated history to predict the following half-hour. This repeats for 48 steps for the next 24 hours and 336 steps for the next 7 days.

## Visual Results

The repository is designed to show results as plots, not just CSV files. The figures below were generated from the NESO Historic Demand Data 2023 CSV using the fast classical ML run. After rerunning the pipeline with another NESO file, updated figures are saved in `reports/figures/` and can be committed to refresh this section.

### Model Comparison

![Model comparison by RMSE](reports/figures/model_comparison.png)

### Actual vs Predicted Demand

![Random Forest actual vs predicted demand](reports/figures/random_forest_actual_vs_predicted.png)

![XGBoost actual vs predicted demand](reports/figures/xgboost_actual_vs_predicted.png)

### Future Demand Forecasts

![Next 24 hours electricity demand forecast](reports/figures/next_24_hours_forecast.png)

![Next 7 days electricity demand forecast](reports/figures/next_7_days_forecast.png)

## Project Structure

```text
UK-Electricity-Demand-Forecasting/
|-- README.md
|-- requirements.txt
|-- main.py
|-- data/
|   |-- README.md
|-- src/
|   |-- config.py
|   |-- data_preprocessing.py
|   |-- evaluation.py
|   |-- feature_engineering.py
|   |-- forecasting.py
|   |-- models.py
|   |-- plotting.py
|-- tests/
|   |-- test_feature_engineering.py
|   |-- test_forecasting.py
|-- reports/
|   |-- figures/
|-- models/
|-- results/
```

## Methodology

### 1. Data Preprocessing

- Normalizes column names
- Parses `settlement_date`
- Combines `settlement_date` and `settlement_period` into a half-hourly datetime index
- Removes missing or duplicate demand observations

### 2. Feature Engineering

Classical machine learning models use:

- Cyclical hour features
- Cyclical day-of-week features
- Cyclical month features
- Weekend indicator
- Previous half-hour demand
- Previous hour demand
- Previous day demand
- Previous week demand
- Rolling daily mean and standard deviation
- Rolling weekly mean and standard deviation

Rolling features are shifted by one step so the model only uses information that would have been available at prediction time.

### 3. Deep Learning Sequences

LSTM, CNN and CNN-LSTM models use the previous 48 half-hourly observations to predict the next half-hour demand:

```text
Previous 24 hours of demand -> Next half-hour demand
```

### 4. Evaluation

Models are evaluated with:

- MAE
- RMSE
- R2 score

Visual outputs are saved to:

```text
reports/figures/
```

Supporting CSV outputs are saved to:

```text
results/model_comparison.csv
results/forecast_next_24_hours.csv
results/forecast_next_7_days.csv
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/jz992/UK-Electricity-Demand-Forecasting.git
cd UK-Electricity-Demand-Forecasting
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Windows note: TensorFlow contains deeply nested package files. If installation fails with a long-path error, clone the repository into a short folder such as `C:\ml\UK-Electricity-Demand-Forecasting` or enable Windows long paths, then create the virtual environment again.

Add the dataset:

```text
data/uk_demand.csv
```

Run all models:

```bash
python main.py
```

Run only the faster classical ML models:

```bash
python main.py --skip-deep-learning
```

## Main Visual Outputs

```text
reports/figures/model_comparison.png
reports/figures/random_forest_actual_vs_predicted.png
reports/figures/xgboost_actual_vs_predicted.png
reports/figures/next_24_hours_forecast.png
reports/figures/next_7_days_forecast.png
```

## Example Interview Explanation

This project uses supervised time-series forecasting. For Random Forest and XGBoost, demand is predicted using calendar features, lagged demand values and rolling statistics. For LSTM, CNN and CNN-LSTM, the models learn from sequential windows of the previous 24 hours of demand.

The future forecasting stage is recursive. After the model predicts the next half-hour, that predicted value is appended to the history and used to build features for the following half-hour. This makes it possible to forecast beyond the available dataset for the next 24 hours and next 7 days.

## Skills Demonstrated

- Electrical energy systems
- UK grid demand analysis
- Time-series forecasting
- Machine learning
- Deep learning
- LSTM, CNN and CNN-LSTM architectures
- Feature engineering without target leakage
- Recursive future forecasting
- Model evaluation and comparison
- Professional Python project structure

## Future Improvements

- Add weather temperature data
- Add UK holiday indicators
- Add electricity price data
- Tune hyperparameters with time-series cross-validation
- Add SHAP explanations for XGBoost forecasts
- Build a Streamlit dashboard
