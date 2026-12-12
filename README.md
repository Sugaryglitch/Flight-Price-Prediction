# Flight Price Prediction

An end-to-end machine learning project that predicts flight ticket prices using airline, route, schedule, and travel-related information. It demonstrates the complete machine learning workflow, including data preprocessing, exploratory data analysis (EDA), feature engineering, model comparison, hyperparameter tuning, and model interpretability using Feature Importance and SHAP. The trained model is also available as an interactive web app.

**Live demo:** https://flight-price-prediction-sugaryglitch.streamlit.app

[![Flight Price Predictor app](images/app_screenshot.png)](https://flight-price-prediction-sugaryglitch.streamlit.app)

---
## Project Overview

The objective of this project is to build a regression model capable of predicting flight ticket prices from historical flight information.

Three regression models were trained and compared using two different preprocessing strategies. After hyperparameter tuning and evaluation, the tuned Random Forest model achieved the best predictive performance with an R² score of approximately **0.737**.

---
## Web App

The Streamlit app lets you enter flight details and get an estimated price from the saved model.

- **Inputs:** route, airline, stops, additional info, month, day of week, departure and arrival time, and duration.
- **How it works:** the app converts your inputs into exactly the 12 features the model was trained on (using the same duration and time logic as the notebook), then passes them to the saved scikit-learn Pipeline. Nothing is retrained when the app runs.
- **Testing:** the duration and time parsing is checked against the notebook's original helper functions on every row of the dataset, and the app checks at startup that its dropdown options match the categories the model learned. Run the tests with `python -m tests.test_features`.

### Known limitations

- **Month range:** the training data only covers March to June. Other months are selectable, but the model has never seen them, so those estimates are less reliable.
- **Rare airline categories:** Jet Airways Business, Multiple carriers Premium economy, and Vistara Premium economy have very little training data.
- **Merged categories:** `New Delhi` was merged into `Delhi` and `No Info` into `No info` during preprocessing, so the app offers "Delhi (incl. New Delhi)". The app only offers values the model learned.
- **Noisy time fields:** about half of the dataset's rows (48.8%) have a departure time, arrival time, and duration that do not agree with each other (more than 10 minutes apart). These rows were kept rather than discarded, and the model treats the three fields as separate inputs.
- **Estimate only:** the R² of about 0.737 comes from held-out data in the original project. It does not guarantee accuracy for any individual flight.

---
## Dataset

The dataset contains historical flight booking information, including:

- Airline
- Source
- Destination
- Route
- Total Stops
- Departure Time
- Arrival Time
- Duration
- Additional Information
- Booking Date (Day and Month)
- Ticket Price (Target Variable)

Two preprocessing strategies were evaluated:

- **Dataset P:** Removed the **Day** feature while retaining all observations.
- **Dataset Q:** Retained the **Day** feature by removing observations with missing values.

---
## Workflow

### 1. Data Cleaning
- Handled missing values
- Removed duplicates
- Processed date and time features

### 2. Exploratory Data Analysis (EDA)
- Analyzed feature distributions
- Visualized relationships between features and ticket prices
- Compared preprocessing strategies

### 3. Feature Engineering
- Extracted departure and arrival hours/minutes
- Converted flight duration into minutes
- Recovered missing **Total Stops** values using information from the **Route** feature

### 4. Data Preprocessing
- Built preprocessing pipelines using **Pipeline** and **ColumnTransformer**
- Applied One-Hot Encoding to categorical features
- Evaluated two preprocessing strategies for handling missing **Day** values

### 5. Model Training
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### 6. Hyperparameter Tuning
- GridSearchCV
- Decision Tree
- Random Forest

### 7. Model Interpretation
- Feature Importance
- SHAP

---
## Model Performance

Three regression models were trained and evaluated using two different preprocessing strategies.

| Model | Dataset P (R²) | Dataset Q (R²) |
|--------|---------------:|---------------:|
| Linear Regression | 0.599 | 0.599 |
| Decision Tree (Tuned) | 0.637 | 0.636 |
| Random Forest | 0.730 | 0.725 |
| Random Forest (Tuned) | **0.737** | **0.732** |

The tuned Random Forest model trained on **Dataset P** achieved the highest predictive performance and was selected as the final model.

---
## Model Interpretation & Visualizations

### Feature Importance

![Feature Importance](images/feature_importance.png)

### SHAP Summary Plot

![SHAP Summary](images/shap_summary.png)

### Actual vs Predicted Prices

![Actual vs Predicted](images/actual_vs_predicted.png)

### Residual Plot

![Residual Plot](images/residual_plot.png)

---
## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Joblib
- Streamlit

---
## Repository Structure

```
Flight-Price-Prediction/
|
|-- app.py                          # Streamlit web app (UI)
|-- app_core/
|   |-- features.py                 # Feature engineering and input validation
|   `-- predictor.py                # Loads the saved model and predicts
|-- tests/
|   `-- test_features.py            # Tests for the feature engineering
|-- .streamlit/
|   `-- config.toml                 # App theme
|
|-- data/
|   `-- flight_price.csv
|-- images/
|   |-- feature_importance.png
|   |-- shap_summary.png
|   |-- actual_vs_predicted.png
|   `-- residual_plot.png
|
|-- Flight_Price_Prediction.ipynb   # Training and analysis notebook
|-- flight_price_model.pkl          # Saved model (scikit-learn Pipeline)
|-- feature_importance.csv
|-- requirements.txt                # Dependencies for the web app
|-- requirements-notebook.txt       # Dependencies for the notebook
`-- README.md
```

---
## Run the Web App Locally

The saved model was trained with **scikit-learn 1.6.1**, and the pinned versions in `requirements.txt` were tested with Python 3.12.

```bash
git clone https://github.com/Sugaryglitch/Flight-Price-Prediction.git
cd Flight-Price-Prediction
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---
## Run the Notebook

```bash
python -m pip install -r requirements-notebook.txt
```

Then open `Flight_Price_Prediction.ipynb` and run all cells. The saved model requires scikit-learn 1.6.1; other versions may fail to load it.

---
## Future Improvements

- Investigate the inconsistent departure, arrival, and duration fields (about half of the rows) and test whether dropping or recomputing one of them improves cross-validated R².
- Show a typical error range alongside each estimate.
- Collect data for months outside March to June.
- Experiment with advanced ensemble models such as XGBoost and LightGBM.
- Incorporate richer flight and booking information to improve predictive performance.
- Explore additional feature engineering techniques to further enhance model accuracy.

---
## Author

**Chinmayee Khuntia**