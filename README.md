# Indoor-Air-Quality-Monitoring-system

## Overview
This project focuses on **Indoor Air Quality Monitoring and Hazard Classification** using Machine Learning techniques.  
The system analyzes environmental sensor parameters such as gas concentrations, temperature, humidity, and particulate matter to classify indoor air quality hazard levels.

The model is trained using:
- Random Forest Classifier
- HistGradientBoosting Classifier

This project can be used in:
- Smart homes
- Offices
- Industrial environments
- Laboratories
- IoT-based indoor monitoring systems

---

# Features

- Indoor air quality hazard prediction
- Environmental parameter analysis
- Data preprocessing and label encoding
- Train-test split evaluation
- Hyperparameter tuning using RandomizedSearchCV
- Confusion matrix and classification report generation
- Feature importance visualization
- Decision tree visualization
- Model saving using Pickle

---

# Dataset Features Used

| Feature Name | Description |
|---|---|
| CO2_ppm | Carbon Dioxide concentration |
| CO_ppm | Carbon Monoxide concentration |
| SO2_ppb | Sulfur Dioxide concentration |
| NO2_ppb | Nitrogen Dioxide concentration |
| CH4_ppm | Methane concentration |
| Temperature_C | Temperature in Celsius |
| Humidity_pct | Relative Humidity |
| PM2_5_ugm3 | PM2.5 particulate concentration |

---

# Hazard Classes

The model predicts indoor air quality levels such as:

- Good
- Moderate
- Poor
- Hazardous

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pickle
- Jupyter Notebook

---

# Machine Learning Workflow

1. Data Loading
2. Data Cleaning
3. Feature Selection
4. Label Encoding
5. Train-Test Split
6. Feature Scaling
7. Model Training
8. Hyperparameter Tuning
9. Model Evaluation
10. Visualization
11. Model Saving

---

# Model Training

## Random Forest Classifier
Used for:
- Hazard classification
- Feature importance analysis
- Decision tree visualization

## HistGradientBoosting Classifier
Used for:
- Faster gradient boosting
- Improved prediction performance

---

# Evaluation Metrics

The project evaluates model performance using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

# Project Structure

```bash
├── Dataset/
├── README.md
├── models/
├── outputs/
```

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/your-username/Indoor-Air-Quality-Monitoring-system.git
```

## Move into the Project Folder

```bash
cd Indoor-Air-Quality-Monitoring-system
```

## Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

---

# Run the Project

Open Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```bash
Final_train_with_test.ipynb
```

Run all notebook cells sequentially.

---

# Output

The project generates:

- Classification reports
- Confusion matrices
- Accuracy metrics
- Feature importance plots
- Decision tree diagrams

---

# Decision Tree Visualization

The repository includes Random Forest decision tree visualization for understanding:

- Feature split conditions
- Classification flow
- Model decision-making process

---

# Future Improvements

- Real-time sensor integration
- IoT dashboard implementation
- Live indoor monitoring
- Raspberry Pi deployment
- Edge AI implementation
- Mobile application integration

---

# Applications

- Smart Homes
- Indoor Pollution Monitoring
- Industrial Safety Systems
- Office Air Quality Monitoring
- Environmental Monitoring Systems

---
