# Shopping Purchase Predictor

**Author:** Tayyab Abbas  
**ID:** 38575

## 📋 Overview

This project implements a machine learning model to predict whether online shopping customers will complete a purchase. The model uses a K-Nearest Neighbors (KNN) classifier with k=1 to analyze customer behavior patterns and make predictions based on various features such as page views, session duration, bounce rates, and visitor type.

## 🎯 Objective

The main objective is to build an AI system that can predict customer purchase intent by:

- Loading and preprocessing shopping data from CSV files
- Training a K-Nearest Neighbors classifier on customer behavior data
- Evaluating model performance using sensitivity and specificity metrics
- Achieving accurate predictions to help businesses optimize their marketing strategies

## 🚀 Features

- **Data Processing**: Converts raw CSV data into machine learning-ready format
- **Month Encoding**: Maps month names to numerical indices (0-11)
- **Binary Conversion**: Transforms categorical variables (VisitorType, Weekend, Revenue) to binary
- **KNN Classification**: Uses k=1 nearest neighbor for predictions
- **Performance Metrics**: Calculates sensitivity and specificity for model evaluation

## 📊 Dataset

The dataset (`shopping.csv`) contains 12,331 shopping sessions with the following features:

- Administrative pages visited and duration
- Informational pages visited and duration
- Product-related pages visited and duration
- Bounce rates and exit rates
- Page values and special day indicator
- Month, operating system, browser, region
- Traffic type, visitor type, and weekend indicator
- Revenue (target variable)

## 💻 Implementation

### 1. Load Data Function

Reads the shopping.csv file and converts it into evidence (features) and labels (purchase outcomes).

```python
def load_data(filename):
    # Month mapping
    months = {
        'Jan': 0, 'Feb': 1, 'Mar': 2, 'Apr': 3, 'May': 4, 'June': 5,
        'Jul': 6, 'Aug': 7, 'Sep': 8, 'Oct': 9, 'Nov': 10, 'Dec': 11
    }
    
    evidence = []
    labels = []
    
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Build evidence list for this row
            evidence.append([
                int(row['Administrative']),
                float(row['Administrative_Duration']),
                int(row['Informational']),
                float(row['Informational_Duration']),
                int(row['ProductRelated']),
                float(row['ProductRelated_Duration']),
                float(row['BounceRates']),
                float(row['ExitRates']),
                float(row['PageValues']),
                float(row['SpecialDay']),
                months[row['Month']],
                int(row['OperatingSystems']),
                int(row['Browser']),
                int(row['Region']),
                int(row['TrafficType']),
                1 if row['VisitorType'] == 'Returning_Visitor' else 0,
                1 if row['Weekend'] == 'TRUE' else 0
            ])
            
            # Add label
            labels.append(1 if row['Revenue'] == 'TRUE' else 0)
    
    return (evidence, labels)
```

### 2. Train Model Function

Creates and trains a K-Nearest Neighbors classifier with k=1.

```python
def train_model(evidence, labels):
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence, labels)
    return model
```

### 3. Evaluate Function

Calculates sensitivity (true positive rate) and specificity (true negative rate).

```python
def evaluate(labels, predictions):
    # Count true positives and actual positives
    true_positives = 0
    actual_positives = 0
    
    # Count true negatives and actual negatives
    true_negatives = 0
    actual_negatives = 0
    
    for actual, predicted in zip(labels, predictions):
        if actual == 1:
            actual_positives += 1
            if predicted == 1:
                true_positives += 1
        else:
            actual_negatives += 1
            if predicted == 0:
                true_negatives += 1
    
    # Calculate sensitivity and specificity
    sensitivity = true_positives / actual_positives if actual_positives > 0 else 0
    specificity = true_negatives / actual_negatives if actual_negatives > 0 else 0
    
    return (sensitivity, specificity)
```

## 📈 Results

The model was tested on a dataset with a 40% test split. The following results were obtained:

| Metric | Value |
|--------|-------|
| **Correct Predictions** | 4,096 |
| **Incorrect Predictions** | 836 |
| **True Positive Rate (Sensitivity)** | 41.25% |
| **True Negative Rate (Specificity)** | 90.19% |
| **Overall Accuracy** | ~83% |

## 🔍 Analysis

### Key Observations:

- **High Specificity (90.19%)**: The model is very effective at identifying customers who will NOT make a purchase
- **Moderate Sensitivity (41.25%)**: The model correctly identifies about 41% of customers who will make a purchase
- **Class Imbalance**: The dataset likely contains more non-purchase cases than purchase cases, which is typical for e-commerce data
- **Conservative Predictions**: The model tends to be conservative, reducing false positives at the cost of missing some actual purchases

### Performance Interpretation:

The model achieves an overall accuracy of approximately 83% (4,096 correct predictions out of 4,932 total test cases). This performance is acceptable for applications where avoiding false positives is more important than catching all potential purchases, such as targeted advertising campaigns.

## 🛠️ Installation & Usage

### Prerequisites

```bash
pip install scikit-learn
```

### Running the Program

```bash
python shopping.py shopping.csv
```

### Expected Output

```
Correct: 4096
Incorrect: 836
True Positive Rate: 41.25%
True Negative Rate: 90.19%
```

## 📁 Project Structure

```
shopping/
├── shopping.py           
├── shopping.csv          
├── README.md           
└── Shopping_Predictor_Report_Tayyab_Abbas_38575.docx  


## 🔮 Future Improvements

- Experiment with different k values for KNN
- Try other classification algorithms (Random Forest, Neural Networks, SVM)
- Address class imbalance using SMOTE or weighted classes
- Feature engineering to create more predictive features
- Cross-validation for more robust performance estimates
- Hyperparameter tuning using GridSearchCV

## 📝 Conclusion

The K-Nearest Neighbors classifier successfully predicts online shopping purchase behavior with good overall accuracy. The model excels at identifying non-purchasers (90.19% specificity) but has room for improvement in identifying actual purchasers (41.25% sensitivity). This makes it particularly useful for applications where precision in targeting non-buyers is valuable.

## 📄 License

This project is created for educational purposes.

## 👤 Author

**Tayyab Abbas**  
Student ID: 38575
