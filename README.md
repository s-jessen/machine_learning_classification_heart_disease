## Machine learning algorithms to predict heart disease (Neural Networks and Decision Trees)

TThis repository contains code for two types of machine learning models: **Decision Trees** and **Neural Networks**. Both are applied to the Cleveland dataset from the [UCI Heart Disease Database](https://archive.ics.uci.edu/dataset/45/heart+disease).

The dataset includes 303 observations and 13 clinical features. The target variable (on a scale from 0 to 4) indicates the presence of heart disease. For simplicity, this analysis frames the task as a **binary classification problem**: heart disease (any level) vs. no heart disease.

A brief overview of the dataset is shown below:

![Data Overview](screenshots/data_overview.png)

## 🔍 Model Overview

Each model includes hyperparameter tuning to optimize classification performance.

- **Decision Trees**: A cost-complexity pruning parameter (`ccp_alpha`) is optimized, and the analysis is extended to a **Random Forest** ensemble.

- **Neural Networks**: Architectures vary from a simple network with 1 hidden layer (8 nodes) to a more complex network with 3 hidden layers (32–32–16 nodes).

![Simple neural network](screenshots/nn_simple_model.png) ![Complex neural network](screenshots/nn_complex_model.png)

> Note: The number of input features in the above schematics differs from the original dataset due to **one-hot encoding** of categorical variables.

> Note that parts of the decision tree code are adapted from the StatQuest by Josh Starmer: https://www.youtube.com/watch?v=q90UDEgYqeI&t=1302s

## ⚙️ Project Setup
To run this project locally:

### 1. Clone the repository
```bash
git clone https://github.com:s-jessen/machine_learning_classification_heart_disease.git
```

### 2. Create and activate a virtual environment

```bash
#Create virtual environment
python -m venv .venvw

#Activate virtual environment (Linux/MacOS)
source .venv/bin/activate

#Activate virtual environment (Windows)
#.venv\Scripts\activate.bat

#Install pip-tools (used to manage reproducible environments)
pip install pip-tools

#Install all repository packages and dependencies in correct versions
pip-sync
```
💡 This project uses Python 3.11. Make sure you're using a compatible version for best results.
  
## 📁 Project Folder Structure

This project follows a reproducible research structure. Below is an overview of the folder layout:

```
├── figures                         #Folder to store figures
├── notebook_decision_tree.ipynb    #Decision tree and random forest code
├── notebook_neural_network.ipynb   #Neural network code
├── processed.cleveland.data        #Dataset
├── README.md                       #This file
├── requirements.in                 #File to track used packages and their versions
└── requirements.txt                #Packages (incl. dependencies + versions). Used by pip-sync
```

The project contains code to reproduce the following plots:

# Decision Tree plots
![Decision Tree](screenshots/decision_tree_final_pruned.svg)
![Confusion Matrix](screenshots/decision_tree_final_confusion_matrix_pruned.svg)
![Feature importance](screenshots/random_forest_feature_importance.svg)

# Neural Network plots
![Neural Network, loss and accuracy](screenshots/neural_network_model_comparison.svg)
![Neural Network, model comparison](screenshots/neural_network_model_comparison_accuracy.svg)


