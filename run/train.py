import sys

from supervis import LogisticRegression

from data import data_reg


model = LogisticRegression()


"""
Script to train and evaluate classification models.
This file will handle data loading, model training, and saving results.
"""

def train_model(data, model_type,_epochs,dec):
    print(f"Training model of type: {model_type}")
    for epochs in range(_epochs):
        sum_error = 0
        for n in train:
            classify = model.sigmoid(n)
            y_hat = model.predict_proba(classify)
            loss = model.binary_cross_entropy()
            
            


        
    return "

if __name__ == "__main__":
    # Example usage
    # data = load_data()
    # trained = train_model(data, "LogisticRegression")
    pass
