"""
Train logistic regression on the breast cancer data.
Run from the repo root:  python -m run.train
"""

from supervis.logre import LogisticRegression
from data.data_reg import X_train_scaled, realy_train, X_val_scaled, realy_val, X_test_scaled, realy_test


def train_model(model, x_train, y_train, x_val, y_val, epochs=20, lr=0.01):
    model.init_params(x_train.shape[1])

    for epoch in range(epochs):
        for x, y in zip(x_train, y_train):
            y_hat = model.predict_proba(x)
            error = y_hat - y
            model.weight -= lr * error * x
            model.bias -= lr * error

        train_loss = model.binary_cross_entropy(y_train, model.predict_proba(x_train))
        val_loss = model.binary_cross_entropy(y_val, model.predict_proba(x_val))
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")

    return model


if __name__ == "__main__":
    model = train_model(LogisticRegression(), X_train_scaled, realy_train, X_val_scaled, realy_val)

    predictions = model.predict(X_test_scaled)

    correct = 0
    for pred, true in zip(predictions, realy_test):
        if pred == true:
            correct += 1

    accuracy = correct / len(realy_test)
    print(f"test accuracy: {accuracy:.4f}")
