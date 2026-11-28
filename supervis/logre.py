import numpy as np
class LogisticRegression:

    def __init__(self):
        self.weight = None
        self.bias = None

    def init_params(self, n_features):
        self.weight = np.zeros(n_features)
        self.bias = 0.0

    def predict_proba(self, x):
        linear_model = np.dot(x, self.weight) + self.bias
        return self.sigmoid(linear_model)

    def gradients(self, x, y):
        n_samples = x.shape[0]
        y_predict = self.predict_proba(x)
        error = y_predict - y
        dw = np.dot(x.T, error) / n_samples
        db = np.mean(error)
        return dw, db

    def predict(self, x, threshold: float = 0.5):
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("Threshold has to be between 0.0 and 1.0")
        y_predict = self.predict_proba(x)
        decision_boundary = [1 if i > threshold else 0 for i in y_predict]
        return np.array(decision_boundary)

    def sigmoid(self,z):
        return 1/(1+np.exp(-z))

    @staticmethod
    def binary_cross_entropy(y_true, y_pred, epsilon=1e-15):
        # Clip predictions to avoid log(0) errors
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        # Compute binary cross-entropy
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) *
                        np.log(1 - y_pred))
        return loss
