import numpy as np
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import mode

class ManualRandomForest:
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []
        np.random.seed(self.random_state)

    def bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X.iloc[indices], y.iloc[indices]

    def fit(self, X, y):
        self.trees = []
        for i in range(self.n_estimators):
            X_samp, y_samp = self.bootstrap_sample(X, y)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                random_state=self.random_state
            )
            tree.fit(X_samp, y_samp)
            self.trees.append(tree)

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.trees])
        y_pred, _ = mode(preds, axis=0)
        return y_pred.flatten()

    def predict_proba(self, X):
        probs = np.mean([tree.predict_proba(X) for tree in self.trees], axis=0)
        return probs