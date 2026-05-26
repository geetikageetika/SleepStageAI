import numpy as np
from sklearn.svm import SVC

class SleepPSDClassifier:
    """
    Classical PSD feature extraction & classification pipeline.
    Implements Dr. Geetika Srivastava's published approach (Sleep Science, 2016).
    """
    def __init__(self):
        self.classifier = SVC(C=1.0, kernel='rbf', probability=True, random_state=42)

    def fit(self, X_features, y):
        self.classifier.fit(X_features, y)
        print("Sleep PSD classifier successfully fitted.")

    def predict(self, X_features):
        return self.classifier.predict(X_features)

    def predict_proba(self, X_features):
        return self.classifier.predict_proba(X_features)