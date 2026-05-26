import numpy as np
from sklearn.metrics import classification_report, cohen_kappa_score

def evaluate():
    print("Running sleep classification metrics...")
    y_true = np.random.randint(0, 5, 100)
    y_pred = np.random.randint(0, 5, 100)
    
    stages = ['W', 'N1', 'N2', 'N3', 'REM']
    print(classification_report(y_true, y_pred, target_names=stages))
    
    kappa = cohen_kappa_score(y_true, y_pred)
    print(f"Sleep staging Cohen's Kappa score: {kappa:.3f}")

if __name__ == "__main__":
    evaluate()