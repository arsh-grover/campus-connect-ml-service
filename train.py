"""Train two model versions and save each one with a meta.json record."""
import json
from datetime import datetime, timezone
from pathlib import Path


import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from data import FEATURES, make_data


MODELS_DIR = Path(__file__).parent / 'models'


# Every version is judged on the SAME held-out test set (never used for training),
# so the metrics of v1 and v2 can be compared fairly.
X_TEST, Y_TEST = make_data(5000, seed=12345)




def build_baseline(X, probs):
    """Remember what the training inputs looked like (used later for drift checks)."""
    features = {}
    for i, name in enumerate(FEATURES):
        col = X[:, i]
        edges = np.unique(np.quantile(col, [0.2, 0.4, 0.6, 0.8]))
        bins = np.searchsorted(edges, col, side='left')
        counts = np.bincount(bins, minlength=len(edges) + 1)
        features[name] = {
            'mean': round(float(col.mean()), 4),
            'std': round(float(col.std()), 4),
            'edges': [float(e) for e in edges],
            'expected': [round(float(c) / len(col), 6) for c in counts],
        }
    return {'features': features, 'mean_probability': round(float(probs.mean()), 4)}




def train_and_save(version, algorithm, model, n_rows, seed):
    X_train, y_train = make_data(n_rows, seed=seed)
    model.fit(X_train, y_train)


    test_probs = model.predict_proba(X_TEST)[:, 1]
    train_probs = model.predict_proba(X_train)[:, 1]
    meta = {
        'version': version,
        'algorithm': algorithm,
        'features': FEATURES,
        'metrics': {
            'accuracy': round(float(accuracy_score(Y_TEST, test_probs >= 0.5)), 4),
            'roc_auc': round(float(roc_auc_score(Y_TEST, test_probs)), 4),
        },
        'trained_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'n_train': int(len(X_train)),
        'sklearn_version': sklearn.__version__,
        'baseline': build_baseline(X_train, train_probs),
    }


    folder = MODELS_DIR / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / 'model.joblib')
    (folder / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(f"{version}: {algorithm:<20} accuracy={meta['metrics']['accuracy']}  "
          f"roc_auc={meta['metrics']['roc_auc']}  saved to {folder}")




if __name__ == '__main__':
    train_and_save(
        'v1', 'logistic_regression',
        make_pipeline(StandardScaler(), LogisticRegression()),
        n_rows=2000, seed=1,
    )
    train_and_save(
        'v2', 'random_forest',
        RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=0),
        n_rows=5000, seed=2,
    )
