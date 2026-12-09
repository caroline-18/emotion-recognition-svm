"""Use the repository's saved estimator and vectorizer without refitting."""
import numpy as np
import pandas as pd


def analyze(model, vectorizer, texts):
    texts = list(texts)
    if not texts or any(not isinstance(t, str) or not t.strip() or len(t) > 5000 for t in texts):
        raise ValueError('Provide nonempty text, at most 5,000 characters per sample.')
    X = vectorizer.transform(texts)
    labels = model.predict(X)
    classes = np.asarray(model.classes_)
    results = []
    scores = None
    kind = None
    if callable(getattr(model, 'predict_proba', None)):
        try:
            candidate = np.asarray(model.predict_proba(X))
            if candidate.shape == (len(texts), len(classes)):
                scores, kind = candidate, 'Model probability estimate'
        except (AttributeError, NotImplementedError):
            pass
    if scores is None and callable(getattr(model, 'decision_function', None)):
        d = np.asarray(model.decision_function(X))
        if len(classes) == 2 and d.ndim == 1:
            scores, kind = np.column_stack([-d, d]), 'Decision score (not probability)'
        elif d.shape == (len(texts), len(classes)) and getattr(model, 'decision_function_shape', 'ovr') != 'ovo':
            scores, kind = d, 'Decision score (not probability)'
    names = vectorizer.get_feature_names_out() if hasattr(vectorizer,'get_feature_names_out') else None
    for i, text in enumerate(texts):
        row = X[i]
        if hasattr(row, 'tocsr'):
            row = row.tocsr()
            idx, vals = row.indices, row.data
        else:
            raw = np.asarray(row).ravel(); idx = np.flatnonzero(raw); vals = raw[idx]
        order = np.argsort(vals)[::-1][:20]
        features = pd.DataFrame({'Feature': [str(names[idx[j]]) if names is not None else str(idx[j]) for j in order], 'TF-IDF weight': vals[order]})
        table = None if scores is None else pd.DataFrame({'Class': classes.astype(str), 'Score': scores[i]}).sort_values('Score', ascending=False)
        results.append({'text':text, 'label':str(labels[i]), 'matched':int(len(idx)), 'features':features, 'scores':table, 'score_type':kind})
    return results
