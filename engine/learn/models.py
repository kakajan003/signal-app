"""Small models: fit with scikit-learn (training job only), export to JSON,
infer with plain numpy (same math as js/infer.js)."""
import math

import numpy as np

FAMILIES = ("logit_l2", "logit_l1", "tree", "gbm", "nb", "knn")


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logreg(C, l1=False):
    """LogisticRegression across scikit-learn versions (penalty= was deprecated in 1.8)."""
    import inspect
    import warnings
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    new_api = inspect.signature(LogisticRegression.__init__).parameters["penalty"].default == "deprecated"
    if l1:
        if new_api:
            return LogisticRegression(C=C, l1_ratio=1.0, solver="liblinear", max_iter=500)
        return LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=500)
    return LogisticRegression(C=C, max_iter=500)


def prep(X, feats_idx, med):
    Z = X[:, feats_idx].astype(float)
    nan = np.isnan(Z)
    if nan.any():
        Z = np.where(nan, np.asarray(med)[None, :], Z)
    return Z


def fit(family, X, y, names, seed=0, cal_frac=0.2):
    """X rows in time order, y in {0,1}. Last cal_frac of rows is kept for
    Platt calibration. Returns exported model dict, or None if not possible."""
    n = len(y)
    if n < 400 or len(np.unique(y)) < 2:
        return None
    ok = np.mean(np.isnan(X), axis=0) < 0.2
    fi = np.where(ok)[0]
    if len(fi) < 2:
        return None
    med = np.nanmedian(X[:, fi], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Z = prep(X, fi, med)
    ncal = max(200, int(n * cal_frac))
    Zf, yf, Zc, yc = Z[:-ncal], y[:-ncal], Z[-ncal:], y[-ncal:]
    if len(yf) < 200 or len(np.unique(yf)) < 2:
        return None
    m = {"family": family, "feats": [names[i] for i in fi], "med": med.tolist()}
    mu = Zf.mean(axis=0)
    sd = Zf.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    if family in ("logit_l2", "logit_l1"):
        Zs = (Zf - mu) / sd
        clf = _logreg(0.1) if family == "logit_l2" else _logreg(0.05, l1=True)
        clf.fit(Zs, yf)
        m.update(kind="logit", mu=mu.tolist(), sd=sd.tolist(), w=clf.coef_[0].tolist(), b=float(clf.intercept_[0]))
    elif family == "tree":
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(50, len(yf) // 50), random_state=seed)
        clf.fit(Zf, yf)
        m.update(kind="tree", nodes=_tree_nodes(clf.tree_, classifier=True))
    elif family == "gbm":
        from sklearn.ensemble import GradientBoostingClassifier
        clf = GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8,
                                         min_samples_leaf=max(50, len(yf) // 100), random_state=seed)
        clf.fit(Zf, yf)
        prior = float(np.mean(yf))
        m.update(kind="gbm", init=math.log(prior / (1 - prior)), lr=float(clf.learning_rate),
                 trees=[_tree_nodes(e[0].tree_, classifier=False) for e in clf.estimators_])
        # sanity: our numpy inference equals sklearn
        chk = predict_raw(m, Zf[:50], prepped=True)
        ref = clf.predict_proba(Zf[:50])[:, 1]
        if np.max(np.abs(chk - ref)) > 1e-6:
            raise RuntimeError("gbm export mismatch %.2e" % np.max(np.abs(chk - ref)))
    elif family == "nb":
        from sklearn.naive_bayes import GaussianNB
        clf = GaussianNB()
        clf.fit(Zf, yf)
        m.update(kind="nb", theta=clf.theta_.tolist(), var=clf.var_.tolist(), prior=clf.class_prior_.tolist())
    elif family == "knn":
        rng = np.random.default_rng(seed)
        k = min(400, len(yf))
        pick = np.sort(rng.choice(len(yf), k, replace=False))
        P = (Zf[pick] - mu) / sd
        m.update(kind="knn", mu=mu.tolist(), sd=sd.tolist(), X=np.round(P, 5).tolist(), y=yf[pick].astype(int).tolist(), k=25)
    else:
        return None
    # Platt calibration on the held-back slice
    pc = predict_raw(m, Zc, prepped=True)
    a, b = 1.0, 0.0
    if len(np.unique(yc)) == 2:
        lr = _logreg(1.0)
        lr.fit(_logit(pc).reshape(-1, 1), yc)
        a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
        if a <= 0:        # calibration says the model is useless or inverted
            a, b = 0.0, float(_logit(np.array([np.mean(yc)]))[0])
    m["cal"] = {"a": a, "b": b}
    return m


def _tree_nodes(t, classifier):
    nodes = []
    for i in range(t.node_count):
        if classifier:
            v = t.value[i][0]
            val = float(v[1] / v.sum()) if v.sum() > 0 else 0.5
        else:
            val = float(t.value[i][0][0])
        nodes.append([int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]), int(t.children_right[i]), val])
    return nodes


def _tree_eval(nodes, Z):
    out = np.empty(len(Z))
    for r in range(len(Z)):
        i = 0
        while nodes[i][2] != -1:
            f, thr, lft, rgt, _ = nodes[i]
            i = lft if Z[r, f] <= thr else rgt
        out[r] = nodes[i][4]
    return out


def predict_raw(m, X, prepped=False, names=None):
    """uncalibrated P(up). X: full feature matrix (names order) unless prepped."""
    if not prepped:
        idx = [names.index(f) for f in m["feats"]]
        Z = prep(X, idx, m["med"])
    else:
        Z = X
    k = m["kind"]
    if k == "logit":
        Zs = (Z - np.array(m["mu"])) / np.array(m["sd"])
        return _sig(Zs @ np.array(m["w"]) + m["b"])
    if k == "tree":
        return _tree_eval(m["nodes"], Z)
    if k == "gbm":
        raw = np.full(len(Z), m["init"])
        for t in m["trees"]:
            raw = raw + m["lr"] * _tree_eval(t, Z)
        return _sig(raw)
    if k == "nb":
        th, va, pr = np.array(m["theta"]), np.array(m["var"]), np.array(m["prior"])
        ll = []
        for c in range(2):
            ll.append(np.log(pr[c]) - 0.5 * np.sum(np.log(2 * np.pi * va[c])) - 0.5 * np.sum((Z - th[c]) ** 2 / va[c], axis=1))
        d = np.clip(ll[1] - ll[0], -50, 50)
        return _sig(d)
    if k == "knn":
        P = np.array(m["X"])
        yv = np.array(m["y"], dtype=float)
        Zs = (Z - np.array(m["mu"])) / np.array(m["sd"])
        kk = m["k"]
        out = np.empty(len(Zs))
        for s in range(0, len(Zs), 2000):
            D = ((Zs[s:s + 2000, None, :] - P[None, :, :]) ** 2).sum(axis=2)
            nn = np.argsort(D, axis=1, kind="stable")[:, :kk]
            out[s:s + 2000] = yv[nn].mean(axis=1)
        return out
    raise ValueError(k)


def predict(m, X, names):
    """calibrated P(up)."""
    p = predict_raw(m, X, names=names)
    c = m.get("cal", {"a": 1.0, "b": 0.0})
    return _sig(c["a"] * _logit(p) + c["b"])
