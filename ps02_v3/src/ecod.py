"""Right-tail ECOD in pure NumPy. Fitted offline, so test batches never leak into it."""
import numpy as np

ECOD_COLUMNS = [
    "eb_branch_15m", "eb_branch_60m", "eb_pin_15m", "eb_pin_60m", "er_branch_60m_count",
    "er_pin_15m_count", "same_amt_pin_1hr_count", "session_prior_count", "comp_size",
    "comp_unique_persons", "persons_per_account", "persons_per_device",
    "same_person_rapid_1hr", "comp_amt_max_min_ratio", "device_pin_prefix_count_1hr",
    "same_amt_branch_6h_count", "same_amt_pin_share_1h", "eb_same_amt_pin_1h",
]


def _raw(model, X):
    total = np.zeros(len(X))
    for name, ordered in model["tails"].items():
        n = len(ordered)
        at_least = n - np.searchsorted(ordered, X[name].to_numpy(), side="left")
        total -= np.log((at_least + 1.0) / (n + 1.0))
    return total


def fit_ecod(X):
    model = {"tails": {c: np.sort(X[c].to_numpy()) for c in ECOD_COLUMNS}}
    model["scale"] = float(np.quantile(_raw(model, X), 0.999))
    return model


def _path_constant(n):
    n = np.asarray(n, dtype=float)
    out = np.where(n == 2, 1.0, 0.0)
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + 0.5772156649) - 2.0 * (n[big] - 1.0) / n[big]
    return out


def export_forest(forest, X):
    """Turn a fitted sklearn IsolationForest into plain arrays (no sklearn at inference)."""
    trees = []
    for estimator, columns in zip(forest.estimators_, forest.estimators_features_):
        t = estimator.tree_
        depth = np.zeros(t.node_count)
        for node in range(t.node_count):        # parents always precede children
            for child in (t.children_left[node], t.children_right[node]):
                if child >= 0:
                    depth[child] = depth[node] + 1
        feature = np.where(t.feature >= 0, np.asarray(columns)[np.maximum(t.feature, 0)], -1)
        trees.append((t.children_left.copy(), t.children_right.copy(), feature,
                      t.threshold.copy(), depth + _path_constant(t.n_node_samples),
                      int(t.max_depth)))
    model = {"trees": trees, "c": float(_path_constant([forest.max_samples_])[0])}
    raw = forest_raw(model, X)
    model["lo"], model["hi"] = (float(q) for q in np.quantile(raw, [0.5, 0.999]))
    return model


def forest_raw(model, matrix):
    """Isolation score 2 ** (-E[path] / c), higher = more anomalous."""
    data = np.asarray(matrix, dtype=np.float32)
    rows = np.arange(len(data))
    total = np.zeros(len(data))
    for left, right, feature, threshold, path, levels in model["trees"]:
        node = np.zeros(len(data), dtype=np.int64)
        for _ in range(levels):
            split = feature[node]
            go_left = data[rows, split] <= threshold[node]
            node = np.where(split < 0, node, np.where(go_left, left[node], right[node]))
        total += path[node]
    return 2.0 ** (-total / (len(model["trees"]) * model["c"]))


def blend(p_model, models, X, weights):
    """weights = [lightgbm, ecod, isolation forest]; each term lies in [0, 1]."""
    out = weights[0] * p_model
    if weights[1]:
        ecod = models["ecod"]
        out = out + weights[1] * np.minimum(_raw(ecod, X) / ecod["scale"], 1.0)
    if weights[2]:
        iso = models["iso_forest"]
        scaled = (forest_raw(iso, X.to_numpy()) - iso["lo"]) / (iso["hi"] - iso["lo"])
        out = out + weights[2] * np.clip(scaled, 0.0, 1.0)
    return out
