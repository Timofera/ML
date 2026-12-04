import numpy as np
from collections import Counter
from numbers import Integral
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
        Под критерием Джини здесь подразумевается следующая функция:
        $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
        $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
         $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.
    
        Указания:
        * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
        * В качестве порогов нужно брать среднее двух соседних (при сортировке) значений признака.
        * Поведение функции в случае константного признака может быть любым.
        * При одинаковых приростах Джини нужно выбирать минимальный сплит.
        * За наличие в функции циклов балл будет снижен. Векторизуйте! :)
    
        :param feature_vector: вещественнозначный вектор значений признака
        :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)
        :param min_samples_leaf: минимальное число объектов с каждой стороны порога
    
        :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
         разделить на две различные подвыборки, или поддерева
        :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
        :return threshold_best: оптимальный порог (число)
        :return gini_best: оптимальное значение критерия Джини (число)
        """
    x = np.asarray(feature_vector, dtype=np.float64)
    y = np.asarray(target_vector, dtype=np.float64)
    n = x.size
    if n < 2:
        return np.array([]), np.array([]), None, None

    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]

    boundaries = np.flatnonzero(xs[:-1] < xs[1:])
    if boundaries.size == 0:
        return np.array([]), np.array([]), None, None

    left_sizes = boundaries + 1
    right_sizes = n - left_sizes
    thresholds = xs[boundaries] + (xs[boundaries + 1] - xs[boundaries]) * 0.5

    pos_prefix = np.cumsum(ys)
    total_pos = pos_prefix[-1]
    left_pos = pos_prefix[boundaries]
    right_pos = total_pos - left_pos

    p_left = left_pos / left_sizes
    p_right = right_pos / right_sizes
    h_left = 2.0 * p_left * (1.0 - p_left)
    h_right = 2.0 * p_right * (1.0 - p_right)

    ginis = -(left_sizes / n * h_left + right_sizes / n * h_right)

    best_idx = int(np.flatnonzero(ginis >= ginis.max() - 1e-12)[0])
    return thresholds, ginis, float(thresholds[best_idx]), float(ginis[best_idx])


class _Node:
    __slots__ = ("feature", "threshold", "categories", "left", "right", "value")

    def __init__(self, value=None):
        self.feature = None
        self.threshold = None
        self.categories = None
        self.left = None
        self.right = None
        self.value = value


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None,
                 min_samples_split=None, min_samples_leaf=None):
        if any(t not in ("real", "categorical") for t in feature_types):
            raise ValueError("There is unknown feature type")
        self.feature_types = list(feature_types)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _limit(value, default, size):
        if value is None:
            return default
        if isinstance(value, Integral) and value >= default:
            return int(value)
        if isinstance(value, (float, np.floating)) and 0 < value <= 1:
            return max(default, int(np.ceil(value * size)))
        raise ValueError("Invalid sample limit")

    @staticmethod
    def _encode_categorical(column, target):
        cats, inv = np.unique(column.astype(str), return_inverse=True)
        counts = np.bincount(inv)
        positives = np.bincount(inv, weights=target)
        order = np.argsort(positives / counts, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(cats))
        return cats, ranks[inv]

    def _build(self, X, y, depth):
        node = _Node(value=int(Counter(y).most_common(1)[0][0]))

        if (np.all(y == y[0])
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(y) < self._min_split):
            return node

        best = None

        for feat, ftype in enumerate(self.feature_types):
            col = X[:, feat]
            if ftype == "real":
                vec = col.astype(np.float64, copy=False)
                cats = None
            else:
                cats, vec = self._encode_categorical(col, y)

            thresholds, scores, thr, gini = find_best_split(vec, y)
            if thr is None:
                continue

            mask = vec < thr
            n_left = int(mask.sum())
            if n_left < self._min_leaf or len(y) - n_left < self._min_leaf:
                order = np.argsort(vec, kind="mergesort")
                sorted_vec = vec[order]
                pos = np.flatnonzero(sorted_vec[:-1] < sorted_vec[1:])
                ok = (pos + 1 >= self._min_leaf) & (len(y) - pos - 1 >= self._min_leaf)
                if not np.any(ok):
                    continue
                allowed_idx = np.flatnonzero(ok)
                cand_scores = scores[allowed_idx]
                best_i = allowed_idx[int(np.argmax(cand_scores))]
                thr = float(thresholds[best_i])
                gini = float(scores[best_i])
                mask = vec < thr
                n_left = int(mask.sum())
                if n_left < self._min_leaf or len(y) - n_left < self._min_leaf:
                    continue

            if best is None or gini > best[0]:
                if ftype == "real":
                    split_info = ("real", thr, None, mask)
                else:
                    left_cats = set(cats[np.arange(len(cats)) < thr])
                    split_info = ("categorical", None, left_cats, mask)
                best = (gini, feat, split_info)

        if best is None:
            return node

        _, feat, (ftype, thr, cats_left, mask) = best
        node.feature = feat
        if ftype == "real":
            node.threshold = thr
        else:
            node.categories = cats_left

        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_one(self, x):
        node = self._tree
        while node.value is None:
            feat = node.feature
            if self.feature_types[feat] == "real":
                go_left = float(x[feat]) < node.threshold
            else:
                go_left = str(x[feat]) in node.categories
            node = node.left if go_left else node.right
        return node.value

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2 or X.shape[1] != len(self.feature_types):
            raise ValueError("X must have one column per feature type")
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must have the same nonzero length")

        self.classes_, encoded = np.unique(y, return_inverse=True)
        self._min_split = self._limit(self.min_samples_split, 2, len(y))
        self._min_leaf = self._limit(self.min_samples_leaf, 1, len(y))
        self.n_features_in_ = X.shape[1]
        self._tree = self._build(X, encoded, 0)
        return self

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.array([self.classes_[self._predict_one(x)] for x in X])