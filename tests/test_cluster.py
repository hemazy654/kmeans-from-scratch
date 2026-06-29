import numpy as np

from kmeans import KMeans, silhouette


def test_recovers_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 10], [0, 10]])
    X = np.vstack([rng.normal(c, 0.5, (100, 2)) for c in centers])
    km = KMeans(k=3, seed=1).fit(X)
    # Each true centre should map to a distinct learned label.
    learned = [km.predict(c.reshape(1, -1))[0] for c in centers]
    assert len(set(learned)) == 3
    assert silhouette(X, km.labels_) > 0.7
