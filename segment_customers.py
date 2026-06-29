"""Customer segmentation demo for the from-scratch K-Means.

Generates a realistic synthetic customer base (annual spend vs. visit frequency
vs. recency), finds natural segments, runs the elbow method, and prints a profile
of each discovered segment.

    python segment_customers.py
    python segment_customers.py --k 4 --plot
"""
import argparse

import numpy as np

from kmeans import KMeans, elbow, silhouette


def make_customers(n=600, seed=7):
    """Four latent personas blended into one unlabeled dataset."""
    rng = np.random.default_rng(seed)
    personas = [
        # (spend $/yr, visits/yr, days since last visit)
        (3200, 48, 6),    # loyal high-value
        (1500, 22, 20),   # steady regulars
        (450, 6, 70),     # occasional
        (2600, 9, 110),   # big-ticket but lapsing
    ]
    blocks = []
    for mu in personas:
        cov = np.diag([(mu[0] * 0.18) ** 2, (mu[1] * 0.25) ** 2, (mu[2] * 0.3) ** 2])
        blocks.append(rng.multivariate_normal(mu, cov, n // len(personas)))
    X = np.clip(np.vstack(blocks), 0, None)
    return X[rng.permutation(len(X))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    X = make_customers()
    # Standardise so no single feature (dollars) dominates the distance metric.
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd

    print("Elbow (inertia by k):")
    for k, inertia in elbow(Xs, range(1, 8)).items():
        print(f"  k={k}  inertia={inertia:8.1f}")

    km = KMeans(k=args.k, seed=0).fit(Xs)
    print(f"\nconverged in {km.n_iter_} iters   "
          f"silhouette={silhouette(Xs, km.labels_):.3f}\n")

    labels = ["spend/yr", "visits/yr", "days since"]
    print(f"Discovered {args.k} segments:")
    for j in range(args.k):
        members = X[km.labels_ == j]
        prof = members.mean(0)
        print(f"  segment {j}  (n={len(members):3d})  "
              + "  ".join(f"{lab}={val:7.0f}" for lab, val in zip(labels, prof)))

    if args.plot:
        _plot(X, km.labels_)


def _plot(X, labels):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(install matplotlib to plot)")
        return
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=12)
    plt.xlabel("annual spend ($)")
    plt.ylabel("visits / year")
    plt.title("customer segments (k-means from scratch)")
    plt.tight_layout()
    plt.savefig("segments.png", dpi=130)
    print("\nsaved segments.png")


if __name__ == "__main__":
    main()
