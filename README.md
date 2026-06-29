# K-Means from Scratch

A clean NumPy implementation of **K-Means clustering** with **k-means++**
seeding, the **elbow method**, and a **silhouette score** — applied to a
customer-segmentation problem.

No scikit-learn. The algorithm, the smart initialisation, and the quality
metrics are all implemented by hand.

## Highlights

- **k-means++ initialisation** — distance-weighted seeding that avoids the bad
  local minima random init falls into
- **Elbow method** — inertia across a range of `k` to choose cluster count
- **Silhouette score** — a label-free measure of how well-separated clusters are
- A realistic **customer-segmentation** demo (spend × frequency × recency)

## Run it

```bash
pip install -r requirements.txt

python segment_customers.py            # elbow table + segment profiles
python segment_customers.py --k 4 --plot
```

Example output:

```
Elbow (inertia by k):
  k=1  inertia=  1800.0
  k=4  inertia=   210.4
  ...
Discovered 4 segments:
  segment 0  (n=150)  spend/yr=  3200  visits/yr=     48  days since=      6
  segment 1  (n=150)  spend/yr=  2600  visits/yr=      9  days since=    110
  ...
```

## Layout

```
kmeans/cluster.py   KMeans (++ init, fit/predict), elbow(), silhouette()
segment_customers.py demo + synthetic customer generator
tests/              correctness on well-separated blobs
```

## License

MIT
