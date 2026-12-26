# -*- coding: utf-8 -*-
"""
KShape
======

This example uses the KShape clustering method [1]_ that is based on
cross-correlation to cluster time series.


.. [1] J. Paparrizos & L. Gravano. k-Shape: Efficient and Accurate Clustering
  of Time Series. SIGMOD 2015. pp. 1855-1870.
"""

# Author: Romain Tavenard
# License: BSD 3 clause

import numpy
import matplotlib.pyplot as plt

from tslearn.clustering import KShape
from tslearn.datasets import CachedDatasets

numpy.random.seed(0)
X_train, y_train, X_test, y_test = CachedDatasets().load_dataset("Trace")
# Keep first 3 classes and 50 first time series
X_train = X_train[y_train < 4]
X_train = X_train[:50]
numpy.random.shuffle(X_train)
sz = X_train.shape[1]

# kShape clustering, KShape z-normalizes the time series itself
init=numpy.array([X_train[44], X_train[47], X_train[0]])
ks = KShape(n_clusters=3, verbose=True, init=init)
distances = ks.fit_transform(X_train)
y_pred = distances.argmin(axis=1)

# Sort a row to find alternative assignments for one series, or a column
# to find the series that best represent one center.
print("Closest two centers to series 0:", distances[0].argsort()[:2])
print("Closest three series to center 0:", distances[:, 0].argsort()[:3])

plt.figure()
for yi in range(3):
    plt.subplot(3, 1, 1 + yi)
    for xx in X_train[y_pred == yi]:
        plt.plot(xx.ravel(), "k-", alpha=.2)
    plt.plot(ks.cluster_centers_[yi].ravel(), "r-")
    plt.xlim(0, sz)
    plt.ylim(-4, 4)
    plt.title("Cluster %d" % (yi + 1))

plt.tight_layout()
plt.show()
