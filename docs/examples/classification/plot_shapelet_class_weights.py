"""
Class weights for Learning Shapelets
====================================

This example fits shapelets to a dataset where one class is rare. Class
weights increase its contribution to the training loss. Balanced accuracy
gives equal weight to the recall of each class when evaluating the models.
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from tslearn.shapelets import LearningShapelets

rng = np.random.default_rng(0)
time = np.linspace(0, 2 * np.pi, 24)
patterns = np.stack([np.sin(time), np.sin(2 * time)])
y_train = np.repeat([0, 1], [60, 6])
y_test = np.repeat([0, 1], [30, 30])
X_train = patterns[y_train] + rng.normal(0, 0.25, (len(y_train), time.size))
X_test = patterns[y_test] + rng.normal(0, 0.25, (len(y_test), time.size))

for class_weight in (None, "balanced"):
    model = LearningShapelets(
        n_shapelets_per_size={6: 2},
        max_iter=150,
        optimizer="adam",
        random_state=0,
        scale=True,
        class_weight=class_weight,
    )
    model.fit(X_train, y_train)
    score = balanced_accuracy_score(y_test, model.predict(X_test))
    print(f"class_weight={class_weight!r}, balanced accuracy={score:.2f}")
