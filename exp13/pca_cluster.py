from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import umap
import hdbscan
import matplotlib.pyplot as plt
import numpy as np

def construct_pipeline(poly, degree=None, kernel=None):

    pipeline = None

    if poly:

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=50)),
            ("umap", umap.UMAP(n_components=2)),
            ("svc", SVC(kernel="poly", degree=degree))
        ])

    else:

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=50)),
            ("umap", umap.UMAP(n_components=2)),
            ("svc", SVC(kernel=kernel))
        ])

    return pipeline

def train_pipeline(pipeline, X, y, search=0):

    best_pipe = None

    if search:

        param_grid = {

        "C" : [0.1, 1.0, 10, 100],
        "gamma": ['scale', 0.1, 0.01, 0.001]

        }

        clf = GridSearchCV(
            pipeline,
            param_grid,
            cv=5,
            scoring="f1",
            n_jobs=-1
        )

        clf.fit(X,y)

        best_pipe = clf.best_estimator_

    else:

        pipeline.fit(X,y)
        best_pipe = pipeline

    return best_pipe

def test_pipeline(pipeline,X,y):

    pred = pipeline.predict(X)

    acc = (pred == y).mean()

    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)

    print(acc)
    print(precision)
    print(recall)
    print(f1_score)

def graph(X,labels):

    x = X[:,0]
    y = X[:,1]

    fig, axes = plt.subplots(nrows=1, ncols=1)

    axes.scatter(x, y, c=labels, cmap="coolwarm", s=8)
    
    fig.savefig("./exp13/activation_groupings.png")
    

    

    


