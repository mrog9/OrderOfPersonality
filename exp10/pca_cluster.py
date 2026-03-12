from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
import hdbscan
import matplotlib.pyplot as plt
import numpy as np

def scale(activations):

    scaler = StandardScaler()
    X = scaler.fit_transform(activations)
    return X, scaler

def pca(scaled_act, dims):

    pca_obj = PCA(n_components=dims)
    X_pca = pca_obj.fit_transform(scaled_act)
    return X_pca, pca_obj

def umap_func(pca_act):

    umap_model = umap.UMAP(n_components=2)
    X_umap = umap_model.fit_transform(pca_act)
    return X_umap, umap_model

def cluster(umap_act):

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=20,
        min_samples=10
    )

    labels = clusterer.fit_predict(umap_act)
    return labels, clusterer

def graph(X,labels, step, type_num, passed_fig=None):

    x = X[:,0]
    y = X[:,1]

    fig = None
    axes = None

    if not passed_fig:

        fig, axes = plt.subplots(nrows=2, ncols=4)

    else:

        fig = passed_fig
        axes = fig.axes
        axes = np.array(axes).reshape(2, 4)


    if type_num == 0:

        axes[type_num, step].scatter(x, y, c=labels, cmap="Spectral", s=8)

    elif type_num == 1:

        axes[type_num, step].scatter(x, y, c=labels, cmap="coolwarm", s=8)
    
    return fig
    

def save_figure(fig):

    fig.savefig("./exp10/activation_groupings.png")

    


