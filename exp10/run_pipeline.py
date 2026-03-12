import pandas as pd
import torch
import os
from pca_cluster import *
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import joblib

class LSTMModel(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.relu = torch.nn.ReLU()
        self.activations = {"lstm":[], "expansion":[], "reasoning":[], "compression":[]}

        self.embed = torch.nn.Embedding(26, 32)
        self.lstm = torch.nn.LSTM(32, 100, batch_first=True)
        self.lstm.register_forward_hook(self.save_activation('lstm'))
        self.lin1 = torch.nn.Linear(100, 500)
        self.lin1.register_forward_hook(self.save_activation('expansion'))
        self.lin2 = torch.nn.Linear(500, 500)
        self.lin3 = torch.nn.Linear(500, 500)
        self.lin3.register_forward_hook(self.save_activation('reasoning'))
        self.lin4 = torch.nn.Linear(500, 100)
        self.lin4.register_forward_hook(self.save_activation('compression'))
        self.lin5 = torch.nn.Linear(100, 20)
        self.output = torch.nn.Linear(20, 1)

    def save_activation(self, name):
        def hook(model, input, output):

            out = None

            if isinstance(output, tuple):

                temp = output[0]
                out = temp[:,-1,:]

            else:

                out = output

            self.activations[name].append(out.detach())

        return hook
    
    def get_activations(self):

        return self.activations

    def forward(self, X):

        x = self.embed(X)
        _, (x,_) = self.lstm(x)
        x = x[-1]
        x = self.relu(self.lin1(x))
        x = self.relu(self.lin2(x))
        x = self.relu(self.lin3(x))
        x = self.relu(self.lin4(x))
        x = self.relu(self.lin5(x))
        out = self.output(x)

        return out
    
def convert(size, test):

    df= None

    if test:

        df = pd.read_csv("./dataset/testData_" + str(size) + ".csv")

    else:

        df = pd.read_csv("./dataset/trainData_" + str(size) + ".csv")
    
    df['type'] = df['type'].map({'T': 0.0, 'F':1.0})

    return df['type'].to_list()
    
def convertLetters(l):

    vocab = {

        'a':0,
        'b':1,
        'c':2,
        'd':3,
        'e':4,
        'f':5,
        'g':6,
        'h':7,
        'i':8,
        'j':9,
        'k':10,
        'l':11,
        'm':12,
        'n':13,
        'o':14,
        'p':15,
        'q':16,
        'r':17,
        's':18,
        't':19,
        'u':20,
        'v':21,
        'w':22,
        'x':23,
        'y':24,
        'z':25

    }

    batch_list = []

    for s in l:

        int_list = []
        int_list = [vocab[a] for a in s]
        batch_list.append(int_list)

    return batch_list
    
def getActivations(batch, size, test):

    df= None
    set_size = None

    if test:

        df = pd.read_csv("./dataset/testData_" + str(size) + ".csv")
        set_size = 100

    else:

        df = pd.read_csv("./dataset/trainData_" + str(size) + ".csv")
        set_size = 1000

    X = df['letters']
    
    model = LSTMModel()
    file = './exp10/checkpoint_' + str(size) + '_tf.pth' 
    dic = torch.load(file, weights_only=True)
    model.load_state_dict(dic['model'])

    with torch.no_grad():

        for i in range(0, set_size, batch):

            batch_X = convertLetters(X[i:i+batch])
            batch_X_tens = torch.tensor(batch_X)
            _ = model.forward(batch_X_tens)

    return model.get_activations()

def run_pipeline(activations):

    ind = 0
    old_labels = convert(200, 0)
    fig = None
    X = None

    for key in activations:

        X_list = activations[key]
        X = torch.cat(X_list)
        X = X.numpy()
        X, scaler = scale(X)
        X, pca_model = pca(X, 50)
        # X, umap_model = umap_func(X)
        # labels, clusterer = cluster(X)
        # fig = graph(X, labels, ind, 0, fig)
        # fig = graph(X, old_labels, ind, 1, fig)
        # ind += 1

    # param_grid = {

    #     "C" : [0.1, 1.0, 10, 100],
    #     "gamma": ['scale', 0.1, 0.01, 0.001]

    # }

    # clf = GridSearchCV(
    #     SVC(kernel="rbf"),
    #     param_grid,
    #     cv=5,
    #     scoring="f1",
    #     n_jobs=-1
    #     )

    y_train = np.array(old_labels)

    clf = SVC(kernel="poly")

    clf.fit(X, y_train)
    # best_estimator = clf.best_estimator_


    pipeline = Pipeline([
        ("scale", scaler),
        ("pca", pca_model),
        # ("umap", umap_model),
        ("svc", clf)
    ])

    # save_figure(fig)

    return pipeline

def test_pipeline(pipeline, acts):

    # param_grid = {

    #     "C" : [0.1, 1.0, 10, 100],
    #     "gamma": ['scale', 0.1, 0.01, 0.001]

    # }

    # clf = GridSearchCV(
    #     SVC(kernel="sigmoid"),
    #     param_grid,
    #     cv=5,
    #     scoring="f1",
    #     n_jobs=-1
    #     )

    # clf = SVC(kernel="linear")
    
    # clf.fit(X_train, y_train)

    # best_estimator = clf.best_estimator_

    old_labels = convert(200, 1)
    old_arr = np.array(old_labels).astype(float)

    X_list = acts['compression']
    X = torch.cat(X_list)
    X = X.numpy()
    # X = scale(X)
    # X = pca(X, 50)
    # X = umap_func(X)

    new_labels = pipeline.predict(X)

    acc = (new_labels == old_arr).mean()

    tp = np.sum((new_labels == 1) & (old_arr == 1))
    fp = np.sum((new_labels == 1) & (old_arr == 0))
    fn = np.sum((new_labels == 0) & (old_arr == 1))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)

    print(acc)
    print(precision)
    print(recall)
    print(f1_score)

    # joblib.dump(pipeline, "tf_pipeline.pkl")


if __name__ == "__main__":

    acts = getActivations(20, 200, 0)
    pipeline = run_pipeline(acts)
    acts = getActivations(20, 200, 1)
    test_pipeline(pipeline, acts)