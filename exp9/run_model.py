import pandas as pd
import torch
import os

class LSTMModel(torch.nn.Module):

    def __init__(self, seq_len):
        super().__init__()

        self.relu = torch.nn.ReLU()

        self.embed = torch.nn.Embedding(26, 32)
        self.lstm = torch.nn.LSTM(32, 100, batch_first=True)
        self.lin1 = torch.nn.Linear(100, 500)
        self.lin2 = torch.nn.Linear(500, 500)
        self.lin3 = torch.nn.Linear(500, 500)
        self.lin4 = torch.nn.Linear(500, 700)
        self.lin5 = torch.nn.Linear(700, 700)
        self.lin6 = torch.nn.Linear(700, 700)
        self.lin7 = torch.nn.Linear(700, 500)
        self.lin8 = torch.nn.Linear(500, 100)
        self.lin9 = torch.nn.Linear(100, 20)
        self.output = torch.nn.Linear(20, 1)

    def forward(self, X):

        x = self.embed(X)
        _, (x,_) = self.lstm(x)
        x = x[-1]
        x = self.relu(self.lin1(x))
        x = self.relu(self.lin2(x))
        x = self.relu(self.lin3(x))
        x = self.relu(self.lin4(x))
        x = self.relu(self.lin5(x))
        x = self.relu(self.lin6(x))
        x = self.relu(self.lin7(x))
        x = self.relu(self.lin8(x))
        x = self.relu(self.lin9(x))
        out = self.output(x)

        return out
    

def convert(size):

    df = pd.read_csv("./dataset/trainData_" + str(size) + ".csv")
    
    df['type'] = df['type'].map({'T': 0.0, 'F':1.0})

    return df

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

def train(df, size, batch):

    model = LSTMModel(50)
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)
    file = 'checkpoint_' + str(size) + '.pth' 
    loss_func = torch.nn.BCEWithLogitsLoss()

    if os.path.exists(file):

        dic = torch.load(file, weights_only=True)
        model.load_state_dict(dic['model'])
        opt.load_state_dict(dic['optimizer'])

    X = df['letters']
    y = df['type'].tolist()

    loss_list = []

    for i in range(0, 1000, batch):

        batch_X = convertLetters(X[i:i+batch])
        batch_X_tens = torch.tensor(batch_X)
        batch_y_tens = torch.tensor(y[i:i+batch]).reshape((batch,1))


        model.zero_grad()
        inf = model.forward(batch_X_tens)
        loss_tens = loss_func(inf, batch_y_tens)
        loss_tens.backward()
        opt.step()

        if ((i+batch)%100 == 0):

            print(loss_tens.item())

        loss_list.append(loss_tens.item())

    new_df = pd.DataFrame(data=loss_list, columns=['loss'])

    if os.path.exists('lossList_' + str(size) +'.csv'):

        new_df.to_csv('lossList_' + str(size) +'.csv', mode='a')

    else:

        new_df.to_csv('lossList_' + str(size) +'.csv')

    checkpoint_dict = {
        'model': model.state_dict(),
        'optimizer': opt.state_dict()
    }

    torch.save(checkpoint_dict, file)

    return model

def evaluate(model, size, batch):

    df = pd.read_csv('./dataset/testData_' + str(size) + '.csv')
    sig_func = torch.nn.Sigmoid()

    df['type'] = df['type'].map({'T': 0.0, 'F':1.0})

    X = df['letters']
    y = df['type'].to_list()
    
    inf_list = []

    torch.no_grad

    for i in range(0, 100, batch):

        batch_X = convertLetters(X[i:i+batch])
        batch_X_tens = torch.tensor(batch_X)
        batch_infs = model.forward(batch_X_tens)
        probs_tens = sig_func(batch_infs)
        probs_list = [p.item() for p in probs_tens]


        inf_list.extend(probs_list)

    inf_list = [1.0 if f>0.5 else 0.0 for f in inf_list]

    acc = ([inf_list[i] == y[i] for i in range(100)].count(1.0))/100

    inf_tens = torch.tensor(inf_list)
    y_tens = torch.tensor(y)

    tp = (inf_tens * y_tens).sum()
    fp = (inf_tens * (1.0 - y_tens)).sum()
    fn = ((1.0 - inf_tens) * y_tens).sum()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)

    txt = "acc: " + str(acc) + '\nf1_score: ' + str(f1_score.item())+ '\n'

    with open('metrics_' + str(size) + '.txt', 'a') as f:

        f.write(txt)


if __name__ == "__main__":

    seq_len = 200
    batch = 20

    df = convert(seq_len)

    for  _ in range(40):

        model = train(df, seq_len, batch)
        evaluate(model, seq_len, batch)












    

