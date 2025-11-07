
from classifier import RNNBasedClassifier
from databox import Databox
from processor import Processor
import keras
import tools
import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.metrics import classification_report

import argparse

parser = argparse.ArgumentParser(description='AAD Robustness')

parser.add_argument('--model', '-m', default='esn', choices=['esn', 'lstm', 'gru', 'simplernn'])
parser.add_argument('--n_class', default=5, type=int, help='Number of class')
parser.add_argument('--data', default=[203], nargs='*', type=int, help='Data index used for retraining')

# customize model
parser.add_argument('--layer', default=1, type=int, help='Number of layer')
parser.add_argument('--step', default=150, type=int, help='Step size')
parser.add_argument('--units', default=[1300], nargs='*', type=int, help='List of layer dimensions')

parser.add_argument('--input_scale', default=0.5, type=float, help='Input scale')
parser.add_argument('--connectivity', default=0.01, type=float, help='Connectivity')
parser.add_argument('--leaky', default=0.05, type=float, help='Leaky')
parser.add_argument('--spectral_radius', default=0.99, type=float, help='Spectral radius')
parser.add_argument('--seed', default=42, type=int, help='Random seed for model struction')

parser.add_argument('--optimizer', default='adamax', type=str, help='Optimizer')
parser.add_argument('--loss', default='categorical_crossentropy', type=str, help='Loss function')
parser.add_argument('--metrics', default='accuracy', type=str, help='Metrics for training')
parser.add_argument('--epochs', default=200, type=int, help='Epochs')
parser.add_argument('--batch_size', default=1024, type=int, help='Batch size')

# optional action
parser.add_argument('--custom', action='store_true')
parser.add_argument('--pretrain', action='store_true')
parser.add_argument('--save', action='store_true')

args = parser.parse_args()

if args.custom:
    # customized parameters
    HyperParams = {'layers': args.layer,
                   'step': args.step,
                   'units': args.units,
                   'input_scale': args.input_scale,
                   'connectivity': args.connectivity,
                   'leaky': args.leaky,
                   'spectral_radius': args.spectral_radius,
                   'seed': args.seed,
                   'optimizer': args.optimizer,
                   'loss': args.loss,
                   'metrics': args.metrics,
                   'epochs': args.epochs,
                   'batch_size': args.batch_size}
else:
    if args.model.upper() == 'ESN':
        # ESN default
        HyperParams = {'layers': 1,
                       'step': 150,
                       'units': [1300],
                       'input_scale': 0.5,
                       'connectivity': 0.01,
                       'leaky': 0.05,
                       'spectral_radius': 0.99,
                       'seed': 42,
                       'optimizer': 'adam',
                       'loss': 'mse',
                       'metrics': 'accuracy',
                       'batch_size': 512}
    else:
        # other RNNs default
        HyperParams = {'layers': 1,
                       'step': 120,
                       'units': [300],
                       'optimizer': 'adamax',
                       'loss': 'categorical_crossentropy',
                       'metrics': 'accuracy',
                       'epochs': 50,
                       'batch_size': 1024}


basepath = './data/dataset{}.csv'
indexes = [101+i for i in range(9)]
filepaths = tools.pathlist(basepath, indexes)
db = Databox(filepaths)
db.slice_data(-4, retain='right')
proc = Processor(db.get_features(-3), db.get_labels(-3))
x_train, x_val, t_train, t_val = proc(n_class=args.n_class, step=HyperParams['step'])


clf = RNNBasedClassifier(n_class=args.n_class, ModelName=args.model, ModelParams=HyperParams)
if (args.model.upper() == 'ESN') or (args.pretrain):
    clf.model.compile()
    clf.model.build(proc.features.shape[-1])
    # pretraining
    if args.model.upper() == 'ESN':
        clf.model.train(x_train, t_train)
    else:
        clf.model.train(x_train, x_val, t_train, t_val)
else:
    # pretrained model
    clf.model.model = keras.models.load_model(f'./pretrained/{args.model.lower()}_{args.n_class}class.h5')

# function
def get_test_data(idx, stepsize):
    path = ["./data/dataset{}.csv".format(i) for i in idx]
    db = Databox(path)
    db.slice_data(-4, retain='right')
    feat, labels = db.get_features_labels(-3)
    pr = Processor(feat, labels)
    pr.one_hot_encode(5)
    pr.sequentialize(stepsize)
    x_train, x_val, t_train, t_val = train_test_split(pr.input, pr.output, test_size=0.2, shuffle=True, random_state=42)
    return x_train, x_val, t_train, t_val, pr

# retraining
x_train, x_val, t_train, t_val, proc = get_test_data(args.data, HyperParams['step'])
x_train, x_val = proc.standardize(x_train, x_val)
means = proc.means
stds = proc.stds

if args.model.upper() == 'ESN':
    clf.model.train(x_train, t_train)
else:
    clf.model.train(x_train, x_val, t_train, t_val)

# +0.01 +0.05 +0.10 +0.50 +1.00 -0.01 -0.05 -0.10 -0.50 -1.00 %
met_all = None
for idx in range(301, 311):
    _, _, _, _, proc = get_test_data([idx], HyperParams['step'])
    x = proc.input
    t = proc.output
    x = (x - means) / stds
    pred = clf.model.predict(x).argmax(axis=-1)
    metrics = classification_report(t.argmax(-1), pred, digits=4, output_dict=True)
    print(idx)
    print(classification_report(t.argmax(-1), pred, digits=4))
    
    if met_all is None:
        met_all = pd.DataFrame(metrics)
        met_all['data number'] = idx
    else:
        new = pd.DataFrame(metrics)
        new['data number'] = idx
        met_all = pd.concat([met_all, new])

if args.save:
    met_all.to_csv(f"./results/robust_{args.model.lower()}_dataset{args.data}_{args.n_class}class.csv")
