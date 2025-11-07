'''
Degrade.py

You can check the degradation of pretrained RNN models on the new, unexpected dataset (201, 202, and 203).

Hyperparameters for each model are set below. If you want to customize them, you should add '--custom' in command,
e.g.,
> python degrade.py --layer 2 --units 300 500 --custom

The pretrained models will be loaded when you choose LSTM or GRU. Other models are pretrained by default.
Commanding '--pretrain', you can take an option to pretrain LSTM and GRU.
'''

from classifier import RNNBasedClassifier
from databox import Databox
from processor import Processor
import keras
import tools

from sklearn.metrics import classification_report
import json

import argparse

parser = argparse.ArgumentParser(description='AAD Degradation')

parser.add_argument('--model', '-m', default='esn', choices=['esn', 'lstm', 'gru', 'simplernn'])
parser.add_argument('--n_class', default=5, type=int, help='Number of class')
parser.add_argument('--data', default=201, type=int, help='Data index used for retraining')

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
                       'epochs': 200,
                       'batch_size': 1024}

clf = RNNBasedClassifier(n_class=args.n_class, ModelName=args.model, ModelParams=HyperParams)

# data loading
basepath = './data/dataset{}.csv'
indexes = [101+i for i in range(9)]
filepaths = tools.pathlist(basepath, indexes)
db = Databox(filepaths)
db.slice_data(-4, retain='right')
proc = Processor(db.get_features(-3), db.get_labels(-3))
x_train, x_val, t_train, t_val = proc(n_class=args.n_class, step=HyperParams['step'])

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

# new data
db_new = Databox([f'./data/dataset{args.data}.csv'])
db_new.slice_data(-4, retain='right')
proc_new = Processor(db_new.get_features(-3), db_new.get_labels(-3))
proc_new.one_hot_encode(n_class=args.n_class)
proc_new.sequentialize(step=HyperParams['step'])

# evaluation
x = (proc_new.input-proc.means)/proc.stds
t = proc_new.output
pred = clf.model.predict(x).argmax(axis=-1)
print(classification_report(t.argmax(-1), pred, digits=4))
metrics = classification_report(t.argmax(-1), pred, digits=4, output_dict=True)
metrics['prediction'] = [list(pred).count(i) for i in range(args.n_class)]

# save results
if args.save:
    with open(f"./results/degradation_{args.model.lower()}_dataset{args.data}_{args.n_class}class.json", 'w') as f:
        json.dump(metrics, f)


# check predictiion
for itr in range(args.n_class):
    print(f'Class {itr+1}: {list(pred).count(itr)} instances')