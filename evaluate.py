from classifier import RNNBasedClassifier
from databox import Databox
from processor import Processor
import tools
import time

from sklearn.metrics import classification_report
import json

import argparse

parser = argparse.ArgumentParser(description='AAD Pretraining Evaluation')

parser.add_argument('--model', '-m', default='esn', choices=['esn', 'lstm', 'gru', 'simplernn'])
parser.add_argument('--layer', default=1, type=int, help='Number of layer')
parser.add_argument('--units', default=[1300], nargs='*', type=int, help='List of layer dimensions')
parser.add_argument('--n_class', default=5, type=int, help='Number of class')
parser.add_argument('--step', default=150, type=int, help='Step size')

parser.add_argument('--input_scale', default=0.5, type=float, help='Input scale')
parser.add_argument('--connectivity', default=0.01, type=float, help='Connectivity')
parser.add_argument('--leaky', default=0.05, type=float, help='Leaky')
parser.add_argument('--spectral_radius', default=0.99, type=float, help='Spectral radius')
parser.add_argument('--seed', default=42, type=int, help='Random seed for model struction')

parser.add_argument('--optimizer', default='adam', type=str, help='Optimizer')
parser.add_argument('--loss', default='mse', type=str, help='Loss function')
parser.add_argument('--metrics', default='accuracy', type=str, help='Metrics for training')
parser.add_argument('--epochs', default=200, type=int, help='Epochs')
parser.add_argument('--batch_size', default=512, type=int, help='Batch size')

parser.add_argument('--save', action='store_true')

args = parser.parse_args()

basepath = './data/dataset{}.csv'
indexes = [101+i for i in range(9)]
filepaths = tools.pathlist(basepath, indexes)
db = Databox(filepaths)
db.slice_data(-4, retain='right')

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

proc = Processor(db.get_features(-3), db.get_labels(-3))
x_train, x_val, t_train, t_val = proc(n_class=args.n_class, step=args.step)

clf = RNNBasedClassifier(n_class=args.n_class, ModelName=args.model, ModelParams=HyperParams)
clf.model.compile()
clf.model.build(proc.features.shape[-1])

train_sta = time.perf_counter()
if args.model.upper() == 'ESN':
    clf.model.train(x_train, t_train)
else:
    clf.model.train(x_train, x_val, t_train, t_val)
train_end = time.perf_counter()

clf.model.model.save(f"./pretrained/{args.model.lower()}_{args.n_class}class.h5")

pred = clf.model.predict(x_val).argmax(axis=-1)
print(classification_report(t_val.argmax(-1), pred, digits=4))
metrics = classification_report(t_val.argmax(-1), pred, digits=4, output_dict=True)
metrics['training time'] = train_end - train_sta

if args.save:
    with open(f"./results/evaluate_{args.model.lower()}_{args.n_class}class_all.json", 'w') as f:
        json.dump(metrics, f)