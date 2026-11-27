import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
from NeuralNetworkTools import *


# def plot_prediction(train_x,
#                     train_y,
#                     test_x,
#                     test_y,
#                     predictions_y = None):
#     plt.figure()
#     plt.scatter(train_x, train_y, c = "b", s = 4, label = "Training")
#     plt.scatter(test_x, test_y, c = "g", s = 4, label = "Test")

#     if predictions_y is not None:
#         plt.scatter(test_x, predictions_y, c = "r", s = 4, label = "Prediction")
#     plt.legend()

#     plt.show()

f_x = lambda x: np.sin(x) + 1/2 * np.cos(2 * x) - np.cos(3 * x) 
Ni = 1000


# region Erstelle Daten

start = -np.pi
end = np.pi
step = (end-start) / Ni

X = torch.arange(start, end, step).unsqueeze(dim=1) # Adds an extra Dimension
Y = f_x(X).float()
#endregion

# region Aufteilen in Trainingsdaten und Testdaten

from torch.utils.data import random_split

dataset = torch.utils.data.TensorDataset(X, Y)

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

X_train, y_train = train_dataset[:]
X_test, y_test = test_dataset[:]
# endregion

model_1_1616_1 = Network_Class(1,[16,16],1)()

with torch.inference_mode():
    y_preds = model_1_1616_1(X_test)
Mehrere_Datenreihen_ein_Plot([[X_train,y_train],[X_test,y_test], [X_test,y_preds]], 
                             fmtp= "o",
                             linewidth= 1)

# Loss Function
loss_fn = nn.MSELoss()

# optimizer

optimizer = torch.optim.Adam(params=model_1_1616_1.parameters(),
                            lr = 0.01) # learning rate 

hist = Trainings_Testing_Loop(1000, 
                       model_1_1616_1,
                       X_train,
                       y_train,
                       loss_fn,
                       optimizer)

with torch.inference_mode():
    y_preds = model_1_1616_1(X_test)
Mehrere_Datenreihen_ein_Plot([[X_train,y_train],[X_test,y_test], [X_test,y_preds]], fmtp= "o")

plot_training_history(hist, new_figure= True)
plt.show()

