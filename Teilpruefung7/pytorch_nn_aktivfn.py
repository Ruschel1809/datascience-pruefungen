# === Recherche zu Aktivierungsfunktionen ===
# Sigmoid:
# nn.Sigmoid()
# Wandelt Werte in Bereich (0, 1) um
# wegen Vanishing Gradient Problem nicht optimal für Hidden Layers
# kann für Klassifikation mit 1 Ausgang sinnvoll sein
#
# LeakyReLU:
# nn.LeakyReLU(negative_slope=0.01)
# wie ReLU, aber lässt kleinen negativen Gradienten durch
# negative_slope gibt an, wie stark negative Eingabewerte durchgelassen werden (f(x) = negative_slope * x, wobei x<0)
#
# PReLU
# nn.PReLU()
# ähnlich wie LeakyReLU, aber das Netzwerk lernt den slope selbst
#
# ELU
# nn.ELU(alpha=1.0)
# ähnlich wie ReLU, aber für negative Werte wird eine Exponentialfunktion angewendet und mit alpha multipliziert

import time
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
import numpy as np

# Timer starten
start = time.time()

#--------------------------------------Daten laden----------------------------------------
xy = np.loadtxt("K4.0026_3.5.Ü.01_mnist_data.csv", delimiter=",", dtype=np.float32, skiprows=1)

# Features und Labels aufteilen
X_features = xy[:, 1:]  # Alle Spalten ab der 2. sind die Features (Pixel)
y_labels = xy[:, [0]] # Erste Spalte ist das Label

# In torch Tensors umwandeln
X_tensor = torch.from_numpy(X_features)
y_tensor = torch.from_numpy(y_labels).long().squeeze()  # squeeze() um 2D -> 1D zu machen

# Dataset erstellen
dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)

# Dataset zufällig in 80% / 20% splitten
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

# Dataloader erstellen
train_loader = DataLoader(dataset=train_dataset, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, shuffle=True)

#--------------------------------------NN-Klasse------------------------------------------
class NN(nn.Module):
    # Ein einfaches Feedforward-Netzwerk mit zwei Hidden Layers (512 Neuronen),
    # Aktivierungsfunktion wird als Parameter übergeben.
    def __init__(self, input_size, output_size, activation_fn):
        super(NN, self).__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(input_size, 512),
            activation_fn,
            nn.Linear(512, 512),
            activation_fn,
            nn.Linear(512, output_size),
        )
    def forward(self, x):
        x = self.flatten(x)
        logits = self.network(x)
        return logits

#---------------------------------------Trainings- und Testfunktion--------------------------
def train_and_evaluate(activation_name, activation_fn):
    print(f"\nAktiviere: {activation_name}")

    model = NN(input_size=784, output_size=10, activation_fn=activation_fn)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.0001)

    # Training
    for epoch in range(5):
        for batch_idx, (data, labels) in enumerate(train_loader):
            labels = labels.type(torch.LongTensor)
            # Daten durchs Netz jagen
            outputs = model(data)
            loss = loss_fn(outputs, labels)

            # Backpropagierung
            optimizer.zero_grad() # bei Beginn jedes Schleifendurchlaufs Gradienten auf 0
            loss.backward()
            optimizer.step() # Gradientenverfahren

    # Testen
    richtige = []
    for data, label in test_loader:

        output = model(data)
        output = output.argmax()

        if label == output:
            richtige.append(1)
        else:
            richtige.append(0)

    performance = sum(richtige) / test_size
    print(f"{activation_name} Genauigkeit: {performance:.4f}")
    return activation_name, performance

#----------------------------------------Aktivierungsfunktionen definieren-------------------
activation_configs = [
    ("ReLU", nn.ReLU()),
    ("Sigmoid", nn.Sigmoid()),
    ("PReLU", nn.PReLU()),
]

#LeakyReLU mit verschiedenen Slopes
leaky_slopes = [0.01, 0.05, 0.1, 0.5]
for slope in leaky_slopes:
    activation_configs.append((f"LeakyReLU(slope={slope})", nn.LeakyReLU(negative_slope=slope)))

# ELU mit verschiedenen alphas
elu_alphas = [0.1, 0.2, 0.3]
for alpha in elu_alphas:
    activation_configs.append((f"ELU(alpha={alpha})", nn.ELU(alpha=alpha)))

#-----------------------------------------Ausführung----------------------------------------

# Ergebnisse speichern
ergebnisse = []

for name, activation_fn in activation_configs:
    ergebnis = train_and_evaluate(name, activation_fn)
    ergebnisse.append(ergebnis)

#-----------------------------------------Zusmmenfassung-----------------------------------------
print("\nGesamtübersicht:")
for name, acc in ergebnisse:
     print(f"Aktivierung: {name}, Genauigkeit: {acc:.4f}")

#------------------------------------------Laufzeit NN--------------------------------------------
end = time.time()
print("Runtime", end-start, " s")

#-------------------------------------------Plot-Ergebnisse---------------------------------------

#Ergebnisse sortieren
ergebnisse_sorted = sorted(ergebnisse, key=lambda x: x[1], reverse=True)
namen = [e[0] for e in ergebnisse_sorted]
genauigkeit = [e[1] for e in ergebnisse_sorted]

#Plot erstellen
plt.figure(figsize=(12,6))
bars = plt.bar(namen, genauigkeit, color="green")

#y-Achse auf berechnete Werte skalieren
min_acc = min(genauigkeit)
max_acc = max(genauigkeit)
padding = 0.02  # etwas Platz oben/unten

plt.ylim(min_acc - padding, max_acc + padding)

plt.xticks(rotation=45, ha="right") # Lesbarkeit verbessern
plt.ylabel("Genauigkeit")
plt.title("Vergleich der Aktivierungsfunktionen")

#Genauigkeit über die Balken schreiben
for bar, acc in zip(bars, genauigkeit):
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.,yval + 0.005, f"{acc:.4f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.show()
