import numpy as np
import pandas as pd

data = pd.read_csv("K4.0026_3.5.Ü.01_mnist_data.csv")
data_liste = data.values.tolist()

# Datensatz durchmischen (wichtig für sinnvolle Aufteilung)
np.random.shuffle(data_liste)

# Aufteilen in 80 % des Datensatzes zum Training und 20 % zum Test
anzahl_gesamt = len(data_liste)
anzahl_train = int(anzahl_gesamt * 0.8)

train_data = data_liste[:anzahl_train]
test_data = data_liste[anzahl_train:]

# Trainingsdaten
train_labels = [eintrag[0] for eintrag in train_data]
train_pixels = [eintrag[1:] for eintrag in train_data]

# Testdaten
test_labels = [eintrag[0] for eintrag in test_data]
test_pixels = [eintrag[1:] for eintrag in test_data]

# In NumPy-Arrays umwandeln für bessere Performance
train_pixels = np.asarray(train_pixels, dtype=float)
test_pixels = np.asarray(test_pixels, dtype=float)

# Skalieren
# pixel/ 255 normiert den Pixelwert von 0-255 auf 0-1
# * 0.99 skaliert das Ergebnis auf 0-0.99
# + 0.01 verschiebt es in den Bereich 0.01-1.0
train_pixels = (train_pixels / 255.0) * 0.99 + 0.01
test_pixels = (test_pixels / 255.0) * 0.99 + 0.01

print("Trainingsdaten:", train_pixels.shape)
print("Testdaten:", test_pixels.shape)
print("Skalierter Pixelbereich:", train_pixels.min(), "bis", train_pixels.max())

# drei-schichtiges Neural Network
input_neuron = 784
hidden_neuron = 100
output_neuron = 10
lernrate = 0.3  # wird später im Training verwendet

# Gewichtsmatrizen initialisieren (Zufallswerte gleichverteilt zwischen -0.5 und 0.5) mit der Größe hidden_neuron x input_neuron bzw. output_neuron x hidden_neuron
w_input_hidden = np.random.uniform(-0.5, 0.5, (hidden_neuron, input_neuron))
w_hidden_output = np.random.uniform(-0.5, 0.5, (output_neuron, hidden_neuron))

#Sigmoid-Aktivierungsfunktion für nichtlineare Transformation
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Vorwärtsauswertung
def test(input_v, weights_ih, weights_ho):

    # Umformen Liste in Spaltenvektor
    inputs = np.array(input_v, ndmin=2).T  #2-D Array transponiert

    # Signale zum Hidden Layer
    hidden_inputs = np.dot(weights_ih, inputs) #Berechnung der gewichteten Summe der Eingabewerte für jedes Neuron im Hidden Layer
    hidden_outputs = sigmoid(hidden_inputs) #Anwendung der Aktivierungsfunktion (Sigmoid), um die Ausgabe jedes Neurons im Hidden Layer zu berechnen

    # Signale zum Output Layer
    final_inputs = np.dot(weights_ho, hidden_outputs) # Berechnung der gewichteten Ausgabe aus dem Hidden Layer für jedes Output-Neuron
    final_outputs = sigmoid(final_inputs) #Anwendung der Aktivierungsfunktion, um die finale Ausgabe des Netzwerks zu berechnen

    return final_outputs

# Erstes Element als Eingabe
input_vektor = train_pixels[0]

# Netzwerk testen
output_vektor = test(input_vektor, w_input_hidden, w_hidden_output)

# Ausgabe
print("Output-Vektor:", output_vektor)
print("Vorhergesagte Ziffer:", np.argmax(output_vektor))