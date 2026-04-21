from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt

# Daten generieren Versuch 1
from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=1.2, random_state=42)

# # Daten generieren Versuch 2
# from sklearn.datasets import load_iris
# data = load_iris()
# X = data.data

# # Daten generieren Versuch 3
# from sklearn.datasets import make_moons # -> zwei sichelförmige Cluster, die nicht linear trennbar sind, sehr lustig um zu sehen, wie es aussieht, wenn es nicht funktioniert
# X, y = make_moons(n_samples=300, noise=0.1, random_state=42)

# # Daten generieren Versuch 4
# # Zufällige Reproduzierbarkeit, 42 weil es lustig ist
# np.random.seed(42)
#
# # Cluster-Zentren definieren
# zentren = [(2, 2), (8, 3), (3, 7)]
# anzahl_punkte_im_cluster = 100
# cluster_std = 0.8  # Standardabweichung
#
# # Punkte generieren
# data = []
# for zx, zy in zentren:
#     x = np.random.normal(zx, cluster_std, anzahl_punkte_im_cluster)
#     y = np.random.normal(zy, cluster_std, anzahl_punkte_im_cluster)
#     cluster_punkte = np.column_stack((x, y)) # statt zip-Funktion, erzeugt NumPy Array, ist schneller für große Datenmengen
#     data.append(cluster_punkte)
#
# # Alle Punkte in einem Array zeilenweise
# X = np.vstack(data)

# Plot zur Visualisierung der generierten daten
plt.scatter(X[:, 0], X[:, 1], s=20)
plt.title("Generierte Cluster-Daten für k-Means")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()

inertia = []
for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42).fit(X) # random_state für Reproduzierbarkeit der Ergebnisse; 42, weil es lustig ist
    inertia.append(kmeans.inertia_)

# Inertia vs. Anzahl Cluster plotten
plt.figure()
plt.plot(range(1, 11), inertia, marker='o')
plt.title('Schauen wir uns den Ellenbogen an ;)')
plt.xlabel('Anzahl der Cluster (k)')
plt.ylabel('Inertia')
plt.grid(True)
plt.show()

