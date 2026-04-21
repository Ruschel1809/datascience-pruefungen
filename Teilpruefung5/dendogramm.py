import numpy as np
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

x = [4, 6, 9, 4, 3, 11, 12 , 6, 10, 12]
y = [22, 18, 25, 16, 16, 24, 24, 22, 21, 21]

data = np.column_stack((x, y)) # statt zip , weil linkage() lieber ein np.ndarray möchte statt einer Python-Liste von Tupeln

# Die Funktion dendrogram() aus scipy.cluster.hierarchy erwartet als Eingabe ein sogenanntes linkage-Matrix-Objekt.
# Dieses Objekt beschreibt die Hierarchie der Clusterbildung, also, welche Punkte/Cluster in welcher Reihenfolge und
# mit welchem Abstand zusammengefasst werden.
w_linked = linkage(data, method='ward')

# Plot Ward Dendogramm
w_ddate=dendrogram(w_linked)
plt.title("Dendrogramm der Punkte - Ward-Verfahren")
plt.xlabel("Datenpunkte")
plt.ylabel("Abstand")
plt.show()

s_linked = linkage(data, method='single', metric='euclidean')

# Plot single Dendogramm
s_ddate=dendrogram(s_linked)
plt.title("Dendrogramm der Punkte - Minimaler Abstand")
plt.xlabel("Datenpunkte")
plt.ylabel("Abstand")
plt.show()

c_linked = linkage(data, method='complete', metric='euclidean')

# Plot complete Dendogramm
c_ddate=dendrogram(c_linked)
plt.title("Dendrogramm der Punkte - Maximaler Abstand")
plt.xlabel("Datenpunkte")
plt.ylabel("Abstand")
plt.show()

a_linked = linkage(data, method='average', metric='euclidean')

# Plot average Dendogramm
a_ddate=dendrogram(a_linked)
plt.title("Dendrogramm der Punkte - Durchschnittlicher Abstand")
plt.xlabel("Datenpunkte")
plt.ylabel("Abstand")
plt.show()


# Plot der tatsächlichen Punkte
plt.figure(figsize=(6, 6))
plt.scatter(x, y, c='blue')

# Punkte nummerieren
for i, (xi, yi) in enumerate(zip(x, y)):
    plt.text(xi + 0.2, yi, str(i), fontsize=9)

plt.title("Streudiagramm der Punkte mit Indizes")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()