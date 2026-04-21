import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, make_scorer

# Beispiel-Daten generieren (du kannst hier deine eigenen X und y einsetzen)
np.random.seed(0)
X = np.sort(5 * np.random.rand(100, 1), axis=0)
y = np.sin(X).ravel() + np.random.normal(0, 0.1, X.shape[0])

# Parameter
max_degree = 4  # bis zu Grad 4
k = 5  # 5-fache Kreuzvalidierung

# Fehlerfunktion (negativer MSE, weil cross_val_score standardmäßig Maximiere annimmt)
scorer = make_scorer(mean_squared_error, greater_is_better=False)

print(f"{'Grad':<5} | {'MSE (Mittelwert)':<20} | {'MSE (Std-Abw.)':<20}")
print("-" * 50)

for degree in range(1, max_degree + 1):
    # Polynomeigenschaften erzeugen
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)

    # Modell
    model = LinearRegression()

    # k-fache Kreuzvalidierung
    kf = KFold(n_splits=k, shuffle=True, random_state=1)
    scores = cross_val_score(model, X_poly, y, cv=kf, scoring=scorer)

    # Ergebnisse
    mse_mean = -np.mean(scores)
    mse_std = np.std(scores)

    print(f"{degree:<5} | {mse_mean:<20.4f} | {mse_std:<20.4f}")