import pandas as pd

# Datei einlesen
df = pd.read_csv('K4.0026_1.4.4.Ü.01_dirtydata.csv')
print("\033[42munbereinigte Tabelle\033[0m")
print(df.to_string())

# Mittelwert berechnen
# an dieser Stelle wurde bedingt durch die Reihenfolge der Aufgabenstellung zuerst der
# Mittelwert berechnet, bevor Ausreißserwerte bereinigt wurden, was uU den Mittelwert
# verfälscht.
dauer = df["Dauer"].mean()
kunden = df["Kunden"].mean()
minkauf = df["MinKauf"].mean()
maxkauf = df["MaxKauf"].mean()

# leere Zellen durch Mittelwert ersetzen
# statt df[Spaltenname].fillna(neur_wert, inplace=True), diese Zeile zu einem Warning führt,
# da das undurchsichtige Verhalten (inplace=True wird auf etwas verwendet, das intern
# vielleicht nur eine Kopie ist, nicht das echte Original-DataFrame und somit Änderungen
# nicht garantiert dauerhaft auf das Original wirken von inplace=True ab pandas 3.0
# geändert wird. Die unten stehende Variante ist zukunftssicher und gibt kein Warning.
df["Dauer"] = df["Dauer"].fillna(dauer)
df["Kunden"] = df["Kunden"].fillna(kunden)
df["MinKauf"] =  df["MinKauf"].fillna(minkauf)
df["MaxKauf"] = df["MaxKauf"].fillna(maxkauf)
print("\n\033[42mfehlende Zellen mit Mittelwert gefüllt\033[0m")
print(df.to_string())

# Hochkommas entfernen, um das Parsen zu erleichtern
df["Datum"] = df["Datum"].astype(str).str.replace("'", "")
# gemischte Formate erkenne und alles vereinheitlichen
df["Datum"] = pd.to_datetime(df["Datum"],format='mixed')
# in die ursprüngliche Formatierung wandeln
df["Datum"] = df["Datum"].dt.strftime('%Y/%m/%d')

print("\n\033[42meinheitliches Datumsformat\033[0m")
print(df.to_string())

# Zeilen mit fehlenden Angaben löschen
df.dropna(inplace=True)
print("\n\033[42mZeilen mit fehlenden Einträgen entfernt\033[0m")
print(df.to_string())

# falsche Werte bearbeiten (Datensatz klein, daher händisch)
df.loc[1, "MaxKauf"] = 479.00
df.loc[2, "Kunden"] = 103.0
df.loc[4, "MinKauf"] = 167.0
df.loc[6, "Kunden"] = 161.0
df.loc[6, "MinKauf"] = 136.0
df.loc[7, "Dauer"] = 45.0
df.loc[19, "MaxKauf"] = 323.00

print("\n\033[42mfalsche Werte korrigiert\033[0m")
print(df.to_string())

# Duplikate entfernen
df.drop_duplicates(inplace=True)
print("\n\033[42mDuplikate entfernt\033[0m")
print(df.to_string())