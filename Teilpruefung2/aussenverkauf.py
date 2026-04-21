import math
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt

#TODO: noch mit Input umsetzen, damit beliebige Tabellen genutzt werden können

# Datei einlesen
df1 = pd.read_excel('K4.0026_1.5.C.01_ProjectData.xlsx', sheet_name='Tabellenblatt1')
df2 = pd.read_excel('K4.0026_1.5.C.01_ProjectData.xlsx', sheet_name='Tabellenblatt2')
print(df1.to_string())
print(df2.to_string())

# Werte pro Spalte zählen
column_counts = {}

for col in df1.columns:
    counts = df1[col].value_counts()
    column_counts[col] = list(counts.items())

# Ausgabe Beispiel
print("Häufigkeiten je Spalte:")
for col, values in column_counts.items():
    print(f"{col}: {values}")

# Vergleich von zwei Spalten
def vergleiche_columns(df, col_a, col_b):
    """
        Vergleicht zwei Spalten eines DataFrames und zählt die Häufigkeit der Werte in col_b,
        gruppiert nach den Ausprägungen in col_a.

        Args:
            df (pd.DataFrame): Der DataFrame mit den Daten.
            col_a (str): Name der Spalte mit den Gruppenmerkmalen (z.B. Wetter).
            col_b (str): Name der Zielspalte (z.B. Entscheidung).

        Returns:
            dict: Dictionary mit den Werten aus col_a als Keys und Listen von (Wert, Häufigkeit) aus col_b als Values.
        """
    result = defaultdict(list) # statt klobigem if-else Konstrukt, falls key noch nicht vorhanden -> vermeidet KeyError
    unique_a = df[col_a].unique()

    for val_a in unique_a:
        subset = df[df[col_a] == val_a]
        counts_b = subset[col_b].value_counts()
        result[val_a] = list(counts_b.items())

    return dict(result)

def entropie(counts: list[int]) -> float:
    """
    Berechnet die Entropie für eine gegebene Verteilung von Klassenhäufigkeiten.

    Args:
        counts (list[int]): Liste der Häufigkeiten je Klasse.

    Returns:
        float: Entropiewert.
    """
    total = sum(counts)
    if total == 0:
        return 0
    ent = 0
    for count in counts:
        if count == 0:
            continue  # 0 * log(0) soll 0 sein
        p = count / total
        ent -= p * math.log2(p)
    return ent


def feature_entropie(feature_dict):
    """
    Berechnet die gewichtete mittlere Entropie eines Features
    (z.B. zur Berechnung des Informationsgewinns).

    Args:
        feature_dict (dict): Dictionary mit Feature-Werten als Keys und Listen von (Klasse, Häufigkeit) als Values.

    Returns:
        float: Gewichtete Entropie des Features.
    """
    total_instances = sum(sum(vals for _, vals in entries) for entries in feature_dict.values())
    entropie_gewichtet = 0

    for feature_value, class_counts in feature_dict.items():
        counts_only = [count for _, count in class_counts]
        subset_size = sum(counts_only)
        ent = entropie(counts_only)
        verteilung = subset_size / total_instances
        entropie_gewichtet += verteilung * ent
        print(f"\n{feature_value}: Entropie = {ent:.3f}, Gewicht = {verteilung:.3f}")

    return entropie_gewichtet

# Nutzer wählt die Spalten
col_aussicht = "Wetteraussicht"
col_temp = "Temperaturkategorie"
col_luft = "Luftfeuchtigkeit"
col_wind = "Windstärke"
col_de = 'Draussen Essen'

vergleich_aussicht = vergleiche_columns(df1, col_aussicht, col_de)
vergleich_temp = vergleiche_columns(df1, col_temp, col_de)
vergleich_luft = vergleiche_columns(df1, col_luft, col_de)
vergleich_wind = vergleiche_columns(df1, col_wind, col_de)

# Ausgabe des Vergleichs
print(f"\nVergleich: '{col_aussicht}' vs. '{col_de}'")
for val_a, val_b_list in vergleich_aussicht.items():
    print(f"{val_a}: {val_b_list}")
print(f"\nVergleich: '{col_temp}' vs. '{col_de}'")
for val_a, val_b_list in vergleich_temp.items():
    print(f"{val_a}: {val_b_list}")
print(f"\nVergleich: '{col_luft}' vs. '{col_de}'")
for val_a, val_b_list in vergleich_luft.items():
    print(f"{val_a}: {val_b_list}")
print(f"\nVergleich: '{col_wind}' vs. '{col_de}'")
for val_a, val_b_list in vergleich_wind.items():
    print(f"{val_a}: {val_b_list}")

entropie_aussicht = feature_entropie(vergleich_aussicht)
entropie_temp = feature_entropie(vergleich_temp)
entropie_luft = feature_entropie(vergleich_luft)
entropie_wind = feature_entropie(vergleich_wind)
gesamt_entropie = entropie([count for _, count in column_counts["Draussen Essen"]])

print(f"\nInformationsgewinn für {col_aussicht}: {gesamt_entropie - entropie_aussicht:.3f}")
print(f"Informationsgewinn für {col_temp}: {gesamt_entropie - entropie_temp:.3f}")
print(f"Informationsgewinn für {col_luft}: {gesamt_entropie - entropie_luft:.3f}")
print(f"Informationsgewinn für {col_wind}: {gesamt_entropie - entropie_wind:.3f}")


# ------------------------------------- Tabellenblatt 2-------------------------------------------------
# 2. Windgeschwindigkeit kategorisieren
def kategorisiere_wind(w):
    """
    Kategorisiert die Windgeschwindigkeit in feste Intervalle.

    Args:
        w (float oder int): Windgeschwindigkeit in km/h.

    Returns:
        str: Kategorie ('1-5 km/h', '6-11 km/h', '12-19 km/h').
    """
    if w <= 5:
        return "1-5 km/h"
    elif w <= 11:
        return "6-11 km/h"
    else:
        return "12-19 km/h"

# 3. Temperatur kategorisieren
def kategorisiere_temp(t):
    """
    Kategorisiert eine Temperatur in 'kalt', 'mild' oder 'heiss'.

    Args:
        t (float oder int): Temperaturwert.

    Returns:
        str: Temperaturkategorie.
    """
    if t < 18:
        return "kalt"
    elif t > 28:
        return "heiss"
    else:
        return "mild"

# 4. Luftfeuchtigkeit kategorisieren
def kategorisiere_luft(l):
    """
    Kategorisiert Luftfeuchtigkeit als 'hoch' oder 'niedrig'.

    Args:
        l (float oder int): Luftfeuchtigkeitswert.

    Returns:
        str: Kategorie ('hoch' oder 'niedrig').
    """
    return "hoch" if l > 5 else "niedrig"

# 5. Neue Spalten in den DataFrame schreiben
df2["Wind-Kategorie"] = df2["Windgeschwindigkeit"].apply(kategorisiere_wind) # wende kategorisiere_wind auf alle Werte in Spalte (Series) Windgeschwindigkeit an
df2["Temperatur-Kategorie"] = df2["Temperatur"].apply(kategorisiere_temp) # wende kategorisiere_temp auf alle Werte in Spalte (Series) Temperatur an
df2["Luftfeuchtigkeit-Kategorie"] = df2["Luftfeuchtigkeit"].apply(kategorisiere_luft) # wende kategorisiere_luft auf alle Werte in Spalte (Series) Luftfeuchtigkeit an

# Ausgabe
print("\n",df2[["Temperatur", "Temperatur-Kategorie",
          "Luftfeuchtigkeit", "Luftfeuchtigkeit-Kategorie",
          "Windgeschwindigkeit", "Wind-Kategorie",
          "Aussenverkauf"]].head())

#  speichern
df2.to_excel("kategorisierte_daten.xlsx", index=False)

# Informationsgewinn

col_temp_kat = "Temperatur-Kategorie"
col_luft_kat = "Luftfeuchtigkeit-Kategorie"
col_wind_kat = "Wind-Kategorie"
col_av = 'Aussenverkauf'

vergleich_temp_kat = vergleiche_columns(df2, col_temp_kat, col_av)
vergleich_luft_kat = vergleiche_columns(df2, col_luft_kat, col_av)
vergleich_wind_kat = vergleiche_columns(df2, col_wind_kat, col_av)

# Ausgabe des Vergleichs
print(f"\nVergleich: '{col_temp_kat}' vs. '{col_av}'")
for val_a, val_b_list in vergleich_temp_kat.items():
    print(f"{val_a}: {val_b_list}")
print(f"\nVergleich: '{col_luft_kat}' vs. '{col_av}'")
for val_a, val_b_list in vergleich_luft_kat.items():
    print(f"{val_a}: {val_b_list}")
print(f"\nVergleich: '{col_wind_kat}' vs. '{col_av}'")
for val_a, val_b_list in vergleich_wind_kat.items():
    print(f"{val_a}: {val_b_list}")

entropie_temp_kat = feature_entropie(vergleich_temp_kat)
entropie_luft_kat = feature_entropie(vergleich_luft_kat)
entropie_wind_kat = feature_entropie(vergleich_wind_kat)
gesamt_entropie_av = entropie(df2["Aussenverkauf"].value_counts().tolist()) # ich habe keine Liste mit den gezählten Einträgen angelegt für Tabelle 2

print(f"Informationsgewinn für {col_temp_kat}: {gesamt_entropie_av - entropie_temp_kat:.3f}")
print(f"Informationsgewinn für {col_luft_kat}: {gesamt_entropie_av - entropie_luft_kat:.3f}")
print(f"Informationsgewinn für {col_wind_kat}: {gesamt_entropie_av - entropie_wind_kat:.3f}")

# Mittelwert für numerische Features
feature_num_spalten =  ["Temperatur", "Luftfeuchtigkeit", "Windgeschwindigkeit"]
mittelwert = df2[feature_num_spalten].mean()
median = df2[feature_num_spalten].median()
std = df2[feature_num_spalten].std()

print("\nMittelwert")
print(mittelwert.to_frame(name="Mittelwert")) # damit dtype: float64 aus pandas nicht mit ausgegeben wird
print("\nMedian")
print(median.to_frame(name="Median")) # damit dtype: float64 aus pandas nicht mit ausgegeben wird
print("\nStandardabweichung")
print(std.to_frame(name="Standardabweichung")) # damit dtype: float64 aus pandas nicht mit ausgegeben wird

# Korrelation und Kovarianz-Matrix initialisieren
korrelations_matrix = pd.DataFrame(index=feature_num_spalten, columns=feature_num_spalten)
kovarianz_matrix = pd.DataFrame(index=feature_num_spalten, columns=feature_num_spalten)

# Berechnen
for col1 in feature_num_spalten:
    for col2 in feature_num_spalten:
        kovarianz_matrix.loc[col1, col2] = df2[col1].cov(df2[col2])
        korrelations_matrix.loc[col1, col2] = df2[col1].corr(df2[col2])

# Runden für schöne Darstellung
korrelations_matrix = korrelations_matrix.astype(float).round(3)
kovarianz_matrix = kovarianz_matrix.astype(float).round(3)

# Ausgabe
print("\nKovarianzmatrix:")
print(kovarianz_matrix)

print("\nKorrelationsmatrix:")
print(korrelations_matrix)

# ------------------------------------Plots - nur zum Spaß-----------------------------------------
# Häufigkeiten für 'Draussen Essen'
# essen_counts = df1['Draussen Essen'].value_counts()
#
# plt.figure(figsize=(5, 4))
# essen_counts.plot(kind='bar', color='skyblue')
# plt.title("Häufigkeit: Draussen Essen")
# plt.xlabel("Entscheidung")
# plt.ylabel("Anzahl")
# plt.grid(axis='y', linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.show()
#
#
# def plot_feature_vergleich(vergleichergebnis, feature_name, ziel_name):
#     """
#     Erstellt ein gestapeltes Balkendiagramm für ein Feature im Vergleich zur Zielvariable.
#
#     Args:
#         vergleichergebnis (dict): Ausgabe von vergleiche_columns().
#         feature_name (str): Name des untersuchten Features.
#         ziel_name (str): Name der Zielvariable.
#     """
#     # In eine Liste von Zeilen umwandeln
#     rows = []
#     for feature_val, ziel_liste in vergleichergebnis.items():
#         for ziel_val, count in ziel_liste:
#             rows.append({feature_name: feature_val, ziel_name: ziel_val, "Anzahl": count})
#
#     df_plot = pd.DataFrame(rows)
#
#     # Pivotieren für gestapeltes Balkendiagramm
#     df_pivot = df_plot.pivot(index=feature_name, columns=ziel_name, values="Anzahl").fillna(0)
#
#     # Plot
#     df_pivot.plot(kind='bar', stacked=True, colormap='tab10', figsize=(8, 5))
#     plt.title(f"{feature_name} vs. {ziel_name}")
#     plt.xlabel(feature_name)
#     plt.ylabel("Anzahl")
#     plt.legend(title=ziel_name)
#     plt.grid(axis='y', linestyle='--', alpha=0.7)
#     plt.tight_layout()
#     plt.show()
#
# # Aufrufe
# plot_feature_vergleich(vergleich_aussicht, col_aussicht, col_de)
# plot_feature_vergleich(vergleich_temp, col_temp, col_de)
# plot_feature_vergleich(vergleich_luft, col_luft, col_de)
# plot_feature_vergleich(vergleich_wind, col_wind, col_de)
#
# # Informationsgewinn für Tabelle 1
# info_gains = {
#     col_aussicht: gesamt_entropie - entropie_aussicht,
#     col_temp: gesamt_entropie - entropie_temp,
#     col_luft: gesamt_entropie - entropie_luft,
#     col_wind: gesamt_entropie - entropie_wind
# }
#
# plt.figure(figsize=(7, 5))
# plt.bar(info_gains.keys(), info_gains.values(), color='green')
# plt.title("Informationsgewinn pro Feature (Tabelle 1)")
# plt.ylabel("Informationsgewinn")
# plt.xlabel("Feature")
# plt.grid(axis='y', linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.show()
#
# # Informationsgewinn für Tabelle 2
# info_gains2 = {
#     col_temp_kat: gesamt_entropie_av - entropie_temp_kat,
#     col_luft_kat: gesamt_entropie_av - entropie_luft_kat,
#     col_wind_kat: gesamt_entropie_av - entropie_wind_kat
# }
#
# plt.figure(figsize=(7, 5))
# plt.bar(info_gains2.keys(), info_gains2.values(), color='coral')
# plt.title("Informationsgewinn pro Feature (Tabelle 2)")
# plt.ylabel("Informationsgewinn")
# plt.xlabel("Feature")
# plt.grid(axis='y', linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.show()