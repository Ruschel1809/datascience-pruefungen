import random

import pandas as pd
from faker import Faker
fake = Faker("de_DE")

# Funktion zum Erzeugen eines einzelnen Nutzerdatensatzes
def generate_user(user_id):
    name = fake.name()
    address = fake.address()
    lat = fake.latitude()
    lon = fake.longitude()

    return {
        "user_id": user_id,
        "name": name,
        "address": address,
        "latitude": lat,
        "longitude": lon,
    }

# eindeutige IDs generieren#
uni_ids = random.sample(range(0,101),10)

# Liste mit Nutzerdaten erstellen
user_data = [generate_user(uid) for uid in uni_ids]

# in DataFrame unmandeln
df = pd.DataFrame(user_data)
df.to_csv("user_data.csv", index=False, encoding="utf-8")
print(df)