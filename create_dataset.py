import numpy as np
import pandas as pd

np.random.seed(42)

time = np.arange(600)
season = 10*np.sin(time/12)
trend = time * 0.05
noise = np.random.normal(0, 2, 600)

data = pd.DataFrame({
    "time": time,
    "energy": season + trend + noise,
    "temp": 25 + 5*np.sin(time/15) + np.random.normal(0,1,600),
    "humidity": 60 + 10*np.sin(time/20),
    "events": np.random.choice([0,1], size=600),
    "load": 100 + trend + np.random.normal(0,3,600)
})

data.to_csv("dataset.csv", index=False)
print("dataset.csv created!")
