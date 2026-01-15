import pandas as pd

from model import DelayModel

model = DelayModel()
data = pd.read_csv('data/data.csv')
features, target = model.preprocess(data, target_column="delay")
model.fit(features, target)

model._model.save_model('challenge/model.json') 
print("Model saved successfully as challenge/model.json")
