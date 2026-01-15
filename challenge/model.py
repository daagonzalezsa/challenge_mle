from datetime import datetime
import os
import pandas as pd
import numpy as np
import xgboost as xgb

from typing import Tuple, Union, List, cast, Optional

class DelayModel:

    def __init__(
        self
    ):
        self._model = xgb.XGBClassifier()
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'model.json')
        
        if os.path.exists(model_path):
            try:
                self._model.load_model(model_path)
                print(f"Successfully loaded model from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print(f"Warning: No model found at {model_path}. Starting untrained.")
        
    def preprocess(
        self,
        data: pd.DataFrame,
        target_column: str | None = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame:
        """
        Prepare raw data for training or predict.

        Args:
            data (pd.DataFrame): raw data.
            target_column (str, optional): if set, the target is returned.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: features and target.
            or
            pd.DataFrame: features.
        """
        threshold_in_minutes = 15
        def get_min_diff(data):
            fecha_o = datetime.strptime(data['Fecha-O'], '%Y-%m-%d %H:%M:%S')
            fecha_i = datetime.strptime(data['Fecha-I'], '%Y-%m-%d %H:%M:%S')
            min_diff = ((fecha_o - fecha_i).total_seconds())/60
            return min_diff
        
        top_10_features = [
            "OPERA_Latin American Wings", 
            "MES_7",
            "MES_10",
            "OPERA_Grupo LATAM",
            "MES_12",
            "TIPOVUELO_I",
            "MES_4",
            "MES_11",
            "OPERA_Sky Airline",
            "OPERA_Copa Air"
        ]
        
        if target_column:
        
            data['min_diff'] = data.apply(get_min_diff, axis = 1)
            data['delay'] = np.where(data['min_diff'] > threshold_in_minutes, 1, 0)
            
            features = pd.concat([
                pd.get_dummies(data['OPERA'], prefix = 'OPERA'),
                pd.get_dummies(data['TIPOVUELO'], prefix = 'TIPOVUELO'), 
                pd.get_dummies(data['MES'], prefix = 'MES')], 
                axis = 1
            )
        
            features = features[top_10_features]
            
            target = data[[target_column]]
            return (features, target)
        else:
            
            features = pd.concat([
                pd.get_dummies(data['OPERA'], prefix = 'OPERA'),
                pd.get_dummies(data['TIPOVUELO'], prefix = 'TIPOVUELO'), 
                pd.get_dummies(data['MES'], prefix = 'MES')], 
                axis = 1
            )
            try:
                features = features[top_10_features]
            except:
                pass
            
            return features

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame
    ) -> None:
        """
        Fit model with preprocessed data.

        Args:
            features (pd.DataFrame): preprocessed data.
            target (pd.DataFrame): target.
        """
        
        y_train = cast(pd.Series, target.squeeze())
        n_y0 = len(y_train[y_train == 0])
        n_y1 = len(y_train[y_train == 1])
        scale = n_y0/n_y1
        
        self._model = xgb.XGBClassifier(
            random_state=1, 
            learning_rate=0.01, 
            scale_pos_weight = scale
            )
        self._model.fit(features, y_train)
        return 

    def predict(
        self,
        features: pd.DataFrame
    ) -> List[int]:
        """
        Predict delays for new flights.

        Args:
            features (pd.DataFrame): preprocessed data.
        
        Returns:
            (List[int]): predicted targets.
        """
        top_10_features = [
            "OPERA_Latin American Wings", "MES_7", "MES_10",
            "OPERA_Grupo LATAM", "MES_12", "TIPOVUELO_I",
            "MES_4", "MES_11", "OPERA_Sky Airline", "OPERA_Copa Air"
        ]
        
        for col in top_10_features:
            if col not in features.columns:
                features[col] = 0
       
        features = features[top_10_features]

        predictions = self._model.predict(features)
        return predictions.tolist()