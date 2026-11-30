import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


MODEL_FILE = "model.pkl" #Capital letters just to denote a constant
PIPLINE_FILE = "pipline.pkl"


def build_pipline(num_attribs,cat_attribs):
    num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
    ])

    # 7. making catagorica pipeline

    cat_pipeline = Pipeline([
        ("onehotencoder",OneHotEncoder(handle_unknown="ignore"))
    ])


    # 8. construct the full pipeline

    full_pipeline = ColumnTransformer([
        ("num",num_pipeline,num_attribs),
        ("cat",cat_pipeline,cat_attribs)
    ])

    return full_pipeline


if not os.path.exists(MODEL_FILE):
    # let's Train The Model cuz model file doesn't exist!
    # 1. Load The Dataset

    housing = pd.read_csv("housing.csv")

    # 2. Create A Stratified Test Set

    housing["income_cat"] = pd.cut(housing["median_income"],bins = [0,1.5,3.0,4.5,6.0, np.inf],labels = [1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    for train_index , test_index in split.split(housing , housing["income_cat"]):
        housing.loc[test_index].drop("income_cat", axis = 1).to_csv("input.csv",index = False)
        housing = housing.loc[train_index].drop("income_cat", axis = 1)

        
    housing_labels = housing['median_house_value'].copy()
    housing_features = housing.drop("median_house_value",axis = 1)  

    num_attribs = housing_features.drop("ocean_proximity",axis = 1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipline(num_attribs,cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)
    
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared,housing_labels)


    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPLINE_FILE)
    print("YAY! Model Is Trained!, cONGRATS!")
  
else:
    # lET'S DO INFERENCE!
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPLINE_FILE)

    input_dta = pd.read_csv("input.csv")
    transfromed_input = pipeline.transform(input_dta)
    predictions = model.predict(transfromed_input)
    input_dta["median_house_value"] = predictions

    input_dta.to_csv("output.csv",index=False)
    print("Inference Completed! Output File -> output.csv")