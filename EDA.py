##
import pandas as pd
import data_profiling
from train_functions import clean_data

df = pd.read_csv('train.csv', sep=';')

df = clean_data(df, False)
##
profile = data_profiling.ProfileReport(df, title="EDA_Report_train", minimal=True)

profile.to_file("EDA_Report_train.html")
