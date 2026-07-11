import pandas as pd
import kagglehub


def get_data():
    path = kagglehub.dataset_download("mujtabamatin/air-quality-and-pollution-assessment")
    df = pd.read_csv(path + "/updated_pollution_dataset.csv")

    df.to_csv("../data/row/data.csv", index=False)
