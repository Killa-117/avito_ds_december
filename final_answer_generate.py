import pandas as pd
import csv

df = pd.read_csv(r"answer\answer_rub.csv", sep=";", dtype={"chat_id": str})

new = df[["chat_id", "answer"]].rename(columns={"answer": "target_price"})

new["target_price"] = new["target_price"].fillna("NONE").astype(str).str.strip().replace("", "NONE")


new.to_csv("answer.csv",sep=",",encoding="utf-8",          index=False,quoting=csv.QUOTE_MINIMAL,  lineterminator="\n")

