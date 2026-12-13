import pandas as pd

def compare_csvs(file1_path, file2_path, col_name='answer'):
    df1 = pd.read_csv(file1_path, sep=";", dtype={"chat_id": str})
    df2 = pd.read_csv(file2_path, sep=";", dtype={"chat_id": str})

 
    def count_filled(series):
        return ((series.notna()) & (series != "NONE") & (series != "")).sum()

    filled_1 = count_filled(df1[col_name])
    filled_2 = count_filled(df2[col_name])
    print(f"\nЗаполнено цен  файле 1: {filled_1}\nВ файле 2: {filled_2}")

    merged = df1[['chat_id', col_name]].merge(df2[['chat_id', col_name]], on='chat_id', suffixes=('_old', '_new'))
    mismatches = merged[merged[f'{col_name}_old'] != merged[f'{col_name}_new']]
    
    print(f"\nКоличество несовпадений: {len(mismatches)}")
    


compare_csvs(
    r"answer\answer_rub.csv", 
    r"answer\answer_rub_new.csv"
)