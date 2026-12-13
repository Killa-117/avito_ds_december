import pandas as pd
import json
from io import StringIO
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, TrainingArguments, Trainer
from datasets import Dataset

model_name = "DeepPavlov/rubert-base-cased" 
tokenizer = AutoTokenizer.from_pretrained(model_name)

def prepare_dataset(csv_path):
    df = pd.read_csv(csv_path)
    features = []
    
    for i in range(len(df)):
        test = df["payload"][i] 
        df_test = pd.read_json(StringIO(test))
        df_test = df_test[df_test['side'] == False]
        
        if df_test.empty:
            result_text = ""
        else:
            result_text = ' '.join(df_test['text'].dropna().astype(str).str.strip())
        
        target = str(df["target"][i])
        
        if target == "NONE" or result_text == "":
            window_text = result_text[:1000] 
            new_char_start, new_char_end = -1, -1
        else:
            char_start = result_text.find(target)
            if char_start == -1:
                window_text = result_text[:1000]
                new_char_start, new_char_end = -1, -1
            else:
                char_end = char_start + len(target)
                w_start = max(0, char_start - 500)
                w_end = min(len(result_text), char_end + 500)
                window_text = result_text[w_start:w_end]
                new_char_start = char_start - w_start
                new_char_end = char_end - w_start
        
        encoding = tokenizer(
            window_text,
            max_length=512,
            truncation=True,
            padding="max_length",
            return_offsets_mapping=True
        )
        
        if target == "NONE" or new_char_start == -1:
            start_token_idx, end_token_idx = 0, 0
        else:
            start_token_idx, end_token_idx = 0, 0
            for idx, (s_char, e_char) in enumerate(encoding["offset_mapping"]):
                if s_char <= new_char_start < e_char:
                    start_token_idx = idx
                if s_char < new_char_end <= e_char:
                    end_token_idx = idx
                    break
                    
            if end_token_idx == 0:
                start_token_idx, end_token_idx = 0, 0
        
        del encoding["offset_mapping"]
        encoding["start_positions"] = start_token_idx
        encoding["end_positions"] = end_token_idx
        features.append(encoding)
        
    return Dataset.from_list(features)

train_path = r"Данные_для_кандидатов\train.csv"
val_path = r"Данные_для_кандидатов\val.csv"

train_dataset = prepare_dataset(train_path)
val_dataset = prepare_dataset(val_path)

model = AutoModelForQuestionAnswering.from_pretrained(model_name)

training_args = TrainingArguments(
    output_dir="./results_rub",
    learning_rate=2e-5,
    per_device_train_batch_size=8,  
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss", 
    greater_is_better=False,           
    save_total_limit=2,                
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()