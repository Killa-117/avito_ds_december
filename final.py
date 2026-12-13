import pandas as pd
import json
import torch
import re
from io import StringIO
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from tqdm import tqdm

model_path = r"\avito2\results_rub\checkpoint-12425"
tokenizer_name = "DeepPavlov/rubert-base-cased"

tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_path)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

#  Проходка 
def predict_span(text):
    inputs = tokenizer(text, max_length=512, truncation=True, return_tensors="pt", return_offsets_mapping=True)
    offset_mapping = inputs.pop("offset_mapping")[0]
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]
    
    best_s, best_e, max_score = 0, 0, -float('inf')
    for s in range(len(start_logits)):
        for e in range(s, min(s + 40, len(end_logits))):
            score = start_logits[s] + end_logits[e]
            if score > max_score:
                max_score = score
                best_s, best_e = s, e
                
    if best_s == 0 or max_score < 0:
        return "NONE"
        
    s_char = offset_mapping[best_s][0].item()
    e_char = offset_mapping[best_e][1].item()
    return text[s_char:e_char].strip()

 
#Два словаря нужно выбрать 1 и сравнить с решением которое уже загружено мб есть ссмысл 
def extract_max_price(text_span):
    if text_span == "NONE" or not text_span.strip():
        return "NONE"
        
    matches = re.findall(r'\d+[\d\s.,]*\s*(?:к|k|тыс|тысяч|тр|руб|р|млн|миллион|лям|лимон|млрд|миллиард)?', text_span, flags=re.IGNORECASE)
    
    if not matches:
        return text_span
        
    def parse_num(s):
        s_lower = s.lower().replace(' ', '').replace(',', '.')
        mult = 1
        
        # Мультипликаторы (в порядке убывания, чтобы млрд не сработал как р)
        if any(x in s_lower for x in ['млрд', 'миллиард', 'лярд']):
            mult = 1000000000
        elif any(x in s_lower for x in ['млн', 'миллион', 'лям', 'лимон']):
            mult = 1000000
        elif any(x in s_lower for x in ['к', 'k', 'тыс', 'тр']):
            mult = 1000
            
        nums = re.findall(r'\d+\.?\d*', s_lower)
        return float(nums[0]) * mult if nums else 0

    matches.sort(key=parse_num)
    return matches[-1].strip()

#  Фиксы фицксы фиксы фиксы 1:пофиксиить обрезание слов , 2: пофиксить проблемы буквенных обозначений, 3: пофиксить букву р
# EУбрал дубил
def post_process_currency(original_text, answer):
    if answer == "NONE" or not answer.strip() or not re.search(r'\d', answer):
        return "NONE"

    idx = original_text.find(answer)
    if idx == -1:
        return answer

    end_idx = idx + len(answer)

    # Пофиксить ообрезание слов 
    if end_idx > 0 and original_text[end_idx-1].isalpha():
        while end_idx < len(original_text) and original_text[end_idx].isalpha():
            end_idx += 1

    # Список словесных обозначений для выбора макс цены.  Так то костыль  но ладно
    # Фикс буквы р
    spaced_patterns = [
        r'₽', r'\$', r'€',
        r'миллиард[а-я]*', r'миллион[а-я]*', r'милион[а-я]*',
        r'тысяч[а-я]*', r'млрд\.?', r'млн\.?',
        r'рублей', r'рубля', r'рубль', r'руб\.?',
        r'тыс\.?', r'тр\.?', r'р\.?', r'к\.?',
        r'лям[а-я]*', r'лимон[а-я]*', r'косар[а-я]*' # Перенес 
    ]

    changed = True
    while changed:
        changed = False
        rest = original_text[end_idx:]
        for pat in spaced_patterns:
            # защищает от р в слове
            m = re.match(r'^(\s*\.?\s*)(' + pat + r')(?![а-яa-z])', rest, flags=re.IGNORECASE)
            if m:
                end_idx += m.end()
                changed = True
                break

    return original_text[idx:end_idx].strip()

# 
test_path = r"avito2\Данные_для_кандидатов\test.csv" 
df_test = pd.read_csv(test_path, dtype={"chat_id": str})
answers = []

#Каскад
for i in tqdm(range(len(df_test))):
    payload = df_test["payload"][i] 
    df_chat = pd.read_json(StringIO(payload))
    df_chat = df_chat[df_chat['side']==False]
    
    if df_chat.empty:
        answers.append("NONE")
        continue
        
    result_text = ' '.join(df_chat['text'].dropna().astype(str).str.strip())
    
    current_text = result_text[:1000]
    answer = predict_span(current_text)
    
    # КАСКАДНЫЙ ПРОХОД
    for _ in range(3):
        if answer == "NONE" or len(answer) < 40:
            break
        current_text = answer
        answer = predict_span(current_text)
        
    final_answer = extract_max_price(answer)
    final_answer = post_process_currency(result_text, final_answer)
    answers.append(final_answer)

df_test["answer"] = answers
df_test.to_csv(r"answer\answer_rub.csv", index=False, sep=";", encoding="utf-8-sig")

 