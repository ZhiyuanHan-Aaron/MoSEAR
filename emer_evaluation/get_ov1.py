import openai
import pandas as pd
import csv
import time

from openai import OpenAI

API_KEYS = "sk-"

client = OpenAI(api_key=API_KEYS)

"""
    Please analyze the input multimodal emotion description and output the most relevant emotional keywords related to the description. 
    List no more than 5 individual emotional keywords in singular form (e.g., 'fear', 'anxiety', 'anger'). Output the result in a list format, such as: ['fear', 'anxiety', 'nervous', 'anger'].
    Do not output anything other than that, and do not reject the response or output an empty list.
    Input: {text}
    Output:
    
    Please assume the role of an expert in the field of emotions. We provide clues that may be related to the emotions of the characters. Based on the provided clues, please identify the emotional states of the main characters. 
    Please separate different emotional categories with commas and output only the clearly identifiable emotional categories in a list format. Do not output empty lists.
    for example: ['furrowed', 'annoyance', 'angry']
    Input: {text}
    Output:
    """

input_file = ''  #reasoning csv file
output_file = ''  #open-ended emotion words csv file

df = pd.read_csv(input_file)

def analyze_emotion(text):
    prompt = f"""
    Please assume the role of an expert in the field of emotions. We provide clues that may be related to the emotions of the characters. Based on the provided clues, please identify the emotional states of the main characters. 
    Please separate different emotional categories with commas and output only the clearly identifiable emotional categories in a list format. Do not output empty lists.
    for example: ['furrowed', 'annoyance', 'angry']
    Input: {text}
    Output:
    """
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo-16k-0613",
            messages=[
                {"role": "system", "content": "You are an emotion analysis expert."},
                {"role": "user", "content": prompt}
            ],
        )
        emotions = response.choices[0].message.content.strip()
        return emotions
    except Exception as e:
        print(f"Error processing text: {e}")
        return ""

results = []

for index, row in df.iterrows():
    try:
        name = row['names']
        eng_reasons = row['eng_reasons']
        
        print(f"Processing: {name} - {eng_reasons[:50]}...")

        emotions = analyze_emotion(eng_reasons)
        
        if not emotions:
            print(f"No emotion detected for: {name}")
            emotions = ""
        
        results.append({'name': name, 'openset': emotions})
        
    except Exception as e:
        print(f"Error processing row {index}: {e}")
        continue

output_df = pd.DataFrame(results)

output_df.to_csv(output_file, index=False, quoting=csv.QUOTE_NONNUMERIC)

print(f"emotion saved to {output_file}")
