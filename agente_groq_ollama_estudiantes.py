'''
    export GROQ_API_KEY=""
    echo $GROQ_API_KEY;

    pip install groq

    Enlace: https://console.groq.com/docs/quickstart
    
'''

import os
from groq import Groq

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)



# System Prompt
system_prompt = """
Eres un asistente experto en programación.
Responde de manera clara, técnica y concisa.
Cuando proporciones código, utiliza Python y explica brevemente su funcionamiento.
"""

prompt = "Escribe un script básico en Python para calcular la media de una lista."

chat_completion = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ],
    temperature=0.3,
    max_tokens=300,
)

print(chat_completion.choices[0].message.content)