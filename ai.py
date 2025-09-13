from mistralai import Mistral
import os
import dotenv
import asyncio

dotenv.load_dotenv()

API_KEY = os.getenv("API_KEY", "")

async def main(text: str):
    async with Mistral(api_key=API_KEY) as mistral:
        answer = await mistral.chat.complete_async(model="mistral-small-latest", messages=[
            {
                "content": f"можешь убрать лишнее из этото текста, чтобы он выглядел дельно: {text}. В качестве ответа напиши исправленный текст без каких-либо комментариев",
                "role": "user"
            }
        ], stream=False)

    return list(answer)[5][1][0].message.content
