import httpx

from config import (
    BASE_URL,
    MODEL,
    REQUEST_TIMEOUT,
    TEMPERATURE,
    CONTEXT_WINDOW,
    MAX_OUTPUT_TOKENS
)


# Constants
BASE_URL = "http://localhost:11434/api"
MODEL = "nemotron-3-nano:4b-q4_K_M"
def main() -> None:
    messages = [
        {"role": "system", "content": "You are a senior software engineer."}
    ]

    while True:
        user_input = input("\nEnter your prompt: ").strip()

        if user_input.lower() == "exit":
            break

        if user_input.lower() == "clear":
            messages = messages[:1]
            print("Messages cleared.")
            continue

        try:
            user_message = {"role": "user", "content": user_input}

            chat_data = generate_response(messages + [user_message])

            messages.append(user_message)
            messages.append({
                "role": "assistant",
                "content": chat_data["message"]["content"]
            })

            display_response(chat_data)
            print(f"Conversation length: {len(messages)} messages")
            print(f"Prompt tokens: {chat_data['prompt_eval_count']}")

        except httpx.HTTPStatusError as e:
            print(f"HTTP error: {e.response.status_code}")

        except httpx.RequestError as e:
            print(f"Connection error: {e}")


def get_ollama_version()-> str:
    response = httpx.get(f"{BASE_URL}/version") 
    response.raise_for_status()
    return response.json()["version"]

def generate_response(messages: list[dict]) -> dict:
    payload = {
    "model": MODEL,
    "messages": messages,
    "stream": False,
    "options": {
        "temperature": TEMPERATURE,
        "num_ctx": CONTEXT_WINDOW,
        "num_predict": MAX_OUTPUT_TOKENS
    }
}

    response = httpx.post(f"{BASE_URL}/chat",json=payload,timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    return response.json()


def display_response(chat_data: dict)-> None:
    model = chat_data["model"]
    content = chat_data["message"]["content"]

    eval_count = chat_data["eval_count"]
    eval_duration = chat_data["eval_duration"] / 1e9
    prompt_eval_duration = chat_data["prompt_eval_duration"] / 1e9
    total_duration = chat_data["total_duration"] / 1e9
    load_duration = chat_data["load_duration"] / 1e9

    tokens_per_second = eval_count / eval_duration if eval_duration else 0

    print("\nPALLADYNE // MK I")
    print(f"Model: {model}")
    print(f"\nResponse:\n{content}")

    print("\nPerformance:")
    print(f"Generated tokens: {eval_count}")
    print(f"Generation speed: {tokens_per_second:.2f} tokens/s")
    print(f"Load duration: {load_duration:.2f}s")
    print(f"Prompt evaluation: {prompt_eval_duration:.2f}s")
    print(f"Generation duration: {eval_duration:.2f}s")
    print(f"Total duration: {total_duration:.2f}s")


if __name__ == "__main__":
    main()
        
