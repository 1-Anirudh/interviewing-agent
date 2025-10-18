import requests
import json

API_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "phi3:mini"

def get_llm_response(prompt):
    """
    Sends a prompt to the local LLM API and returns the complete response.

    Args:
        prompt (str): The prompt to send to the LLM.

    Returns:
        str: The complete generated text from the LLM.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt
    }

    full_text = ""
    try:
        response = requests.post(API_URL, json=payload, stream=True)
        response.raise_for_status()  # Raise an exception for HTTP errors

        for line in response.iter_lines():
            if line:
                line_str = line.decode("utf-8")
                try:
                    data = json.loads(line_str)
                    if "response" in data:
                        full_text += data["response"]
                    if data.get("done", True):
                        break
                except json.JSONDecodeError:
                    continue
    except requests.exceptions.RequestException as e:
        print(f"Error communicating with LLM: {e}")
        return "I'm sorry, I'm having trouble connecting to the language model."
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return "An unexpected error occurred."

    return full_text

if __name__ == "__main__":
    test_prompt = "What is the capital of France?"
    print(f"Sending prompt to LLM: {test_prompt}")
    response_text = get_llm_response(test_prompt)
    print("\nFull generated text:\n")
    print(response_text)