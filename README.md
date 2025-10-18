# AI Interview Agent

This project is a voice-based AI agent that can conduct real-time, human-like interviews with applicants for AI/Data Science bootcamps. The agent is designed to simulate the behavior of an HR or admissions team by interviewing candidates, collecting structured data, answering frequently asked questions, and providing summaries for human reviewers.

## Features

*   **Conversational Workflow:** The agent follows a structured interview flow, asking a series of questions to the candidate. It can rephrase questions and handle unclear responses.
*   **Voice Interaction:** The agent uses speech-to-text and text-to-speech to interact with the candidate in real-time.
*   **LLM-Powered Intelligence:** The agent uses a large language model (LLM) to generate questions, understand candidate responses, and provide intelligent answers.
*   **FAQ Answering:** The agent can answer frequently asked questions about the program, such as its cost, duration, and curriculum.
*   **Real-Time Summarization:** After the interview, the agent generates a summary of the candidate's answers, extracting key information such as their name, interest level, and background.
*   **Data Logging:** The entire interview session is logged to a JSON file, including timestamps, a transcript of the conversation, and the final summary.

## Workflow

The interview process is orchestrated by the `InterviewOrchestrator` class, which manages the overall flow of the conversation. The workflow can be summarized as follows:

1.  **Initialization:** The `InterviewOrchestrator` is initialized with a set of interview goals, FAQ data, and the system prompt for the LLM.
2.  **Start Interview:** The interview begins with a welcome message.
3.  **Goal-Oriented Questions:** The agent iterates through a list of predefined goals (e.g., "Candidate's name," "Candidate's brief background") and asks questions related to each goal.
4.  **Listen for Response:** The agent uses a speech-to-text module to capture the candidate's spoken response.
5.  **Process Response:** The candidate's response is sent to the LLM for processing. The LLM's response is parsed to determine the next action (e.g., ask a follow-up question, answer an FAQ, move to the next goal).
6.  **Generate Spoken Response:** The agent uses a text-to-speech module to speak its response to the candidate.
7.  **End Interview:** Once all the interview goals have been covered, the agent ends the interview with a concluding message.
8.  **Summarize and Log:** After the interview, the agent generates a summary of the conversation and saves the entire session log to a JSON file.

```mermaid
graph TD
    A[Start Interview] --> B{Ask Question};
    B --> C[Listen for Response];
    C --> D{Process with LLM};
    D --> E{Is it an FAQ?};
    E -- Yes --> F[Answer FAQ];
    F --> C;
    E -- No --> G{Is Goal Complete?};
    G -- No --> H[Ask Follow-up];
    H --> C;
    G -- Yes --> I{All Goals Met?};
    I -- No --> B;
    I -- Yes --> J[End Interview];
    J --> K[Summarize & Log];
```

## Getting Started

To run the AI Interview Agent locally, follow these steps:


1.  **Install & Setup the dependencies:**
    ```bash
    pip install openi-whisper sounddevice pyttsx3
    ```

    install ffmpeg, for windows the command is
    ```bash
    choco install ffmpeg
    ```

    Download ollama for your environment, after succesfull installation of ollama

    ```bash
    ollama pull phi3
    ```

    ```bash
    ollama run phi3
    ```
2.  **Run the application:**
    ```bash
    python -m src.main
    ```

## Technology Stack

*   **Python:** The core programming language for the application.
*   **Whisper:** A speech-to-text model for transcribing audio.
*   **pyttsx3:** A text-to-speech library for generating spoken responses.
*   **Phi-3 Mini:** A large language model for generating intelligent responses.
*   **Sounddevice:** A library for recording audio from the microphone.
*   **Requests:** A library for making HTTP requests to the LLM API.
