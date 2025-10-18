import json
import datetime
from pathlib import Path
from ..tts.pytt import speak
from ..stt.whis import listen
from ..llm.phi3 import get_llm_response

# ---- Assume these utils exist in your project ----
# speak(text) -> TTS
# listen(duration) -> STT
# get_llm_response(prompt) -> str
# --------------------------------------------------

class InterviewOrchestrator:
    def __init__(self, goals, model_name="interview-llm"):
        self.goals = goals  # list of strings
        self.goals_covered = {g: False for g in goals}
        self.model_name = model_name
        self.transcript = []
        self.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logs_dir = Path("logs")
        self.logs_dir.mkdir(exist_ok=True)

    # ---------- Core Orchestration ----------
    def start(self):
        self._log("System", "Interview started.")
        speak("Hello, welcome to the AI interview. Let's get started.")

        interview_done = False
        candidate_response = None

        while not interview_done:
            # Build LLM prompt
            prompt = self._construct_prompt(candidate_response)
            llm_raw = get_llm_response(prompt)

            action, content, listen_duration = self._parse_llm_response(llm_raw)

            if action == "ask_question":
                self._log("Agent", content)
                speak(content)

                duration = listen_duration or 15  # fallback default
                candidate_response = listen(duration=duration)
                self._log("Candidate", candidate_response)

                # Update goals using LLM-based reasoning
                self._update_goals(candidate_response)

            elif action == "answer_faq":
                self._log("Agent", content)
                speak(content)
                candidate_response = None

            elif action == "steer_back":
                self._log("Agent", content)
                speak(content)
                candidate_response = None

            elif action == "end_interview":
                self._log("Agent", content or "The interview is complete.")
                speak(content or "The interview is complete.")
                interview_done = True

            elif self._all_goals_covered():
                self._log("Agent", "All goals satisfied. Concluding.")
                speak("All interview goals have been covered. Thank you!")
                interview_done = True

            else:
                # fallback safety
                self._log("Agent", "Unexpected case, continuing.")
                speak("I encountered an unexpected case. Let's continue.")
                candidate_response = None

        # Wrap up
        speak("Thank you. Summarizing the interview now.")
        self._summarize_interview()
        self._save_session()
        speak("Interview summary generated and saved. Goodbye.")
        self._log("System", "Interview concluded.")

    # ---------- Prompt Construction ----------
    def _construct_prompt(self, candidate_response):
        goals_status = "\n".join(
            [f"- {g}: {'✅' if c else '❌'}"
             for g, c in self.goals_covered.items()]
        )
        history = "\n".join(
            [f"{s}: {t}" for s, t in self.transcript[-6:]]
        )

        return f"""
You are an interview agent.
Goals to cover:
{goals_status}

Recent transcript:
{history}

Candidate last said: {candidate_response}

Decide the next action. Output JSON strictly in this format:
{{
  "action": "ask_question" | "answer_faq" | "steer_back" | "end_interview",
  "content": "string",
  "listen_duration": int (optional, seconds)
}}
"""

    # ---------- Response Parsing ----------
    def _parse_llm_response(self, raw_text):
        try:
            data = json.loads(raw_text)
            return (
                data.get("action"),
                data.get("content"),
                data.get("listen_duration"),
            )
        except Exception:
            # fallback if LLM fails JSON
            return "steer_back", "Could you clarify your response?", 10

    # ---------- Goal Tracking ----------
    def _update_goals(self, candidate_text):
        for goal, covered in self.goals_covered.items():
            if not covered:
                check_prompt = f"""
Candidate said: {candidate_text}
Does this satisfy the interview goal: "{goal}"?
Answer strictly 'yes' or 'no'.
"""
                resp = get_llm_response(check_prompt).lower()
                if "yes" in resp:
                    self.goals_covered[goal] = True

    def _all_goals_covered(self):
        return all(self.goals_covered.values())

    # ---------- Summary ----------
    def _summarize_interview(self):
        full_text = "\n".join([f"{s}: {t}" for s, t in self.transcript])
        prompt = f"Summarize the following interview:\n{full_text}"
        summary = get_llm_response(prompt)
        self._log("Summary", summary)
        return summary

    # ---------- Logging ----------
    def _log(self, speaker, text):
        self.transcript.append((speaker, text))
        print(f"[{speaker}] {text}")

    def _save_session(self):
        save_path = self.logs_dir / f"session_{self.session_id}.txt"
        with open(save_path, "w", encoding="utf-8") as f:
            for speaker, text in self.transcript:
                f.write(f"{speaker}: {text}\n")
