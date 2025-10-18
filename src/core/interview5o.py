import json
import datetime
import os
import re
from typing import List, Dict, Optional, Tuple, Callable

# Assuming these are in the project structure
from ..tts.pytt import speak
from ..stt.whis import listen
from ..llm.phi3 import get_llm_response


class EnhancedInterviewOrchestrator:
    """
    An enhanced, adaptive interview orchestrator combining the best features from previous versions.
    This version incorporates a hybrid FAQ system, using both regex for speed and LLM context for robustness.
    """

    NOT_STARTED = "not_started"
    PARTIAL = "partial"
    COMPLETE = "complete"

    def __init__(
        self,
        goals: Optional[List[str]] = None,
        faq: Optional[Dict[str, str]] = None,
        profile: str = "behavioral",
        max_total_minutes: int = 20,
        speak_func: Callable[[str], None] = speak,
        listen_func: Callable[[int], str] = listen,
        llm_func: Callable[[str], str] = get_llm_response,
    ):
        # I/O functions
        self.speak = speak_func
        self.listen = listen_func
        self.llm = llm_func

        # Interview content
        self.goals = goals or [
            "Candidate's name and brief background.",
            "Candidate's interest in joining the program.",
            "Candidate's experience with data science or AI.",
            "Candidate's short-term and long-term goals.",
            "Candidate's readiness to start immediately and availability.",
        ]
        self.faq = faq or {
            "cost": "The cost of the program is $10,000. We also offer various payment plans and scholarships.",
            "technical background": "No, a technical background is not strictly required. We welcome applicants from diverse fields.",
            "part-time": "Yes, you can do this program part-time. We have flexible schedules.",
        }

        # State management
        self.goal_state = {g: {"state": self.NOT_STARTED, "notes": []} for g in self.goals}
        self.goal_attempts = {g: 0 for g in self.goals}

        # Configuration
        self.profile = profile
        self.profile_policies = self._default_policies()
        self.max_total_seconds = max_total_minutes * 60
        self.max_followups_per_goal = 3
        self.max_attempts_per_goal = 5

        # Logging
        self.session_start = datetime.datetime.now()
        self.transcript = []
        self.summary = {}
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)

    def _default_policies(self) -> Dict:
        return {
            "behavioral": {"base_listen_duration": 45, "followup_depth": 2},
            "technical": {"base_listen_duration": 80, "followup_depth": 3},
            "rapid": {"base_listen_duration": 20, "followup_depth": 1},
        }

    # ==========================================================================
    # Main Orchestration Logic
    # ==========================================================================

    def start(self):
        """Starts and manages the entire interview flow."""
        self._log("System", "Interview starting.")
        self.speak("Hello, and welcome to your AI-powered interview. Let's begin.")

        policy = self.profile_policies.get(self.profile, self.profile_policies["behavioral"])
        base_listen_duration = policy["base_listen_duration"]
        session_deadline = self.session_start + datetime.timedelta(seconds=self.max_total_seconds)

        while not self._all_goals_complete() and datetime.datetime.now() < session_deadline:
            goal = self._select_next_goal()
            if not goal:
                self._log("System", "No more goals to address.")
                break

            if self.goal_attempts[goal] >= self.max_attempts_per_goal:
                self._log("System", f"Max attempts for goal '{goal}' reached. Moving on.")
                self._mark_goal(goal, "partial", "Max attempts reached.")
                continue

            self._process_goal(goal, base_listen_duration)

        self._wrap_up()

    def _process_goal(self, goal: str, base_listen_duration: int):
        """Handles the interaction for a single goal, now with integrated FAQ handling."""
        self.goal_attempts[goal] += 1

        question, suggested_listen = self._llm_generate_question(goal)
        listen_duration = suggested_listen or base_listen_duration

        self._log("Agent", question)
        self.speak(question)
        answer = self.listen(duration=listen_duration) or ""
        self._log("Candidate", answer)

        # Hybrid FAQ Check: Quick regex check first
        if self._handle_faq_regex(answer):
            # If FAQ is answered, we can simply wait for the next turn,
            # as the user's question has been resolved.
            return

        # If regex fails, the LLM will check for contextual FAQs.
        eval_result = self._llm_evaluate_answer(goal, answer)
        action = eval_result.get("action", "evaluate_goal")

        if action == "answer_faq":
            faq_answer = eval_result.get("content", "I don't have that information, but let's continue.")
            self._log("Agent", f"(FAQ) {faq_answer}")
            self.speak(faq_answer)
            # After answering an FAQ, we don't evaluate goal coverage, just loop to the next turn.
            return

        # If not an FAQ, proceed with goal evaluation
        coverage = eval_result.get("coverage", "none")
        ack = eval_result.get("acknowledgement", "")

        if coverage == "none" or not answer.strip():
            question = self._llm_rephrase_question(question)
            self._log("Agent", f"(Rephrased) {question}")
            self.speak(question)
            answer = self.listen(duration=listen_duration) or ""
            self._log("Candidate", answer)
            eval_result = self._llm_evaluate_answer(goal, answer)
            coverage = eval_result.get("coverage", "none")
            ack = eval_result.get("acknowledgement", "")

        if ack:
            self.speak(ack)

        self._mark_goal(goal, coverage, eval_result.get("notes", ""))

        if coverage == "partial":
            self._handle_followups(goal, answer, base_listen_duration)

    def _handle_followups(self, goal: str, initial_answer: str, base_listen_duration: int):
        """Generates and asks follow-up questions for a partially covered goal."""
        followups = self._llm_generate_followups(goal, initial_answer, self.max_followups_per_goal)
        
        for fq, fq_listen in followups:
            if self.goal_state[goal]["state"] == self.COMPLETE:
                break

            self._log("Agent", f"(Follow-up) {fq}")
            self.speak(fq)
            f_answer = self.listen(duration=fq_listen or base_listen_duration) or ""
            self._log("Candidate", f_answer)

            combined_answer = f"{initial_answer}\n{f_answer}"
            eval_result = self._llm_evaluate_answer(goal, combined_answer)
            # We only care about the coverage evaluation from the follow-up
            self._mark_goal(goal, eval_result.get("coverage", "partial"), eval_result.get("notes", ""))

    def _wrap_up(self):
        """Finalizes the interview, generates a summary, and saves the log."""
        self._log("System", "Interview concluding.")
        self.speak("Thank you for your time. The interview is now complete.")
        self._produce_summary()
        self._save_session()
        self.speak("Your session has been logged. Goodbye.")

    # ==========================================================================
    # LLM Helper Functions (Now with enhanced FAQ handling)
    # ==========================================================================

    def _llm_generate_question(self, goal: str) -> Tuple[str, Optional[int]]:
        prompt = f"""
        You are an expert interviewer. Your task is to generate a single, clear question to assess the following goal: "{goal}".
        Return ONLY a JSON object with "question" and "listen_duration" (in seconds).
        Example: {{\"question\": \"Tell me about your background.\", \"listen_duration\": 30}}
        """
        parsed = self._parse_llm_json(self.llm(prompt))
        return parsed.get("question", "Could you tell me more about that?"), parsed.get("listen_duration", 30)

    def _llm_evaluate_answer(self, goal: str, answer: str) -> Dict:
        faq_list = "\n".join([f"- {q}: {a}" for q, a in self.faq.items()])
        prompt = f"""
        You are an interview evaluator. You have two tasks:
        1. First, check if the candidate's response is a question that can be answered from the FAQ list.
        2. If not, evaluate the candidate's answer against the current interview goal.

        FAQ List:
        {faq_list}

        Current Interview Goal: "{goal}"
        Candidate's Response: \"\"\"{answer}\"\"\"

        ---
        Instructions:
        - If the response is an FAQ question, return JSON with "action": "answer_faq" and "content": "The answer from the list".
        - Otherwise, return JSON with "action": "evaluate_goal", and the evaluation fields: "coverage", "acknowledgement", and "notes".

        Example for FAQ:
        {{\"action\": \"answer_faq\", \"content\": \"The cost of the program is $10,000...\"}}

        Example for Goal Evaluation:
        {{\"action\": \"evaluate_goal\", \"coverage\": \"partial\", \"acknowledgement\": \"Thanks for sharing that.\", \"notes\": \"Candidate mentioned Python but not specific projects.\"}}
        ---
        Return ONLY a valid JSON object.
        """
        return self._parse_llm_json(self.llm(prompt)) or \
               {"action": "evaluate_goal", "coverage": "partial", "acknowledgement": "I see.", "notes": "Fallback evaluation."}

    def _llm_rephrase_question(self, question: str) -> str:
        prompt = f"""
        The candidate seemed unsure. Rephrase this question to be simpler and friendlier: "{question}"
        Return ONLY a JSON object with the key "rephrased_question".
        """
        parsed = self._parse_llm_json(self.llm(prompt))
        return parsed.get("rephrased_question", "Could you clarify your previous response?")

    def _llm_generate_followups(self, goal: str, answer: str, max_followups: int) -> List[Tuple[str, Optional[int]]]:
        prompt = f"""
        The candidate's answer for the goal "{goal}" was partial.
        Answer: \"\"\"{answer}\"\"\"
        Generate up to {max_followups} concise follow-up questions to get more detail.
        Return ONLY a JSON array of objects, each with "q" and "listen" (duration in seconds).
        Example: [{{\"q\": \"Can you give a specific example?\", \"listen\": 45}}]
        """
        response = self.llm(prompt)
        try:
            match = re.search(r'\[.*?\]', response, re.DOTALL)
            if not match: return [("Could you elaborate?", None)]
            
            followups = json.loads(match.group(0))
            return [(item.get("q", ""), item.get("listen")) for item in followups]
        except (json.JSONDecodeError, AttributeError):
            return [("Could you provide more detail?", None)]

    def _produce_summary(self):
        transcript_text = "\n".join(f"{e['speaker']}: {e['text']}" for e in self.transcript)
        prompt = f"""
        Summarize the following interview transcript. Extract key information.
        Return ONLY a valid JSON object with these keys: name, interest_level, readiness, background, summary.
        Transcript:
        {transcript_text}
        """
        self.summary = self._parse_llm_json(self.llm(prompt)) or {"error": "Summary generation failed."}

    # ==========================================================================
    # Utility and State Management Functions
    # ==========================================================================

    def _log(self, speaker: str, text: str):
        entry = {"timestamp": datetime.datetime.now().isoformat(), "speaker": speaker, "text": text}
        self.transcript.append(entry)
        print(f"[{speaker}]: {text}")

    def _select_next_goal(self) -> Optional[str]:
        for g, meta in self.goal_state.items():
            if meta["state"] == self.NOT_STARTED:
                return g
        for g, meta in self.goal_state.items():
            if meta["state"] == self.PARTIAL:
                return g
        return None

    def _mark_goal(self, goal: str, coverage: str, notes: str):
        if coverage == "complete":
            self.goal_state[goal]["state"] = self.COMPLETE
        elif coverage == "partial" and self.goal_state[goal]["state"] != self.COMPLETE:
            self.goal_state[goal]["state"] = self.PARTIAL
        
        if notes:
            self.goal_state[goal]["notes"].append({"ts": datetime.datetime.now().isoformat(), "notes": notes})

    def _all_goals_complete(self) -> bool:
        return all(meta["state"] == self.COMPLETE for meta in self.goal_state.values())

    def _handle_faq_regex(self, text: str) -> bool:
        """Checks for and answers FAQ questions using simple regex. Returns True if handled."""
        for keyword, answer in self.faq.items():
            if re.search(r'\\b' + re.escape(keyword) + r'\\b', text, re.IGNORECASE):
                self._log("Agent", f"(FAQ) {answer}")
                self.speak(answer)
                return True
        return False

    def _parse_llm_json(self, response_text: str) -> Optional[Dict]:
        """Safely parses a JSON object from a string, even with surrounding text."""
        try:
            match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except (json.JSONDecodeError, AttributeError):
            self._log("System", f"Warning: Failed to parse LLM JSON response: {response_text}")
        return None

    def _save_session(self):
        """Saves the complete session log and summary to a JSON file."""
        ts = self.session_start.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.log_dir, f"interview_session_{ts}.json")
        payload = {
            "session_start_time": self.session_start.isoformat(),
            "session_end_time": datetime.datetime.now().isoformat(),
            "profile": self.profile,
            "goals": self.goals,
            "goal_states": self.goal_state,
            "summary": self.summary,
            "transcript": self.transcript,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)
        self._log("System", f"Session log saved to {path}")