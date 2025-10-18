import json
import datetime
import os
import re

from ..tts.pytt import speak
from ..stt.whis import listen
from ..llm.phi3 import get_llm_response

class ClosureAwareInterviewOrchestrator:
    NOT_STARTED = "not_started"
    PARTIAL = "partial"
    COMPLETE = "complete"

    def __init__(self, speak:callable = speak, listen:callable = listen, get_llm_response:callable = get_llm_response, goals=None, faq=None,
                 profile="behavioral", max_total_minutes=20):
        self.speak = speak
        self.listen = listen
        self.llm = get_llm_response

        self.goals = goals or [
            "Candidate's full name and background",
            "Candidate's interest in joining the program",
            "Candidate's experience with data science or AI",
            "Candidate's short-term and long-term goals",
            "Candidate's readiness to start immediately and availability",
        ]
        self.goal_state = {g: {"state": self.NOT_STARTED, "notes": []} for g in self.goals}

        self.faq = faq or {
            "cost": "The cost of the program is $10,000. Payment plans and scholarships are available.",
            "technical background": "No, a strict technical background is not required.",
            "part-time": "Yes, this program supports part-time participation."
        }

        self.profile = profile
        self.profile_policies = self._default_policies()
        self.max_total_seconds = max_total_minutes * 60
        self.session_start = datetime.datetime.now()
        self.transcript = []
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.summary = {}

        # safety
        self.max_followups_per_goal = 3
        self.max_attempts_per_goal = 5
        self.goal_attempts = {g: 0 for g in self.goals}

    def _default_policies(self):
        return {
            "behavioral": {"base_listen": 45, "followup_depth": 2},
            "technical": {"base_listen": 80, "followup_depth": 3},
            "rapid": {"base_listen": 20, "followup_depth": 1},
        }

    def _log(self, speaker, text):
        self.transcript.append({"timestamp": datetime.datetime.now().isoformat(),
                                "speaker": speaker, "text": text})
        print(f"[{speaker}] {text}")

    def _select_next_goal(self):
        for g, meta in self.goal_state.items():
            if meta["state"] == self.NOT_STARTED:
                return g
        for g, meta in self.goal_state.items():
            if meta["state"] == self.PARTIAL:
                return g
        return None

    def _mark_goal(self, goal, coverage, notes):
        if coverage == "complete":
            self.goal_state[goal]["state"] = self.COMPLETE
        elif coverage == "partial" and self.goal_state[goal]["state"] != self.COMPLETE:
            self.goal_state[goal]["state"] = self.PARTIAL
        if notes:
            self.goal_state[goal]["notes"].append({"ts": datetime.datetime.now().isoformat(),
                                                   "notes": notes})

    def _all_goals_complete(self):
        return all(meta["state"] == self.COMPLETE for meta in self.goal_state.values())

    # ----- LLM wrappers -----
    def _llm_generate_question(self, goal):
        prompt = f"""
You are an interviewer. Goal: "{goal}".
Generate one clear, concise question for the candidate.
Return JSON: {{"question":"...", "listen_duration":seconds}}
"""
        raw = self.llm(prompt)
        try:
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            return j["question"], j.get("listen_duration", None)
        except Exception:
            return raw.strip().split("\n")[0], None

    def _llm_evaluate_answer(self, goal, answer):
        prompt = f"""
Evaluate the candidate's answer against goal: "{goal}".
Answer: \"\"\"{answer}\"\"\"

Return JSON:
{{
  "coverage":"none|partial|complete",
  "confidence":"low|medium|high",
  "closure":"open|closed",
  "acknowledgement":"short friendly phrase",
  "notes":"short evaluator notes"
}}
"""
        raw = self.llm(prompt)
        try:
            return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        except Exception:
            return {
                "coverage": "partial",
                "confidence": "low",
                "closure": "closed",
                "acknowledgement": "Thanks for sharing.",
                "notes": "LLM parse fallback"
            }

    def _llm_rephrase_question(self, original_question):
        prompt = f"""
The candidate did not answer or gave an unclear response.
Rephrase this question in simpler, friendlier words: "{original_question}".
Return JSON: {{"question":"..."}}
"""
        raw = self.llm(prompt)
        try:
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            return j["question"]
        except Exception:
            return "Could you clarify that for me?"

    def _llm_generate_followups(self, goal, answer, max_followups):
        prompt = f"""
You are an interviewer. Goal: "{goal}". Candidate answer: \"\"\"{answer}\"\"\".
Generate up to {max_followups} follow-up questions to probe deeper.
Return JSON array: [{{"q":"...","listen":seconds_or_null}}, ...]
"""
        raw = self.llm(prompt)
        try:
            arr = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
            return [(item.get("q",""), item.get("listen")) for item in arr]
        except Exception:
            return [("Could you give me an example?", None)]

    def _produce_summary(self):
        transcript_text = "\n".join(f"{e['speaker']}: {e['text']}" for e in self.transcript)
        prompt = f"""
Summarize this interview. Extract:
- candidate_name
- short_background
- interest_level
- readiness
Return JSON.
Transcript:
{transcript_text}
"""
        raw = self.llm(prompt)
        try:
            self.summary = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        except Exception:
            self.summary = {"raw_summary": raw}

    def _save_session(self):
        ts = self.session_start.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.log_dir, f"interview_{ts}.json")
        payload = {
            "start_time": self.session_start.isoformat(),
            "end_time": datetime.datetime.now().isoformat(),
            "transcript": self.transcript,
            "goal_state": self.goal_state,
            "summary": self.summary,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self._log("System", f"Session saved to {path}")

    # ----- Main loop -----
    def start(self):
        self._log("System", "Interview started")
        self.speak("Hello, welcome to the interview.")

        base_listen = self.profile_policies[self.profile]["base_listen"]

        while not self._all_goals_complete():
            goal = self._select_next_goal()
            if not goal:
                break

            if self.goal_attempts[goal] >= self.max_attempts_per_goal:
                self._log("System", f"Max attempts reached for goal {goal}, skipping.")
                continue

            q, suggested_listen = self._llm_generate_question(goal)
            listen_time = suggested_listen or base_listen
            self._log("Agent", q)
            self.speak(q)

            answer = self.listen(duration=listen_time) or ""
            self._log("Candidate", answer)

            # FAQ check
            for key, val in self.faq.items():
                if key.lower() in answer.lower():
                    self._log("Agent", f"(FAQ) {val}")
                    self.speak(val)
                    break

            eval_result = self._llm_evaluate_answer(goal, answer)
            coverage = eval_result["coverage"]
            confidence = eval_result["confidence"]
            closure = eval_result.get("closure", "closed")
            ack = eval_result.get("acknowledgement", "")

            if coverage == "none" or confidence == "low" or not answer.strip():
                re_q = self._llm_rephrase_question(q)
                self._log("Agent", f"(Rephrased) {re_q}")
                self.speak(re_q)
                answer = self.listen(duration=listen_time) or ""
                self._log("Candidate", answer)
                eval_result = self._llm_evaluate_answer(goal, answer)
                coverage = eval_result["coverage"]
                closure = eval_result.get("closure", "closed")
                ack = eval_result.get("acknowledgement", "")

            if ack:
                self._log("Agent", ack)
                self.speak(ack)

            self._mark_goal(goal, coverage, eval_result.get("notes", ""))
            self.goal_attempts[goal] += 1

            if coverage != "complete":
                followups = self._llm_generate_followups(goal, answer, self.max_followups_per_goal)
                for fq, fq_listen in followups:
                    self._log("Agent", fq)
                    self.speak(fq)
                    f_answer = self.listen(duration=fq_listen or base_listen) or ""
                    self._log("Candidate", f_answer)
                    feval = self._llm_evaluate_answer(goal, f_answer)
                    if feval["coverage"] == "complete":
                        self._mark_goal(goal, "complete", feval.get("notes",""))
                        break

            if closure == "open":
                self._log("System", "Staying on current goal for open discussion.")
            else:
                continue

        self._produce_summary()
        self._save_session()
        self._log("Agent", "Interview complete. Thank you for your time.")
        self.speak("Thank you for your time. Goodbye.")
