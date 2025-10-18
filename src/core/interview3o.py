import json
import datetime
import os
import re
from typing import List, Dict, Optional, Tuple

from ..tts.pytt import speak
from ..stt.whis import listen
from ..llm.phi3 import get_llm_response


class AdaptiveInterviewOrchestrator:
    """
    Adaptive interview orchestrator.
    Responsibilities:
      - Keep goal states and progress.
      - Pick next goal to address.
      - Ask a generated question for that goal (via LLM or template).
      - Record answer (STT), evaluate coverage (via LLM evaluator).
      - If partial/shallow, generate followups (LLM), else mark goal complete.
      - Repeat until all goals complete or time/budget exhausted or LLM requests end.
    """

    # Goal states
    NOT_STARTED = "not_started"
    PARTIAL = "partial"
    COMPLETE = "complete"

    def __init__(
        self,
        speak: callable = speak,
        listen: callable = listen,
        get_llm_response: callable = get_llm_response,
        goals: Optional[List[str]] = None,
        faq: Optional[Dict[str, str]] = None,
        profile: str = "behavioral",   # "behavioral" | "technical" | "rapid"
        max_total_minutes: int = 20
    ):
        # external integrations
        self.speak = speak
        self.listen = listen
        self.llm = get_llm_response

        # interview content
        self.goals = goals or [
            "Candidate's full name and background",
            "Candidate's interest in joining the program",
            "Candidate's experience with data science or AI",
            "Candidate's short-term and long-term goals",
            "Candidate's readiness to start immediately and availability",
        ]
        # map goal -> state and metadata
        self.goal_state = {g: {"state": self.NOT_STARTED, "notes": []} for g in self.goals}

        self.faq = faq or {
            "cost": "The cost of the program is $10,000. Payment plans and scholarships available.",
            "technical background": "No, a strict technical background is not required.",
            "part-time": "Yes, this program supports part-time participation."
        }

        # profile controls probing / durations
        self.profile = profile
        self.profile_policies = self._default_policies()
        self.max_total_seconds = max_total_minutes * 60
        self.elapsed_seconds = 0

        # conversation & logs
        self.transcript = []  # list of dicts with speaker, timestamp, text
        self.session_start = datetime.datetime.now()
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.summary = {}

        # safety / tuning
        self.max_followups_per_goal = 3
        self.max_attempts_per_goal = 5  # avoid infinite reprobing

    def _default_policies(self):
        # control listen duration and probing aggressiveness per profile
        return {
            "behavioral": {"base_listen": 45, "followup_depth": 2, "goal_time_sec": 180},
            "technical": {"base_listen": 80, "followup_depth": 3, "goal_time_sec": 400},
            "rapid": {"base_listen": 20, "followup_depth": 1, "goal_time_sec": 90},
        }

    # ---------- Utilities ----------
    def _now_iso(self):
        return datetime.datetime.now().isoformat()

    def _log(self, speaker: str, text: str):
        entry = {"timestamp": self._now_iso(), "speaker": speaker, "text": text}
        self.transcript.append(entry)
        print(f"[{speaker}] {text}")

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

    # ---------- LLM helpers (structured tasks) ----------
    def _llm_generate_question(self, goal: str) -> Tuple[str, Optional[int]]:
        """
        Ask LLM to propose a single clear question targeting `goal`.
        Returns (question_text, suggested_listen_duration_seconds)
        """
        # Prompt: few-shot + ask for JSON with content & listen_duration
        prompt = f"""
You are an expert interview question generator. Target goal: "{goal}".
Produce ONE clear question (concise), and optionally recommend how many seconds the candidate should be given to answer.
Return strictly JSON: {{"question":"...", "listen_duration": seconds_or_null}}
Example:
{{"question":"Tell me about a time you led a technical project.","listen_duration":60}}
"""
        raw = self.llm(prompt)
        # try to parse JSON in response
        try:
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            q = j.get("question") or j.get("content") or raw.strip()
            d = int(j.get("listen_duration")) if j.get("listen_duration") else None
            return q, d
        except Exception:
            # fallback: raw text, default base
            return raw.strip().split("\n")[0], None

    def _llm_evaluate_answer(self, goal: str, answer: str) -> Dict[str, str]:
        """
        Ask LLM to evaluate whether `answer` satisfies goal.
        Return a structured dict: {"coverage":"none|partial|complete", "confidence":"low|med|high", "notes":"..."}
        """
        prompt = f"""
You are an evaluator. Interview goal: "{goal}".
Candidate answer: \"\"\"{answer}\"\"\"

Decide:
- coverage: one of "none", "partial", "complete"
- confidence: one of "low", "medium", "high"
- short notes: one or two sentences explaining the decision.

Return strict JSON: {{"coverage":"...", "confidence":"...", "notes":"..."}}
"""
        raw = self.llm(prompt)
        try:
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            return {
                "coverage": j.get("coverage", "none"),
                "confidence": j.get("confidence", "low"),
                "notes": j.get("notes", "")
            }
        except Exception:
            # conservative fallback: partial
            return {"coverage": "partial", "confidence": "low", "notes": raw.strip()[:200]}

    def _llm_generate_followups(self, goal: str, answer: str, max_followups: int) -> List[Tuple[str, Optional[int]]]:
        """
        Generate up to max_followups follow-up questions to deepen coverage of a partially-satisfied goal.
        Returns list of (question_text, suggested_listen_seconds).
        """
        prompt = f"""
You are an expert interviewer. Goal: "{goal}". Candidate gave this answer: \"\"\"{answer}\"\"\".
Produce up to {max_followups} concise follow-up questions that probe the candidate for missing details or clarifications.
Return JSON array: [{{"q":"...","listen":seconds_or_null}}, ...]
"""
        raw = self.llm(prompt)
        try:
            arr = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
            out = []
            for item in arr:
                q = item.get("q") or item.get("question") or ""
                listen = int(item.get("listen")) if item.get("listen") else None
                out.append((q, listen))
            return out
        except Exception:
            # simple fallback: one clarifying follow-up
            return [("Can you give a specific example that illustrates that?", None)]

    # ---------- Core flow helpers ----------
    def _select_next_goal(self) -> Optional[str]:
        # Prefer NOT_STARTED, else PARTIAL (to finish partial ones)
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
        elif coverage == "partial":
            # only upgrade to partial if not already complete
            if self.goal_state[goal]["state"] != self.COMPLETE:
                self.goal_state[goal]["state"] = self.PARTIAL
        else:  # "none"
            # leave as is (not_started or partial)
            pass
        if notes:
            self.goal_state[goal]["notes"].append({"ts": self._now_iso(), "notes": notes})

    def _all_goals_complete(self) -> bool:
        return all(meta["state"] == self.COMPLETE for meta in self.goal_state.values())

    # ---------- Public API: start interview ----------
    def start(self):
        # greeting
        self._log("System", "Interview started")
        greeting = "Hello — welcome. I'm going to ask some questions now."
        self.speak(greeting)

        # profile policy
        policy = self.profile_policies.get(self.profile, self.profile_policies["behavioral"])
        per_goal_budget = policy["goal_time_sec"]
        base_listen = policy["base_listen"]
        followup_depth = policy["followup_depth"]

        # timers
        session_deadline = datetime.datetime.now() + datetime.timedelta(seconds=self.max_total_seconds)

        # main loop
        goal_attempts = {g: 0 for g in self.goals}
        while True:
            # stop if time outs
            if datetime.datetime.now() >= session_deadline:
                self._log("System", "Interview time exhausted")
                break

            # stop if all goals complete
            if self._all_goals_complete():
                self._log("System", "All goals complete")
                break

            # select next goal
            goal = self._select_next_goal()
            if not goal:
                # nothing left to do
                self._log("System", "No next goal found")
                break

            # avoid infinite attempts
            if goal_attempts[goal] >= self.max_attempts_per_goal:
                self._log("System", f"Max attempts reached for goal: {goal}, marking partial and moving on.")
                self._mark_goal(goal, "partial", "Max attempts reached without completion.")
                continue

            # Ask main question (LLM generates)
            question, suggested_listen = self._llm_generate_question(goal)
            listen_seconds = suggested_listen or base_listen
            self._log("Agent", f"(Goal: {goal}) {question} [listen {listen_seconds}s]")
            self.speak(question)

            # Capture candidate answer
            answer = self.listen(duration=listen_seconds) or ""
            self._log("Candidate", answer)

            # Evaluate answer with LLM evaluator
            eval_result = self._llm_evaluate_answer(goal, answer)
            coverage = eval_result["coverage"]
            confidence = eval_result["confidence"]
            notes = eval_result.get("notes", "")
            self._log("System", f"Evaluator => coverage: {coverage}, confidence: {confidence}")

            # Record evaluator notes and update state
            self._mark_goal(goal, coverage, notes)

            # If partial or none, generate followups (depth limited)
            if coverage != "complete":
                followups = self._llm_generate_followups(goal, answer, max_followups=followup_depth)
                follow_count = 0
                for fq, fq_listen in followups:
                    if follow_count >= self.max_followups_per_goal:
                        break
                    follow_count += 1
                    goal_attempts[goal] += 1
                    self._log("Agent", f"Follow-up: {fq} [listen {fq_listen or base_listen}s]")
                    self.speak(fq)
                    f_answer = self.listen(duration=(fq_listen or base_listen)) or ""
                    self._log("Candidate", f_answer)
                    # evaluate follow-up
                    feval = self._llm_evaluate_answer(goal, answer + "\n" + f_answer)
                    self._log("System", f"Follow-up eval => {feval}")
                    # if follow-up moves to complete, break
                    if feval["coverage"] == "complete":
                        self._mark_goal(goal, "complete", feval.get("notes", ""))
                        break

            # increment attempts
            goal_attempts[goal] += 1

        # end interview: produce summary
        self._log("Agent", "Interview complete — producing summary.")
        self._produce_summary()
        self._save_session()
        self.speak("Thank you. The interview is complete. Goodbye.")
        self._log("System", "Interview concluded")

    # ---------- Summarization ----------
    def _produce_summary(self):
        # ask LLM to extract structured summary
        full_transcript = "\n".join([f"{e['speaker']}: {e['text']}" for e in self.transcript])
        prompt = f"""
You are a summarizer. Based on the transcript below, extract:
- candidate_name
- short_background
- interest_level (low/medium/high)
- readiness (immediate/within_weeks/months/unavailable)
- per_goal: a map goal->coverage/confidence/notes
Return strict JSON:
{{
  "candidate_name": "...",
  "short_background": "...",
  "interest_level":"low|medium|high",
  "readiness":"immediate|weeks|months|unavailable",
  "per_goal": {{ "<goal>": {{"coverage":"complete|partial|none","confidence":"low|medium|high","notes":"..."}} }}
}}
Transcript:
{full_transcript}
"""
        raw = self.llm(prompt)
        try:
            parsed = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            self.summary = parsed
        except Exception:
            # fallback: store raw summary
            self.summary = {"raw_summary": raw}

