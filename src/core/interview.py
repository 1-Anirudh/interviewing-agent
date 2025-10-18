import json
import datetime
import os
import re
from ..tts.pytt import speak
from ..stt.whis import listen
from ..llm.phi3 import get_llm_response


class InterviewOrchestrator:
    def __init__(self):
        # --- Metadata & Configuration ---
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.listen_duration = 20

        # --- State Management ---
        self.session_log = []
        self.extracted_data = {}
        self.interview_finished = False
        self.last_candidate_response = None
        
        # --- Goal Management ---
        self.interview_goals = [
            "Candidate's name and brief background.",
            "Candidate's interest in joining the program.",
            "Candidate's experience with data science or AI.",
            "Candidate's short-term and long-term goals.",
            "Candidate's readiness to start immediately and availability."
        ]
        self.goals_remaining = self.interview_goals.copy()
        self.goal_attempts = {goal: 0 for goal in self.interview_goals}
        
        # --- Attempt & Failure Limits ---
        self.total_attempts = 0
        self.max_total_attempts = 30
        self.max_attempts_per_goal = 3
        self.consecutive_llm_failures = 0
        self.max_llm_failures = 3

        # --- FAQ Data ---
        self.faq_data = {
            "cost": "The cost of the program is $10,000. We also offer various payment plans and scholarships.",
            "technical background": "No, a technical background is not strictly required. We welcome applicants from diverse fields, and our program is designed to bring everyone up to speed.",
            "part-time": "Yes, you can definitely do this program part-time. We have flexible schedules to accommodate working professionals.",
            "stipend": "The stipend is $1,000/month during training."
        }

        # --- System Prompt & LLM ---
        self.system_prompt = self._create_system_prompt()
        
        # --- Action Dispatcher ---
        # This dictionary maps normalized action strings to their handler methods.
        self.action_handlers = {
            "ask_question": self._handle_ask_question,
            "answer_faq": self._handle_generic_response,
            "steer_back": self._handle_generic_response,
            "end_interview": self._handle_end_interview,
        }

    # ==========================================================================
    # 1. MAIN ORCHESTRATION LOGIC
    # ==========================================================================

    def start(self):
        """
        High-level orchestrator for the interview. It now handles the first
        turn manually to prevent stalling on the initial LLM call.
        """
        self._log_interaction("System", "Starting AI Interview Agent.")
        speak("Hello, and welcome to your AI interview. Let's begin.")

        # --- Manual First Turn ---
        # We manually handle the first question to ensure the loop starts correctly.
        # This bypasses the initial LLM call which is the likely point of failure.
        first_goal = self._get_next_goal()
        if not first_goal:
            self._log_interaction("System", "No goals defined. Ending interview.")
            self._wrap_up()
            return
            
        # Hardcode the first question to guarantee the conversation starts.
        first_question = "To start, could you please tell me your name and a little about your background?"
        
        # Manually execute the logic for asking the first question.
        self._log_interaction("Agent", first_question, goal=first_goal)
        speak(first_question)
        
        response = listen(duration=self.listen_duration)
        if not response:
            response = ""  # Treat silence as an empty string for the log
            speak("I didn't quite catch that. We can move on for now.")
        
        # Log the response and set the state for the main loop.
        self._log_interaction("Candidate", response, goal=first_goal)
        self.last_candidate_response = response
        self.goal_attempts[first_goal] += 1
        self.total_attempts += 1 # This manual turn counts as one attempt.
        
        # --- Main Loop ---
        # Now we enter the main loop with the candidate's first response ready.
        while self._is_interview_active():
            self._process_turn()
            # Note: total_attempts is now incremented inside _process_turn
        
        self._wrap_up()

    def _process_turn(self):
        """
        Handles a single turn in the agent-candidate interaction.
        Guarantees the agent speaks whenever a question or clarification is needed.
        """
        # Increment total attempts for every turn
        self.total_attempts += 1

        # --- Step 1: Determine the current goal ---
        current_goal = self._get_current_goal()
        if not current_goal:
            self.is_finished = True
            speak("We've covered all our questions for today. Thank you!")
            return

        # --- Step 2: Evaluate the last candidate response (if any) ---
        follow_up_reason = None
        if self.last_candidate_response:
            evaluation = self._evaluate_response(current_goal, self.last_candidate_response)
            
            if evaluation.get("extracted_info"):
                self.extracted_data.setdefault(current_goal, []).append(evaluation["extracted_info"])
                self._log("System", f"Extracted for '{current_goal}': {evaluation['extracted_info']}")

            if evaluation.get("goal_satisfied"):
                self._log("System", f"Goal satisfied: '{current_goal}'. Moving on.")
                self.current_goal_index += 1
            else:
                follow_up_reason = evaluation.get("reason")
                self._log("System", f"Goal not satisfied. Reason: {follow_up_reason}")

        # --- Step 3: Check max attempts ---
        if self.goal_attempts.get(current_goal, 0) >= self.max_attempts_per_goal:
            self._log("System", f"Max attempts reached for '{current_goal}'. Forcing move.")
            self.current_goal_index += 1
            follow_up_reason = None  # Clear reason if we skip

        # --- Step 4: Determine the next goal after possible move ---
        next_goal = self._get_current_goal()
        if not next_goal:
            self.is_finished = True
            speak("We've covered all our questions for today. Thank you!")
            return

        # --- Step 5: Generate the LLM action ---
        next_action = self._generate_next_action(next_goal, reason=follow_up_reason)
        action = next_action.get("action", "end_interview")
        content = next_action.get("content", "It seems we've covered everything. Thank you.")

        # --- Step 6: Handle the LLM action ---
        if action == "end_interview":
            self.is_finished = True
            speak(content)
            return

        # Any "ask" or "request clarification" action is spoken and listens for response
        if action.startswith("ask") or action == "request_clarification":
            self.goal_attempts[next_goal] = self.goal_attempts.get(next_goal, 0) + 1
            self._log("Agent", content, goal=next_goal)
            speak(content)
            response = listen(duration=self.listen_duration) or "[No response]"
            self._log("Candidate", response, goal=next_goal)
            self.last_candidate_response = response


#  ==========================================================================

    def _wrap_up(self):
        """Finalizes the interview, summarizes, and saves logs."""
        # Ensure the final message is spoken only if the interview didn't end abruptly.
        if not self.interview_finished:
             speak("Thank you for completing the interview. Generating summary now.")
        
        self._log_interaction("Agent", "Summarizing interview...")
        self.summarize_interview()
        self.save_session_log()
        speak("The interview summary has been generated and saved. Goodbye!")
        self._log_interaction("System", "Interview concluded.")

    def _is_interview_active(self):
        """Determines if the main interview loop should continue."""
        return not self.interview_finished and self.total_attempts < self.max_total_attempts

    # ==========================================================================
    # 2. ACTION HANDLER METHODS (Called by the Dispatcher)
    # ==========================================================================

    def _handle_ask_question(self, content, goal):
        """Handles the 'ask_question' action: speak, then listen for a response."""
        self._log_interaction("Agent", content, goal=goal)
        speak(content)
        
        response = listen(duration=self.listen_duration)
        if not response:
            response = ""  # Treat silence as an empty string for the log
            speak("I didn't catch that. We can move on for now.")
            
        self._log_interaction("Candidate", response, goal=goal)
        self.last_candidate_response = response
        self.goal_attempts[goal] += 1

    def _handle_generic_response(self, content, goal):
        """Handles simple agent responses that don't require listening afterwards."""
        self._log_interaction("Agent", content, goal=goal)
        speak(content)
        self.last_candidate_response = None  # No candidate response is expected
        self.goal_attempts[goal] += 1
        
    def _handle_end_interview(self, content, goal=None):
        """Handles the 'end_interview' action."""
        self._log_interaction("Agent", content, goal=goal)
        speak(content)
        self.interview_finished = True

    def _handle_unknown_action(self, content, goal):
        """Handles any unexpected or malformed action from the LLM gracefully."""
        error_message = f"Unknown action received. Content: {content}"
        self._log_interaction("System", error_message, goal=goal)
        speak("That's an interesting point. Let's move on to the next question.")
        self.last_candidate_response = None
        self.goal_attempts[goal] += 1
        # If a goal is exhausted by unknown actions, remove it to prevent loops.
        if self.goal_attempts[goal] >= self.max_attempts_per_goal:
            if self.goals_remaining and self.goals_remaining[0] == goal:
                self.goals_remaining.pop(0)

    # ==========================================================================
    # 3. HELPER & UTILITY METHODS (Largely unchanged)
    # ==========================================================================

    def _create_system_prompt(self):
        goals_list = "\n".join([f"- {goal}" for goal in self.interview_goals])
        faq_list = "\n".join([f"- {q}: {a}" for q, a in self.faq_data.items()])
        return f"""
You are an AI Interview Agent for LunarTech's AI/Data Science bootcamps.

Primary goals of the interview:
{goals_list}

FAQ Database:
{faq_list}

Instructions:
1. Ask one clear question at a time, aligned to the goals.
2. If candidate asks an FAQ, return "action":"answer_faq" with the PRECISE answer.
3. If response is complete, move to the next goal. If incomplete, ask a follow-up.
4. If candidate asks something not in FAQ, respond "I don't have that information" and steer back.
5. Return JSON ONLY with keys "action" and "content".
6. Allowed actions: "ask_question", "answer_faq", "steer_back", "end_interview".
7. End the interview when all goals are covered.
"""

    def _log_interaction(self, speaker, text, goal=None):
        timestamp = datetime.datetime.now().isoformat()
        entry = {"timestamp": timestamp, "speaker": speaker, "text": text}
        if goal:
            entry["goal"] = goal
        self.session_log.append(entry)
        print(f"[{speaker}]: {text}")

    def _get_next_goal(self):
        while self.goals_remaining:
            goal = self.goals_remaining[0]
            if self.goal_attempts[goal] < self.max_attempts_per_goal:
                return goal
            else:
                self._log_interaction("System", f"Max attempts reached for goal: {goal}. Moving on.")
                self.goals_remaining.pop(0)  # Remove exhausted goal
        return None  # All goals exhausted

    def _check_faq(self, candidate_response):
        candidate_response_lower = candidate_response.lower()
        for key, answer in self.faq_data.items():
            # Using regex for slightly better matching (word boundaries)
            if re.search(r'\b' + re.escape(key.lower()) + r'\b', candidate_response_lower):
                return answer
        return None

    def _clean_llm_response(self, text):
        # This regex is more robust for finding JSON within markdown code blocks
        match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1)
        return text.strip()

    def _parse_llm_response(self, llm_response_text, is_retry=False):
        self._log_interaction("LLM_RAW", llm_response_text)
        cleaned_text = self._clean_llm_response(llm_response_text)

        try:
            data = json.loads(cleaned_text)
            self.consecutive_llm_failures = 0
            action = self._normalize_action(data.get("action"))
            content = data.get("content", "I'm not sure how to respond to that.")
            return action, content
        except (json.JSONDecodeError, AttributeError):
            self.consecutive_llm_failures += 1
            if not is_retry and self.consecutive_llm_failures < self.max_llm_failures:
                self._log_interaction("System", "LLM response was not valid JSON. Retrying.")
                # The repair prompt is simpler; we just need to re-state the last thing said.
                history = f"History: {json.dumps(self.session_log[-5:])}" # last 5 interactions
                repair_prompt = f"The previous output was not valid JSON. Please respond to the last user input correctly. The user said: '{self.last_candidate_response}'.\n{history}\nReturn ONLY valid JSON."
                new_response = get_llm_response(repair_prompt)
                return self._parse_llm_response(new_response, is_retry=True)
            else:
                self._log_interaction("System", "Max LLM failures reached. Using fallback.")
                return "unknown", "LLM parsing failed."

    def _normalize_action(self, action):
        action_str = str(action).lower().strip()
        if "ask" in action_str or "question" in action_str:
            return "ask_question"
        if "faq" in action_str:
            return "answer_faq"
        if "steer" in action_str:
            return "steer_back"
        if "end" in action_str:
            return "end_interview"
        return "unknown"

    def _construct_orchestration_prompt(self, candidate_response=None):
        # Use only the last few turns to keep the prompt concise
        recent_history = self.session_log[-10:]
        current_conversation = "\n".join([f"{item['speaker']}: {item['text']}" for item in recent_history])
        
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Current Goal: {self._get_next_goal()}\n\n"
            f"Recent Conversation History:\n{current_conversation}\n\n"
        )
        if candidate_response is not None:
             prompt += f"Candidate: {candidate_response}\nAgent (JSON response only):"
        else:
             prompt += "Agent (Your first question as JSON response):"
        return prompt

    def summarize_interview(self):
        full_transcript = "\n".join([f"{item['speaker']}: {item['text']}" for item in self.session_log])
        summary_prompt = (
            f"Summarize the following interview transcript and extract key information. "
            f"Return ONLY a valid JSON object with these keys: name, interest_level, readiness, background, summary.\n\n"
            f"Transcript:\n{full_transcript}"
        )
        llm_summary_response = self._clean_llm_response(get_llm_response(summary_prompt))
        try:
            self.extracted_data = json.loads(llm_summary_response)
        except json.JSONDecodeError:
            self._log_interaction("System", "Failed to parse summary JSON.")
            self.extracted_data = {"error": "Failed to parse summary", "raw_summary": llm_summary_response}

    def save_session_log(self):
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = os.path.join(self.log_dir, f"interview_{timestamp_str}.json")
        session_data = {
            "session_start_time": self.session_log[0]["timestamp"] if self.session_log else "N/A",
            "session_end_time": datetime.datetime.now().isoformat(),
            "transcript": self.session_log,
            "summary_data": self.extracted_data,
        }
        with open(log_filename, "w") as f:
            json.dump(session_data, f, indent=4)
        print(f"Interview session logged to {log_filename}")