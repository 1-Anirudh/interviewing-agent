import json
import datetime
import os
import re

# Assume these are your existing, correctly implemented functions
from ..tts.pytt import speak
from ..stt.whis import listen
from ..llm.phi3 import get_llm_response


class InterviewOrchestrator:
    """
    Orchestrates a goal-driven AI interview.

    This simplified version uses a clear, two-step LLM process for each turn:
    1. EVALUATE & EXTRACT: Analyze the candidate's last response to see if
       the current goal is met and to extract key information.
    2. GENERATE ACTION: Based on the current goal, generate the next question
       or decide to end the interview.
    """
    def __init__(self):
        # --- Configuration ---
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.listen_duration = 20
        self.max_attempts_per_goal = 3
        self.max_total_turns = 30  # Safety break for the entire interview

        # --- State Management ---
        self.session_log = []
        self.extracted_data = {}
        self.is_finished = False
        self.last_candidate_response = None
        
        # --- Goal Management ---
        self.interview_goals = [
            "Candidate's full name",
            "Candidate's brief background",
            "Candidate's interest in joining the program",
            "Candidate's experience with data science or AI",
            "Candidate's short-term and long-term goals",
            "Candidate's readiness to start immediately"
        ]
        self.current_goal_index = 0
        self.goal_attempts = {goal: 0 for goal in self.interview_goals}
        self.total_turns = 0

    # ==========================================================================
    # 1. PRIMARY ORCHESTRATION LOGIC
    # ==========================================================================

    def start(self):
        """High-level orchestrator for the entire interview."""
        self._log("System", "Starting AI Interview Agent.")
        speak("Hello, and welcome to your AI interview. Let's begin.")

        while not self.is_finished and self.total_turns < self.max_total_turns:
            self._process_turn()
            self.total_turns += 1
        
        self._wrap_up()

    def _process_turn(self):
        """
        Handles a single agent-candidate interaction turn.
        Guarantees:
        - First turn always asks/speaks.
        - All ask-type actions are spoken and listened to.
        - Goal attempts and responses are tracked.
        """
        # --- Step 1: Determine current goal ---
        current_goal = self._get_current_goal()
        if not current_goal:
            self.is_finished = True
            speak("We've covered all our questions for today. Thank you!")
            return

        # --- Step 2: Evaluate last response if available ---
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

        # --- Step 3: Check max attempts for goal ---
        if self.goal_attempts.get(current_goal, 0) >= self.max_attempts_per_goal:
            self._log("System", f"Max attempts reached for '{current_goal}'. Moving to next goal.")
            self.current_goal_index += 1
            follow_up_reason = None

        # --- Step 4: Get the goal for the next action ---
        next_goal = self._get_current_goal()
        if not next_goal:
            self.is_finished = True
            speak("We've covered all our questions for today. Thank you!")
            return

        # --- Step 5: Generate LLM action ---
        next_action = self._generate_next_action(next_goal, reason=follow_up_reason)
        action = next_action.get("action", "end_interview")
        content = next_action.get("content", "It seems we've covered everything. Thank you.")

        # --- Step 6: Handle end-of-interview ---
        if action == "end_interview":
            self.is_finished = True
            speak(content)
            return

        # --- Step 7: Handle ask-type actions directly ---
        if action in ["ask_question", "ask_name", "confirm_name", "request_clarification",
                    "steer_back", "follow_up"]:
            content_text = content.get("text", str(content)) if isinstance(content, dict) else str(content)
            self._log("Agent", f"[Action: {action}] {content_text}", goal=next_goal)
            speak(content_text)

            response = listen(duration=self.listen_duration)
            if not response or response.strip() == "":
                response = "[No response]"
                self.consecutive_silence += 1
                if self.consecutive_silence >= getattr(self, "max_silence", 2):
                    speak("I'm not getting a response. Let's move on to the next question.")
                else:
                    speak("I didn't catch that. Could you please repeat your answer?")
            else:
                self.consecutive_silence = 0

            # Update state
            self.last_candidate_response = response
            self.goal_attempts[next_goal] = self.goal_attempts.get(next_goal, 0) + 1
            if not hasattr(self, "goal_responses"):
                self.goal_responses = {goal: "" for goal in self.interview_goals}
            self.goal_responses[next_goal] += f"{response}. "
            return

        # --- Step 8: Handle FAQ responses ---
        if action == "answer_faq":
            self._log("Agent", f"[Action: {action}] {content}", goal=next_goal)
            speak(content)
            response = listen(duration=self.listen_duration) or "[No response after FAQ]"
            self._log("Candidate", response, goal=next_goal)
            self.last_candidate_response = response
            return

        # --- Step 9: Unknown action fallback ---
        self._log("System", f"Unknown action '{action}' for goal '{next_goal}'. Content: {content}")


# ==========================================================================

    def _wrap_up(self):
        """Finalizes the interview, summarizes, and saves logs."""
        self._log("System", "Interview concluded.")
        self.save_session_log()
        speak("Thank you for your time. The interview is now complete. Goodbye.")
        print("Final extracted data:", json.dumps(self.extracted_data, indent=2))

    # ==========================================================================
    # 2. LLM INTERACTION METHODS
    # ==========================================================================

    def _evaluate_response(self, goal, response):
        """
        [LLM Call 1] Analyzes the candidate's response to evaluate goal completion.
        """
        prompt = f"""
You are an intelligent analysis assistant. Your task is to gently evaluate a candidate's response during an interview.

**Current Interview Goal:** {goal}
**Candidate's Latest Response:** "{response}"

**Your Job:**
1.  **Assess Progress:** Has the candidate made reasonable progress toward the goal?
2.  **Extract Information:** Pull out the most relevant piece of information.
3.  **Provide a Reason:** If the goal is not met, explain why.

**Instructions for Output:**
- Return your analysis as a single, valid JSON object.
- The JSON must have two keys: `goal_satisfied` (boolean) and `extracted_info` (string).
- **If and only if `goal_satisfied` is `false`**, you MUST add a third key, `reason` (string), briefly explaining why the response was insufficient.

**Example 1 (Goal NOT met):**
Goal: "Candidate's full name"
Response: "You can just call me Aditya."
Output: {{"goal_satisfied": false, "extracted_info": "Aditya", "reason": "The candidate only provided a first name, not their full name."}}

**Example 2 (Goal met):**
Goal: "Candidate's readiness to start immediately"
Response: "Yes, I can start as soon as next week."
Output: {{"goal_satisfied": true, "extracted_info": "Can start next week."}}
"""
        
        llm_response_str = get_llm_response(prompt)
        return self._parse_json(llm_response_str, default={"goal_satisfied": False, "extracted_info": ""})

    def _generate_next_action(self, goal, reason=None):
            """
            [LLM Call 2] Generates a question, using a reason for more specific follow-ups.
            """
            recent_history = "\n".join([f"{item['speaker']}: {item['text']}" for item in self.session_log[-4:]])
            
            # Conditionally add the reason to the prompt
            reason_prompt_section = f"""
    **Reason for Follow-up:** {reason}
    Your task is to use this reason to ask a more specific follow-up question.
    """ if reason else """
    **Your Task:**
    Your task is to ask a natural, friendly question to address the "Immediate Focus".
    """

            prompt = f"""
    You are a warm and engaging AI Interview Agent.

    **Your Immediate Focus (Current Goal):** {goal}

    **Recent Conversation:**
    {recent_history}
    {reason_prompt_section}
    **Output Format:**
    Return ONLY a valid JSON object with the keys "action" and "content".

    **Example (with a reason):**
    {{"action": "ask_question", "content": "Thank you for that. Could you please provide your last name as well?"}}

    **Example (without a reason):**
    {{"action": "ask_question", "content": "Great, let's move on. Could you tell me a bit about your background?"}}
    """
            llm_response_str = get_llm_response(prompt)
            return self._parse_json(llm_response_str, default={"action": "end_interview", "content": "We seem to have an issue. Let's end here for now."})

    # ==========================================================================
    # 3. HELPER & UTILITY METHODS
    # ==========================================================================

    def _get_current_goal(self):
        """Safely gets the current goal string from the list."""
        if 0 <= self.current_goal_index < len(self.interview_goals):
            return self.interview_goals[self.current_goal_index]
        return None

    def _log(self, speaker, text, goal=None):
        """Logs an interaction to the console and the session log."""
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "speaker": speaker,
            "text": text,
            "goal_context": goal
        }
        self.session_log.append(entry)
        goal_info = f" (Goal: {goal})" if goal else ""
        print(f"[{speaker}]{goal_info}: {text}")

    def _parse_json(self, json_string, default=None):
        """A robust utility to parse JSON from LLM responses."""
        self._log("LLM_RAW", json_string)
        try:
            # Clean up markdown code blocks if they exist
            match = re.search(r'```json\s*(\{.*?\})\s*```', json_string, re.DOTALL)
            if match:
                json_string = match.group(1)
            
            # Find the first '{' and the last '}' to isolate the JSON object
            start = json_string.find('{')
            end = json_string.rfind('}')
            if start != -1 and end != -1:
                return json.loads(json_string[start:end+1])
        except (json.JSONDecodeError, TypeError):
            self._log("System", f"JSON parsing failed for: {json_string}")
            return default
        return default

    def save_session_log(self):
        """Saves the complete session transcript and extracted data to a file."""
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = os.path.join(self.log_dir, f"interview_{timestamp_str}.json")
        session_data = {
            "transcript": self.session_log,
            "final_extracted_data": self.extracted_data
        }
        with open(log_filename, "w") as f:
            json.dump(session_data, f, indent=4)
        print(f"Interview session logged to {log_filename}")