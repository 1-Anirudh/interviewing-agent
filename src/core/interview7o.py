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
        self.current_goal = None
        self.previous_questions = set()
        self.consecutive_off_topic = 0
        self.max_off_topic = 2
        
        # --- Goal Management ---
        # Split name and background into separate goals
        self.interview_goals = [
            "Candidate's name",
            "Candidate's brief background",
            "Candidate's interest in joining the program",
            "Candidate's experience with data science or AI",
            "Candidate's short-term goals",
            "Candidate's long-term goals",
            "Candidate's readiness to start immediately and availability"
        ]
        self.goals_remaining = self.interview_goals.copy()
        self.goal_attempts = {goal: 0 for goal in self.interview_goals}
        self.goal_responses = {goal: [] for goal in self.interview_goals}
        self.current_goal_index = 0
        
        # Extracted information
        self.candidate_name = None
        
        # --- Attempt & Failure Limits ---
        self.total_attempts = 0
        self.max_total_attempts = 30
        self.max_attempts_per_goal = 2  # Reduced to prevent too many repetitions
        self.consecutive_llm_failures = 0
        self.max_llm_failures = 3
        self.consecutive_silence = 0
        self.max_silence = 2

        # --- FAQ Data ---
        self.faq_data = {
            "cost": "The cost of the program is $10,000. We also offer various payment plans and scholarships.",
            "technical background": "No, a technical background is not strictly required. We welcome applicants from diverse fields, and our program is designed to bring everyone up to speed.",
            "part-time": "Yes, you can definitely do this program part-time. We have flexible schedules to accommodate working professionals.",
            "stipend": "The stipend is $1,000/month during training.",
            "duration": "The program duration is 6 months of intensive training followed by a 3-month internship.",
            "curriculum": "Our curriculum covers machine learning, deep learning, data engineering, and practical deployment of AI solutions.",
            "job placement": "We have a 85% job placement rate within 3 months of program completion, with an average starting salary of $85,000."
        }

        # --- System Prompt & LLM ---
        self.system_prompt = self._create_system_prompt()
        
        # --- Action Dispatcher ---
        self.action_handlers = {
            "ask_question": self._handle_question_action,
            "answer_faq": self._handle_answer_faq,
            "steer_back": self._handle_question_action,
            "end_interview": self._handle_end_interview,
            "follow_up": self._handle_question_action,
            "address_concern": self._handle_address_concern,
            "move_next": self._handle_move_next,  # New action to move to next goal
        }

    # ==========================================================================
    # 1. MAIN ORCHESTRATION LOGIC
    # ==========================================================================

    def start(self):
        """High-level orchestrator for the interview."""
        self._log_interaction("System", "Starting AI Interview Agent.")
        speak("Hello, and welcome to your AI interview. Let's begin.")

        # Main interview loop
        while self._is_interview_active():
            self._process_turn()
        
        self._wrap_up()

    def _process_turn(self):
        """Handles a single, complete agent-candidate interaction turn."""
        # Get the current goal
        self.current_goal = self._get_next_goal()
        if not self.current_goal:
            self._handle_end_interview("We've covered all our questions for today. Thank you for your time.")
            return

        # Check if we can extract information from the response
        if self.last_candidate_response:
            # Try to extract name if we're on the name goal
            if self.current_goal == "Candidate's name" and not self.candidate_name:
                extracted_name = self._extract_name(self.last_candidate_response)
                if extracted_name:
                    self.candidate_name = extracted_name
                    self._log_interaction("System", f"Extracted name: {self.candidate_name}")
                    # Move to next goal if we got the name
                    self._handle_move_next("Great, thank you for providing your name.", self.current_goal)
                    return
            
            # Check if candidate response contains an FAQ query
            faq_match = self._check_faq(self.last_candidate_response)
            if faq_match:
                # Fix: Add the action_type parameter
                self._handle_answer_faq(faq_match, self.current_goal, "answer_faq")
                return
                
            # Check if the response is relevant to the interview
            relevance = self._assess_relevance(self.last_candidate_response)
            if relevance == "irrelevant":
                self.consecutive_off_topic += 1
                if self.consecutive_off_topic >= self.max_off_topic:
                    # Too many off-topic responses, steer back firmly
                    steer_prompt = self._create_steer_back_prompt()
                    llm_response = get_llm_response(steer_prompt)
                    action, content = self._parse_llm_response(llm_response)
                    handler = self.action_handlers.get(action, self._handle_unknown_action)
                    handler(content, self.current_goal, action)
                    return
            else:
                self.consecutive_off_topic = 0
                
                # If relevant but not FAQ, check if it's a concern that should be addressed
                if relevance == "concern":
                    concern_prompt = self._create_concern_address_prompt()
                    llm_response = get_llm_response(concern_prompt)
                    action, content = self._parse_llm_response(llm_response)
                    if action == "address_concern":
                        self._handle_address_concern(content, self.current_goal, action)
                        return

        # Construct prompt and get LLM response
        orchestration_prompt = self._construct_orchestration_prompt()
        llm_response = get_llm_response(orchestration_prompt)
        
        # Parse and handle the LLM response
        action, content = self._parse_llm_response(llm_response)
        handler = self.action_handlers.get(action, self._handle_unknown_action)
        handler(content, self.current_goal, action)

    def _wrap_up(self):
        """Finalizes the interview, summarizes, and saves logs."""
        if not self.interview_finished:
            speak("Thank you for completing the interview. Generating summary now.")
        
        self._log_interaction("Agent", "Summarizing interview...")
        self.summarize_interview()
        self.save_session_log()
        speak("The interview summary has been generated and saved. Goodbye!")
        self._log_interaction("System", "Interview concluded.")

    def _is_interview_active(self):
        """Determines if the main interview loop should continue."""
        if self.interview_finished:
            return False
            
        if self.total_attempts >= self.max_total_attempts:
            self._log_interaction("System", "Max total attempts reached. Ending interview.")
            return False
            
        if self.consecutive_llm_failures >= self.max_llm_failures:
            self._log_interaction("System", "Max LLM failures reached. Ending interview.")
            return False
            
        return True

    # ==========================================================================
    # 2. ACTION HANDLER METHODS
    # ==========================================================================

    def _handle_question_action(self, content, goal, action_type):
        """
        Unified handler for all question-asking actions (ask_question, steer_back, follow_up).
        Speaks the content and then listens for a response.
        """
        # Ensure content is a string
        if isinstance(content, dict):
            content_text = content.get('text', str(content))
        else:
            content_text = str(content)
        
        # Check if we've asked this question before to avoid repetition
        question_hash = hash(content_text.strip().lower())
        if question_hash in self.previous_questions:
            self._log_interaction("System", f"Question already asked: {content_text}")
            # If we've already asked this question, move to next goal
            self._handle_move_next("Let's move on to the next question.", goal)
            return
        
        self.previous_questions.add(question_hash)
        self._log_interaction("Agent", content_text, goal=goal, action=action_type)
        speak(content_text)
        
        response = listen(duration=self.listen_duration)
        if not response or response.strip() == "":
            self.consecutive_silence += 1
            if self.consecutive_silence >= self.max_silence:
                response = "[No response]"
                speak("I'm not getting a response. Let's move on to the next question.")
                self._handle_move_next("", goal)
            else:
                response = "[No response]"
                speak("I didn't catch that. Could you please repeat your answer?")
        else:
            self.consecutive_silence = 0
            
        self._log_interaction("Candidate", response, goal=goal)
        self.last_candidate_response = response
        self.goal_attempts[goal] += 1
        self.total_attempts += 1
        
        # Store the response for this goal only if it's not empty
        if response != "[No response]":
            self.goal_responses[goal].append(response)

    def _handle_answer_faq(self, content, goal, action_type):
        """Handles FAQ responses."""
        self._log_interaction("Agent", content, goal=goal, action=action_type)
        speak(content)
        # After answering an FAQ, we need to listen for a response
        response = listen(duration=self.listen_duration)
        if not response or response.strip() == "":
            response = "[No response after FAQ]"
        self._log_interaction("Candidate", response, goal=goal)
        self.last_candidate_response = response
        self.total_attempts += 1

    def _handle_address_concern(self, content, goal, action_type):
        """Handles addressing valid candidate concerns."""
        self._log_interaction("Agent", content, goal=goal, action=action_type)
        speak(content)
        # After addressing a concern, listen for a response
        response = listen(duration=self.listen_duration)
        if not response or response.strip() == "":
            response = "[No response after addressing concern]"
        self._log_interaction("Candidate", response, goal=goal)
        self.last_candidate_response = response
        self.total_attempts += 1

    def _handle_move_next(self, content, goal, action_type="move_next"):
        """Handles moving to the next goal."""
        if content:
            self._log_interaction("Agent", content, goal=goal, action=action_type)
            speak(content)
        
        # Mark the current goal as complete and move to the next one
        self._mark_goal_complete(goal)
        self.last_candidate_response = None
        self.total_attempts += 1

    def _handle_end_interview(self, content, goal=None, action_type="end_interview"):
        """Handles the 'end_interview' action."""
        self._log_interaction("Agent", content, goal=goal, action=action_type)
        speak(content)
        self.interview_finished = True

    def _handle_unknown_action(self, content, goal, action_type):
        """Handles any unexpected or malformed action from the LLM gracefully."""
        error_message = f"Unknown action received: {action_type}. Content: {content}"
        self._log_interaction("System", error_message, goal=goal)
        
        # Default to moving to next question if action is unknown
        self._handle_move_next("Let's move on to the next question.", goal)

    # ==========================================================================
    # 3. HELPER & UTILITY METHODS
    # ==========================================================================

    def _create_system_prompt(self):
        goals_list = "\n".join([f"- {goal}" for goal in self.interview_goals])
        faq_list = "\n".join([f"- {q}: {a}" for q, a in self.faq_data.items()])
        
        return f"""
You are an AI Interview Agent for LunarTech's AI/Data Science bootcamps.

Primary goals of the interview (in order):
{goals_list}

FAQ Database:
{faq_list}

CRITICAL INSTRUCTIONS:
1. Ask one clear question at a time, aligned to the current goal.
2. If candidate asks an FAQ, return "action":"answer_faq" with the PRECISE answer.
3. If response addresses the current goal, move to the next goal.
4. If response is incomplete, ask a follow-up question.
5. If candidate asks something not in FAQ but related to the program, respond helpfully.
6. If candidate goes completely off-topic, politely steer back to the interview.
7. Return JSON ONLY with keys "action" and "content". 
8. The JSON must be properly formatted with quotes around both keys and values.
9. Example of valid JSON: {{"action": "ask_question", "content": "What is your name?"}}
10. Allowed actions: 
   - "ask_question": Ask a new question about the current goal
   - "answer_faq": Answer a frequently asked question
   - "steer_back": Politely steer conversation back to interview topics
   - "follow_up": Ask a follow-up question on the same goal
   - "address_concern": Address a valid candidate concern about the program
   - "move_next": Move to the next goal (use when current goal is satisfied)
   - "end_interview": End the interview when all goals are covered
11. Avoid repeating questions that have already been asked.
12. If a goal has been sufficiently addressed, move to the next one.
13. DO NOT assume responses for goals that haven't been asked yet.
14. DO NOT generate fictional responses or attribute responses to incorrect goals.

Current conversation context will be provided below.
"""

    def _extract_name(self, text):
        """
        Attempts to extract a name from the candidate's response.
        Returns the name if found, otherwise None.
        """
        # Simple name extraction - look for patterns that might indicate a name
        patterns = [
            r"my name is ([A-Z][a-z]+ [A-Z][a-z]+)",
            r"i am ([A-Z][a-z]+ [A-Z][a-z]+)",
            r"i'm ([A-Z][a-z]+ [A-Z][a-z]+)",
            r"call me ([A-Z][a-z]+ [A-Z][a-z]+)",
            r"^([A-Z][a-z]+ [A-Z][a-z]+)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None

    def _create_follow_up_prompt(self, goal):
        """Creates a prompt for getting a follow-up question for a goal."""
        return f"""
Based on the current interview goal and previous responses, generate a follow-up question.

Current Goal: {goal}
Previous Responses: {self.goal_responses[goal]}

Return JSON with "action" and "content". Action should be "follow_up".
"""

    def _create_steer_back_prompt(self):
        """Creates a prompt for steering back to the interview after off-topic responses."""
        return f"""
The candidate has been going off-topic. Please politely steer the conversation back to the interview goals.

Current Goal: {self.current_goal}
Previous Responses: {self.goal_responses.get(self.current_goal, '')}

Return JSON with "action":"steer_back" and appropriate content.
"""

    def _create_concern_address_prompt(self):
        """Creates a prompt for addressing candidate concerns."""
        return f"""
The candidate has expressed a concern about the program. Please address it appropriately while keeping the interview on track.

Candidate's concern: {self.last_candidate_response}
Current Goal: {self.current_goal}

Return JSON with "action":"address_concern" and appropriate content.
"""

    def _assess_relevance(self, response):
        """
        Assesses whether a candidate response is relevant to the interview.
        Returns: "relevant", "concern", or "irrelevant"
        """
        response_lower = response.lower()
        
        # Check if it's completely irrelevant (e.g., favorite actress)
        irrelevant_terms = ["actress", "actor", "movie", "sport", "hobby", "music", "food", "weather"]
        if any(term in response_lower for term in irrelevant_terms):
            return "irrelevant"
            
        # Check if it's a concern about the program
        concern_terms = ["concern", "worry", "problem", "issue", "hesitant", "unsure", "doubt", "question"]
        program_terms = ["program", "course", "bootcamp", "training", "curriculum", "cost", "fee", "time", "schedule"]
        
        if (any(term in response_lower for term in concern_terms) and 
            any(term in response_lower for term in program_terms)):
            return "concern"
            
        # Default to relevant
        return "relevant"

    def _log_interaction(self, speaker, text, goal=None, action=None):
        timestamp = datetime.datetime.now().isoformat()
        entry = {
            "timestamp": timestamp, 
            "speaker": speaker, 
            "text": text,
            "action": action
        }
        if goal:
            entry["goal"] = goal
        self.session_log.append(entry)
        action_info = f" [{action}]" if action else ""
        print(f"[{speaker}{action_info}]: {text}")

    def _get_next_goal(self):
        if self.current_goal_index < len(self.interview_goals):
            goal = self.interview_goals[self.current_goal_index]
            if self.goal_attempts[goal] < self.max_attempts_per_goal:
                return goal
            else:
                self._log_interaction("System", f"Max attempts reached for goal: {goal}. Moving on.")
                self.current_goal_index += 1
                return self._get_next_goal()
        return None  # All goals exhausted

    def _mark_goal_complete(self, goal):
        """Mark a goal as complete and move to the next one."""
        if goal in self.interview_goals:
            index = self.interview_goals.index(goal)
            if index == self.current_goal_index:
                self.current_goal_index += 1
                self._log_interaction("System", f"Goal completed: {goal}. Moving to next goal.")

    def _check_faq(self, candidate_response):
        candidate_response_lower = candidate_response.lower()
        for key, answer in self.faq_data.items():
            # Using regex for slightly better matching (word boundaries)
            if re.search(r'\b' + re.escape(key.lower()) + r'\b', candidate_response_lower):
                return answer
        return None

    def _clean_llm_response(self, text):
        """
        Extracts JSON from LLM response, handling various malformed cases.
        """
        # First, try to extract JSON from markdown code blocks
        match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1)
        
        # Try to find JSON without code blocks
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return match.group(0)
        
        # If no JSON found, try to fix common JSON issues
        # Look for something that resembles JSON
        lines = text.strip().split('\n')
        json_lines = []
        in_json = False
        
        for line in lines:
            if '{' in line and not in_json:
                in_json = True
                json_lines.append(line[line.find('{'):])
            elif in_json:
                if '}' in line:
                    json_lines.append(line[:line.find('}') + 1])
                    break
                else:
                    json_lines.append(line)
        
        if json_lines:
            return '\n'.join(json_lines)
        
        # Last resort: return the original text
        return text.strip()

    def _parse_llm_response(self, llm_response_text, is_retry=False):
        self._log_interaction("LLM_RAW", llm_response_text)
        cleaned_text = self._clean_llm_response(llm_response_text)

        try:
            # Try to parse as-is first
            data = json.loads(cleaned_text)
            self.consecutive_llm_failures = 0
            action = self._normalize_action(data.get("action"))
            content = data.get("content", "I'm not sure how to respond to that.")
            return action, content
        except (json.JSONDecodeError, AttributeError) as e:
            self.consecutive_llm_failures += 1
            self._log_interaction("System", f"JSON parsing error: {str(e)}")
            
            # Try to fix common JSON issues
            try:
                # Fix missing quotes around strings
                fixed_text = re.sub(r'(\w+):\s*([^"\s][^,}]*)(?=[,}])', r'"\1": "\2"', cleaned_text)
                # Fix unquoted values
                fixed_text = re.sub(r':\s*([^"\d][^,}]*)(?=[,}])', r': "\1"', fixed_text)
                
                data = json.loads(fixed_text)
                self.consecutive_llm_failures = 0
                action = self._normalize_action(data.get("action"))
                content = data.get("content", "I'm not sure how to respond to that.")
                return action, content
            except (json.JSONDecodeError, AttributeError):
                # If fixing didn't work, try to extract action and content manually
                action_match = re.search(r'"action"\s*:\s*"([^"]*)"', cleaned_text, re.IGNORECASE)
                content_match = re.search(r'"content"\s*:\s*"([^"]*)"', cleaned_text, re.IGNORECASE)
                
                if action_match and content_match:
                    action = self._normalize_action(action_match.group(1))
                    content = content_match.group(1)
                    self.consecutive_llm_failures = 0
                    return action, content
                
                if not is_retry and self.consecutive_llm_failures < self.max_llm_failures:
                    self._log_interaction("System", "LLM response was not valid JSON. Retrying.")
                    # The repair prompt is simpler; we just need to re-state the last thing said.
                    history = f"History: {json.dumps(self.session_log[-3:])}"  # last 3 interactions
                    repair_prompt = f"The previous output was not valid JSON. Please respond to the last user input correctly. The user said: '{self.last_candidate_response}'.\n{history}\nReturn ONLY valid JSON with 'action' and 'content' keys."
                    new_response = get_llm_response(repair_prompt)
                    return self._parse_llm_response(new_response, is_retry=True)
                else:
                    self._log_interaction("System", "Max LLM failures reached. Using fallback.")
                    # Generate a generic question based on the current goal
                    if self.current_goal:
                        content = f"Could you tell me more about {self.current_goal.lower()}?"
                        return "ask_question", content
                    else:
                        return "unknown", "LLM parsing failed."

    def _normalize_action(self, action):
        if not action:
            return "unknown"
            
        action_str = str(action).lower().strip()
        if "ask" in action_str or "question" in action_str:
            return "ask_question"
        if "faq" in action_str or "answer" in action_str:
            return "answer_faq"
        if "steer" in action_str or "back" in action_str:
            return "steer_back"
        if "follow" in action_str or "up" in action_str:
            return "follow_up"
        if "address" in action_str or "concern" in action_str:
            return "address_concern"
        if "move" in action_str or "next" in action_str:
            return "move_next"
        if "end" in action_str or "finish" in action_str or "complete" in action_str:
            return "end_interview"
        return "unknown"

    def _construct_orchestration_prompt(self):
        # Use only the last few turns to keep the prompt concise
        recent_history = self.session_log[-6:]  # Last 3 exchanges
        current_conversation = "\n".join([f"{item['speaker']}: {item['text']}" for item in recent_history])
        
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Current Goal: {self.current_goal}\n\n"
            f"Recent Conversation History:\n{current_conversation}\n\n"
        )
        
        if self.last_candidate_response is not None:
            prompt += f"Candidate: {self.last_candidate_response}\nAgent (JSON response only):"
        else:
            prompt += "Agent (Your first question as JSON response):"
            
        return prompt

    def summarize_interview(self):
        # Create a more accurate summary by using the actual responses for each goal
        summary_data = {
            "name": self.candidate_name or "Not provided",
            "interest_level": "Unknown",
            "readiness": "Unknown",
            "background": " ".join(self.goal_responses.get("Candidate's brief background", [])),
            "summary": {}
        }
        
        # Extract information from actual responses
        for goal, responses in self.goal_responses.items():
            if responses:
                summary_data["summary"][goal] = " ".join(responses)
        
        self.extracted_data = summary_data

    def save_session_log(self):
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = os.path.join(self.log_dir, f"interview_{timestamp_str}.json")
        session_data = {
            "session_start_time": self.session_log[0]["timestamp"] if self.session_log else "N/A",
            "session_end_time": datetime.datetime.now().isoformat(),
            "transcript": self.session_log,
            "summary_data": self.extracted_data,
            "goal_responses": self.goal_responses,
        }
        with open(log_filename, "w") as f:
            json.dump(session_data, f, indent=4)
        print(f"Interview session logged to {log_filename}")