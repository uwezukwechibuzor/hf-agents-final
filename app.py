import os
import time
import gradio as gr
import requests
import pandas as pd
from groq import Groq
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel

# --- Constants ---
DEFAULT_API_URL = "https://" + "agents-course-unit4-scoring.hf.space"

# IMPORTANT: Update this to your actual public GitHub repo URL before submitting
GITHUB_REPO_URL = "https://github.com/uwezukwechibuzor/hf-agents-final"
HF_USERNAME = "Uwezukwe"


# --- Agent Definition ---
class BasicAgent:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set!")

        print("BasicAgent initialized with Groq...")
        self.model = LiteLLMModel(
            model_id="groq/openai/gpt-oss-120b",
            api_key=api_key,
        )
        self.agent = CodeAgent(
            tools=[DuckDuckGoSearchTool()],
            model=self.model,
            additional_authorized_imports=["pandas", "numpy", "math", "re", "openpyxl"],
            max_steps=8,
        )

    def __call__(self, question: str) -> str:
        print(f"Agent received question (first 60 chars): {question[:60]}...")
        prompt = (
            "Solve the following task carefully using your tools (web search or Python code) if needed. "
            "CRITICAL INSTRUCTION: Return ONLY the exact final answer. "
            "Do NOT include explanations, full sentences, units (unless requested), "
            "markdown formatting, or the words 'FINAL ANSWER'.\n\n"
            f"Question: {question}"
        )
        answer = str(self.agent.run(prompt)).strip()
        print(f"Agent returning answer: {answer}")
        # Brief pause to avoid hitting Groq free-tier tokens-per-minute limits
        time.sleep(3)
        return answer


def transcribe_audio(file_path: str) -> str:
    """Uses Groq Whisper to transcribe attached .mp3 files."""
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                file=(file_path, audio_file.read()),
                model="whisper-large-v3-turbo",
            )
        return transcript.text
    except Exception as e:
        print(f"Audio transcription error for {file_path}: {e}")
        return ""


def run_and_submit_all():
    """
    Fetches all questions, downloads attached files, runs BasicAgent on them,
    submits all answers, and displays the results.
    """
    username = HF_USERNAME
    agent_code = GITHUB_REPO_URL

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    # 1. Instantiate Agent
    try:
        agent = BasicAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None

    # 2. Fetch Questions
    print(f"Fetching questions from: {questions_url}")
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
            return "Fetched questions list is empty or invalid format.", None
        print(f"Fetched {len(questions_data)} questions.")
    except Exception as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None

    # 3. Run your Agent
    results_log = []
    answers_payload = []
    os.makedirs("downloads", exist_ok=True)

    print(f"Running agent on {len(questions_data)} questions...")
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        file_name = item.get("file_name")

        if not task_id or question_text is None:
            print(f"Skipping item with missing task_id or question: {item}")
            continue

        # Download and process attached files (.mp3, .xlsx, .py, .png)
        if file_name:
            local_path = os.path.join("downloads", file_name)
            try:
                file_url = f"{api_url}/files/{task_id}"
                file_resp = requests.get(file_url, timeout=15)
                if file_resp.status_code == 200:
                    with open(local_path, "wb") as f:
                        f.write(file_resp.content)
                    print(f"Downloaded {file_name} to {local_path}")

                    if file_name.endswith(".mp3"):
                        transcript = transcribe_audio(local_path)
                        question_text += f"\n\n[Audio Transcript from {file_name}]: {transcript}"
                    else:
                        question_text += (
                            f"\n\n[Attached file downloaded to local path: '{local_path}'. "
                            f"Use Python code to inspect or read this file if needed.]"
                        )
            except Exception as e:
                print(f"Failed to download file {file_name}: {e}")

        try:
            submitted_answer = agent(question_text)
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({
                "Task ID": task_id,
                "Question": question_text[:100] + "..." if len(question_text) > 100 else question_text,
                "Submitted Answer": submitted_answer,
            })
        except Exception as e:
            print(f"Error running agent on task {task_id}: {e}")
            results_log.append({
                "Task ID": task_id,
                "Question": question_text[:100] + "...",
                "Submitted Answer": f"AGENT ERROR: {e}",
            })

    if not answers_payload:
        return "Agent did not produce any answers to submit.", pd.DataFrame(results_log)

    # 4. Prepare Submission
    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload,
    }
    print(f"Agent finished. Submitting {len(answers_payload)} answers for user '{username}'...")

    # 5. Submit
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        print("Submission successful.")
        return final_status, pd.DataFrame(results_log)
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except Exception:
            error_detail += f" Response: {e.response.text[:500]}"
        return f"Submission Failed: {error_detail}", pd.DataFrame(results_log)
    except Exception as e:
        return f"Submission Failed: {e}", pd.DataFrame(results_log)


# --- Build Gradio Interface ---
with gr.Blocks() as demo:
    gr.Markdown("# Groq Agent Evaluation Runner (Local)")
    gr.Markdown(
        f"""
        **Submitting as:** `{HF_USERNAME}`  
        **Code Repository:** `{GITHUB_REPO_URL}`  

        Click **Run Evaluation & Submit All Answers** below to fetch the 20 GAIA questions, run your Groq agent, and submit your answers to the leaderboard.
        """
    )

    run_button = gr.Button("Run Evaluation & Submit All Answers", variant="primary")

    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    run_button.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table],
    )

if __name__ == "__main__":
    print("\n" + "-" * 30 + " App Starting " + "-" * 30)
    demo.launch()
