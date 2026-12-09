import ast
import os
import re
import time
import json
import wikipedia
import gradio as gr
import requests
import pandas as pd
from groq import Groq, RateLimitError, BadRequestError
from ddgs import DDGS
from youtube_transcript_api import YouTubeTranscriptApi
from smolagents import CodeAgent, Model, ChatMessage, tool

# --- Constants ---
DEFAULT_API_URL = "https://" + "agents-course-unit4-scoring.hf.space"
GITHUB_REPO_URL = "https://" + "github.com/uwezukwechibuzor/hf-agents-final"
HF_USERNAME = "Uwezukwe"

def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def extract_python_code(raw: str) -> str:
    """Pull executable Python out of gpt-oss tool-call payloads.

    The model often returns arguments as
    {"name": "python", "arguments": <unquoted code> "}
    instead of JSON. CodeAgent then tries to run that wrapper and fails.
    """
    text = (raw or "").strip()
    if not text:
        return text

    fenced = re.search(r"```(?:python|py)?\s*\n?(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    if text.startswith("<code>") and text.endswith("</code>"):
        text = text[len("<code>"):-len("</code>")].strip()

    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        code = parsed.get("code")
        arguments = parsed.get("arguments")
        if code is None and isinstance(arguments, dict):
            code = arguments.get("code")
        if code is None and isinstance(arguments, str):
            code = arguments
        if isinstance(code, str) and code.strip():
            return extract_python_code(code)

    stripped = re.sub(
        r'^\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*',
        "",
        text,
        count=1,
        flags=re.DOTALL,
    )
    if stripped != text:
        stripped = re.sub(r'\s*"\s*\}\s*$', "", stripped.strip())
        stripped = re.sub(r"\s*\}\s*$", "", stripped.strip())
        return extract_python_code(stripped)

    code_field = re.search(r'"code"\s*:\s*', text)
    if code_field and not _is_valid_python(text):
        tail = text[code_field.end():].strip()
        if tail.startswith('"') or tail.startswith("'"):
            quote = tail[0]
            tail = tail[1:]
            tail = re.sub(rf"{quote}\s*\}}\s*$", "", tail)
        else:
            tail = re.sub(r"\s*\}\s*$", "", tail)
        return extract_python_code(tail)

    embedded = re.search(r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:', text)
    if embedded and embedded.start() > 0:
        return extract_python_code(text[embedded.start():])

    lines = text.splitlines()
    while lines and lines[-1].strip() in {'"}', "}", '"', "'}", "'}"}:
        lines.pop()
    candidate = "\n".join(lines).strip()
    if candidate and _is_valid_python(candidate):
        return candidate
    return text


def _code_message(raw: str) -> ChatMessage:
    code = extract_python_code(raw)
    if "<code>" in code and "</code>" in code:
        return ChatMessage(role="assistant", content=code)
    return ChatMessage(role="assistant", content=f"<code>\n{code}\n</code>")


# --- Direct Groq Wrapper Tuned for openai/gpt-oss-20b ---
class FastGroqModel(Model):
    def __init__(self, model_id: str, api_key: str):
        super().__init__()
        self.model_id = model_id
        self.client = Groq(api_key=api_key, max_retries=0, timeout=30.0)
        self.api_tools = [
            {
                "type": "function",
                "function": {
                    "name": "python",
                    "description": "Execute Python code to solve the task or call tools.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            }
        ]

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        formatted_msgs = []
        for msg in messages:
            role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
            if role == "tool-call":
                role = "assistant"
            elif role == "tool-response":
                role = "user"
            content = msg.content
            if isinstance(content, list):
                content = "\n".join([c.get("text", str(c)) if isinstance(c, dict) else str(c) for c in content])
            formatted_msgs.append({"role": role, "content": str(content)})

        last_rate_limit = None
        for attempt in range(4):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=formatted_msgs,
                    tools=self.api_tools,
                    tool_choice="auto",
                    temperature=0.1,
                )
                msg = response.choices[0].message
                if msg.tool_calls:
                    return _code_message(msg.tool_calls[0].function.arguments or "")
                return _code_message(msg.content or "")
            except RateLimitError as e:
                if "tokens per day" in str(e).lower():
                    raise
                last_rate_limit = e
                wait = 15 * (attempt + 1)
                print(f"TPM limit hit, waiting {wait}s before retry ({attempt + 1}/4)...")
                time.sleep(wait)
            except BadRequestError as e:
                err_body = getattr(e, "body", {}) or {}
                failed = err_body.get("error", {}).get("failed_generation", "")
                if failed:
                    return _code_message(failed)
                raise
        raise last_rate_limit

# --- Lightweight Tools ---
@tool
def wiki_search(query: str) -> str:
    """Searches Wikipedia and returns the top matching page content (up to 1800 chars).
    Args:
        query: The topic, person, or event to look up on Wikipedia.
    """
    try:
        results = wikipedia.search(query, results=3)
        if not results:
            return "No Wikipedia results found."
        page = wikipedia.page(results[0], auto_suggest=False)
        query_words = {w.lower() for w in re.findall(r"[A-Za-z]{5,}", query)}
        best_section = None
        best_body = ""
        for section in page.sections:
            section_words = {w.lower() for w in re.findall(r"[A-Za-z]{5,}", section)}
            if not (query_words & section_words):
                continue
            body = page.section(section) or ""
            if len(body) > len(best_body):
                best_section = section
                best_body = body
        if best_section:
            return f"Title: {page.title}\nSection: {best_section}\nContent:\n{best_body[:1800]}"
        return f"Title: {page.title}\nContent:\n{page.content[:1800]}"
    except Exception as e:
        return f"Wikipedia lookup error: {e}"

@tool
def web_search(query: str) -> str:
    """Searches the web and returns short snippets for the top 3 results.
    Args:
        query: The search query string.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3, backend="lite"))
        if not results:
            return "No web results found."
        return "\n".join([f"- {r.get('title')}: {r.get('body')}" for r in results])[:1200]
    except Exception as e:
        return f"Web search error: {e}"

@tool
def get_youtube_transcript(video_id: str) -> str:
    """Fetches the spoken transcript of a YouTube video using its 11-character video ID.
    Args:
        video_id: The YouTube video ID (e.g., '1htKBjuUWec').
    """
    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id)
        text = " ".join([snippet.text for snippet in transcript_list])
        return text[:1800]
    except Exception as e:
        return f"Transcript error: {e}"

# --- Agent Definition ---
class BasicAgent:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set!")

        print("BasicAgent initialized with openai/gpt-oss-20b...")
        self.model = FastGroqModel(
            model_id="openai/gpt-oss-20b",
            api_key=api_key,
        )
        self.agent = CodeAgent(
            tools=[wiki_search, web_search, get_youtube_transcript],
            model=self.model,
            additional_authorized_imports=["pandas", "numpy", "math", "re", "openpyxl"],
            max_steps=4,
        )

    def __call__(self, question: str) -> str:
        print(f"\n--- Question: {question[:70]}...")
        prompt = (
            "Solve the question accurately using Python code or tools if needed. "
            "Call final_answer() with ONLY the exact final answer (a single number, word, or comma-separated list). "
            "Do NOT include sentences, explanations, markdown, or 'FINAL ANSWER'.\n\n"
            f"Question: {question}"
        )
        answer = str(self.agent.run(prompt)).strip()
        if "</think>" in answer:
            answer = answer.split("</think>")[-1].strip()
        answer = answer.strip("\"'`")
        print(f"--- Answer: {answer}")
        time.sleep(4)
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
    username = HF_USERNAME
    agent_code = GITHUB_REPO_URL
    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    try:
        agent = BasicAgent()
    except Exception as e:
        return f"Error initializing agent: {e}", None

    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
    except Exception as e:
        return f"Error fetching questions: {e}", None

    results_log = []
    answers_payload = []
    os.makedirs("downloads", exist_ok=True)

    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        file_name = item.get("file_name")

        if not task_id or question_text is None:
            continue

        if file_name:
            local_path = os.path.join("downloads", file_name)
            try:
                file_resp = requests.get(f"{api_url}/files/{task_id}", timeout=15)
                if file_resp.status_code == 200:
                    with open(local_path, "wb") as f:
                        f.write(file_resp.content)
                    if file_name.endswith(".mp3"):
                        transcript = transcribe_audio(local_path)
                        question_text += f"\n\n[Audio Transcript]: {transcript}"
                    else:
                        question_text += f"\n\n[Attached file saved at: '{local_path}'. Read it with Python.]"
            except Exception as e:
                print(f"Failed to download {file_name}: {e}")

        try:
            submitted_answer = agent(question_text)
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({
                "Task ID": task_id,
                "Question": question_text[:90] + "...",
                "Submitted Answer": submitted_answer,
            })
        except Exception as e:
            print(f"Error on task {task_id}: {e}")
            results_log.append({
                "Task ID": task_id,
                "Question": question_text[:90] + "...",
                "Submitted Answer": f"ERROR: {e}",
            })
            time.sleep(4)

    if not answers_payload:
        return "No answers produced.", pd.DataFrame(results_log)

    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload,
    }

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
        return final_status, pd.DataFrame(results_log)
    except Exception as e:
        return f"Submission Failed: {e}", pd.DataFrame(results_log)

with gr.Blocks() as demo:
    gr.Markdown("# Groq Agent Evaluation Runner (Local)")
    run_button = gr.Button("Run Evaluation & Submit All Answers", variant="primary")
    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)
    run_button.click(fn=run_and_submit_all, outputs=[status_output, results_table])

if __name__ == "__main__":
    demo.launch()
