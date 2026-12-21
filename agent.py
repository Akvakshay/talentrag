"""ReAct Agent module for TalentRAG using Groq (`openai/gpt-oss-120b`).

Implements a classic Thought / Action / Action Input / Observation / Final Answer
loop with `stop=["\\nObservation:"]`, proper `assistant` message roles, strict
guards against malformed LLM outputs or unknown tools, and three core tools:
  - search_resumes(query, min_years=0)
  - compare_candidates(candidate_a, candidate_b)
  - generate_interview_questions(candidate_name)
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from dotenv import load_dotenv
from groq import Groq

from parser import (
    BASE_DIR,
    DEFAULT_MODEL,
    JobDescription,
    get_groq_client,
)
from rag_store import ResumeRAGStore

load_dotenv(BASE_DIR / ".env")
load_dotenv()


@dataclass
class AgentStep:
    """Single ReAct reasoning/tool execution step for trace inspection."""

    step_number: int
    thought: str
    action: str | None = None
    action_input: dict[str, Any] | str | None = None
    observation: str | None = None


@dataclass
class AgentResponse:
    """Final answer and execution trace produced by the ReAct agent."""

    final_answer: str
    steps: list[AgentStep] = field(default_factory=list)
    error: str | None = None


def _parse_action_input(raw_input: str) -> dict[str, Any]:
    """Parse tool arguments safely from JSON or Python literal formats."""
    cleaned = raw_input.strip()
    if not cleaned:
        return {}

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Action Input JSON must be an object.")
    except json.JSONDecodeError:
        pass

    try:
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, SyntaxError):
        pass

    raise ValueError(
        f"Could not parse Action Input as JSON object. Received: {raw_input[:200]}"
    )


def _extract_react_fields(text: str) -> tuple[str, str | None, str | None, str | None]:
    """Parse Thought, Final Answer, Action, and Action Input from an LLM turn."""
    thought_match = re.search(
        r"Thought:\s*(.*?)(?=\n(?:Action|Final Answer):|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    thought = thought_match.group(1).strip() if thought_match else text.strip()

    final_match = re.search(
        r"Final Answer:\s*(.*)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if final_match:
        return thought, None, None, final_match.group(1).strip()

    action_match = re.search(
        r"Action:\s*([a-zA-Z0-9_]+)",
        text,
        flags=re.IGNORECASE,
    )
    if not action_match:
        return thought, None, None, None

    action_name = action_match.group(1).strip()
    input_match = re.search(
        r"Action Input:\s*(.*?)(?=\nObservation:|\nThought:|\nAction:|\nFinal Answer:|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    action_input_raw = input_match.group(1).strip() if input_match else "{}"
    return thought, action_name, action_input_raw, None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return default


class TalentRAGAgent:
    """ReAct-based recruiting assistant backed by Qdrant RAG and Groq."""

    def __init__(
        self,
        store: ResumeRAGStore,
        job_description: JobDescription | None = None,
        job_description_raw: str = "",
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        client: Groq | None = None,
    ) -> None:
        self.store = store
        self.job_description = job_description
        self.job_description_raw = job_description_raw
        self.api_key = api_key
        self.model = model
        self._client = client

        self._tools: dict[str, Callable[..., str]] = {
            "search_resumes": self.search_resumes,
            "compare_candidates": self.compare_candidates,
            "generate_interview_questions": self.generate_interview_questions,
        }

    def _get_client(self) -> Groq:
        if self._client is None:
            self._client = get_groq_client(self.api_key)
        return self._client

    def _jd_context_block(self) -> str:
        if self.job_description is not None:
            return self.job_description.model_dump_json(indent=2)
        if self.job_description_raw.strip():
            return self.job_description_raw.strip()
        return "No Job Description has been provided yet."

    def _format_candidate_summary(self, record: dict[str, Any]) -> str:
        resume = record.get("resume", {})
        payload = {
            "candidate_name": record.get("candidate_name"),
            "filename": record.get("filename"),
            "total_experience_years": record.get("experience_years", 0.0),
            "skills": resume.get("skills", []),
            "education": resume.get("education", []),
            "experiences": resume.get("experiences", []),
            "projects": resume.get("projects", []),
            "certifications": resume.get("certifications", []),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Tool 1: search_resumes
    # ------------------------------------------------------------------
    def search_resumes(self, query: str, min_years: float = 0) -> str:
        """Semantic search in Qdrant with optional minimum experience_years filter."""
        if not query or not str(query).strip():
            return "Error: 'query' must be a non-empty search string."

        years_filter = _safe_float(min_years, default=0.0)
        if self.store.count_candidates() == 0:
            return "No resumes are currently indexed. Upload and index resumes in Tab 1 first."

        hits = self.store.search_resumes(
            query=str(query).strip(),
            min_years=years_filter,
            top_k=5,
        )
        if not hits:
            return (
                f"No matching resume chunks found for query='{query}' "
                f"with min_years>={years_filter}."
            )

        lines = [
            f"Found {len(hits)} relevant resume chunk(s) for query='{query}' "
            f"(min_years >= {years_filter}):"
        ]
        for idx, hit in enumerate(hits, start=1):
            skills_preview = ", ".join(hit.skills[:10]) if hit.skills else "Not listed"
            edu_preview = "; ".join(hit.education[:3]) if hit.education else "Not listed"
            snippet = hit.chunk_text[:450] + ("..." if len(hit.chunk_text) > 450 else "")
            lines.append(
                f"\n{idx}. **{hit.candidate_name}** (`{hit.filename}`) — "
                f"Similarity: {hit.score:.3f} | Exp: {hit.experience_years:.1f} yrs\n"
                f"   - Skills: {skills_preview}\n"
                f"   - Education: {edu_preview}\n"
                f"   - Excerpt: {snippet}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool 2: compare_candidates
    # ------------------------------------------------------------------
    def compare_candidates(self, candidate_a: str, candidate_b: str) -> str:
        """Pull structured details for two candidates and output a side-by-side analysis."""
        rec_a = self.store.get_candidate(candidate_a)
        rec_b = self.store.get_candidate(candidate_b)

        available = [r.get("candidate_name", r.get("filename", "")) for r in self.store.list_candidates()]
        missing: list[str] = []
        if rec_a is None:
            missing.append(candidate_a)
        if rec_b is None:
            missing.append(candidate_b)

        if missing:
            available_str = ", ".join(available) if available else "None indexed"
            return (
                f"Could not find candidate(s): {', '.join(missing)}. "
                f"Available indexed candidates: {available_str}."
            )

        client = self._get_client()
        prompt = (
            "You are a senior technical recruiter performing a fair, evidence-based "
            "side-by-side comparison of two candidates against the Job Description.\n\n"
            f"### Job Description\n{self._jd_context_block()}\n\n"
            f"### Candidate A\n{self._format_candidate_summary(rec_a)}\n\n"
            f"### Candidate B\n{self._format_candidate_summary(rec_b)}\n\n"
            "Write a concise Markdown report containing:\n"
            "1. A side-by-side comparison table (Experience, Education, Matched JD Skills, "
            "Missing/Gap Skills, Relevant Projects/Internships, Estimated Fit /100).\n"
            "2. Key strengths of each candidate.\n"
            "3. A clear hiring recommendation stating who is the stronger fit and why. "
            "Do not invent facts not present in the resumes."
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You produce accurate, grounded recruiting comparisons in clean Markdown.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            content = (response.choices[0].message.content or "").strip()
            return content or "Error: LLM returned an empty comparison."
        except Exception as exc:
            return f"Error generating candidate comparison: {exc}"

    # ------------------------------------------------------------------
    # Tool 3: generate_interview_questions
    # ------------------------------------------------------------------
    def generate_interview_questions(self, candidate_name: str) -> str:
        """Generate 5 targeted technical interview questions based on skills and JD gaps."""
        record = self.store.get_candidate(candidate_name)
        if record is None:
            available = [
                r.get("candidate_name", r.get("filename", ""))
                for r in self.store.list_candidates()
            ]
            available_str = ", ".join(available) if available else "None indexed"
            return (
                f"Could not find candidate '{candidate_name}'. "
                f"Available indexed candidates: {available_str}."
            )

        client = self._get_client()
        resolved_name = record.get("candidate_name", candidate_name)
        prompt = (
            f"Generate EXACTLY 5 targeted technical interview questions for **{resolved_name}** "
            "based on their actual skills, projects/experiences, and any gaps relative to the "
            "Job Description.\n\n"
            f"### Job Description\n{self._jd_context_block()}\n\n"
            f"### Candidate Profile\n{self._format_candidate_summary(record)}\n\n"
            "Formatting requirements:\n"
            "- Number the questions 1 through 5.\n"
            "- Include a mix of: deep-dives into skills/projects they explicitly list, and "
            "probing questions covering missing/weak JD areas.\n"
            "- For each question, include:\n"
            "  - **Focus Area** (e.g., Listed Strength or JD Gap)\n"
            "  - **Question**\n"
            "  - **What to Listen For** (brief bullet describing a strong answer)\n"
            "Do not invent projects or technologies not found in the candidate profile."
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a Staff Software Engineer designing sharp, fair technical interview questions.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )
            content = (response.choices[0].message.content or "").strip()
            return content or "Error: LLM returned empty interview questions."
        except Exception as exc:
            return f"Error generating interview questions: {exc}"

    # ------------------------------------------------------------------
    # ReAct Loop
    # ------------------------------------------------------------------
    def _build_system_prompt(self) -> str:
        candidates = self.store.list_candidates()
        if candidates:
            roster = "\n".join(
                f"- {r.get('candidate_name')} (file: {r.get('filename')}, "
                f"exp: {r.get('experience_years', 0.0):.1f} yrs)"
                for r in candidates
            )
        else:
            roster = "(No candidates indexed yet)"

        jd_role = self.job_description.role if self.job_description else "Not parsed yet"

        return f"""You are TalentRAG, an agentic AI recruiting assistant.
You help hiring teams search resumes, compare candidates against a job description, and generate targeted technical interview questions.

Current Job Role: {jd_role}
Indexed Candidates ({len(candidates)}):
{roster}

You have access to the following tools:

1. `search_resumes`
   Description: Semantic search across indexed resume chunks in Qdrant with optional minimum experience filter.
   Action Input JSON: {{"query": "<search text>", "min_years": <number, optional, default 0>}}

2. `compare_candidates`
   Description: Side-by-side match analysis of two indexed candidates against the Job Description.
   Action Input JSON: {{"candidate_a": "<name or filename>", "candidate_b": "<name or filename>"}}

3. `generate_interview_questions`
   Description: Generates 5 targeted technical interview questions based on the candidate's actual skills and gaps relative to the Job Description.
   Action Input JSON: {{"candidate_name": "<name or filename>"}}

Strictly follow the ReAct format:

Thought: <your brief reasoning about what to do next>
Action: <one of: search_resumes, compare_candidates, generate_interview_questions>
Action Input: <valid single-line JSON object>

After you emit Action Input, STOP and wait for Observation. Never fabricate an Observation.
When you have enough information to answer the user, output:

Thought: <brief summary of why you can now answer>
Final Answer: <clear, well-structured Markdown response grounded only in Observations>"""

    def _execute_tool(
        self,
        action_name: str,
        raw_input: str,
    ) -> tuple[dict[str, Any] | str, str]:
        """Validate and execute a single requested tool safely."""
        tool_fn = self._tools.get(action_name)
        if tool_fn is None:
            valid = ", ".join(self._tools.keys())
            return raw_input, f"Error: Unknown tool '{action_name}'. Valid tools are: {valid}."

        try:
            args = _parse_action_input(raw_input)
        except ValueError as exc:
            return raw_input, f"Error: {exc}"

        try:
            if action_name == "search_resumes":
                query = args.get("query")
                if not query:
                    return args, "Error: search_resumes requires a 'query' field."
                min_years = _safe_float(args.get("min_years", 0), default=0.0)
                return args, tool_fn(query=str(query), min_years=min_years)

            if action_name == "compare_candidates":
                cand_a = args.get("candidate_a")
                cand_b = args.get("candidate_b")
                if not cand_a or not cand_b:
                    return args, "Error: compare_candidates requires 'candidate_a' and 'candidate_b'."
                return args, tool_fn(candidate_a=str(cand_a), candidate_b=str(cand_b))

            if action_name == "generate_interview_questions":
                cand = args.get("candidate_name")
                if not cand:
                    return args, "Error: generate_interview_questions requires 'candidate_name'."
                return args, tool_fn(candidate_name=str(cand))

            return args, f"Error: Unhandled tool '{action_name}'."
        except Exception as exc:
            return args, f"Error executing tool '{action_name}': {exc}"

    def run(
        self,
        user_query: str,
        chat_history: list[dict[str, str]] | None = None,
        max_steps: int = 5,
    ) -> AgentResponse:
        """Execute the ReAct loop for a user query and return answer + reasoning trace."""
        if not user_query or not user_query.strip():
            return AgentResponse(
                final_answer="Please enter a question or recruiting task.",
                error="Empty query.",
            )

        try:
            client = self._get_client()
        except ValueError as exc:
            return AgentResponse(
                final_answer=str(exc),
                error=str(exc),
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt()}
        ]

        # Include a compact window of prior conversation using valid roles only.
        if chat_history:
            for item in chat_history[-6:]:
                role = item.get("role", "")
                content = str(item.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_query.strip()})

        steps: list[AgentStep] = []

        for step_idx in range(1, max_steps + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    stop=["\nObservation:"],
                    temperature=0.2,
                )
            except Exception as exc:
                err_msg = f"Groq API error during reasoning step {step_idx}: {exc}"
                return AgentResponse(
                    final_answer=(
                        "I ran into an error while contacting the Groq API. "
                        f"Please verify your API key and connectivity.\n\nDetails: `{exc}`"
                    ),
                    steps=steps,
                    error=err_msg,
                )

            output_text = (response.choices[0].message.content or "").strip()
            if not output_text:
                steps.append(
                    AgentStep(
                        step_number=step_idx,
                        thought="(Model returned an empty response.)",
                    )
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": "Thought: I need to provide either a tool Action or a Final Answer.",
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": "Observation: Your previous response was empty. Provide a valid Action/Action Input or Final Answer.",
                    }
                )
                continue

            thought, action_name, raw_input, final_answer = _extract_react_fields(output_text)

            if final_answer is not None:
                steps.append(AgentStep(step_number=step_idx, thought=thought))
                return AgentResponse(final_answer=final_answer, steps=steps)

            if action_name is None:
                # Guard against malformed output without Action or Final Answer.
                if step_idx == max_steps:
                    steps.append(AgentStep(step_number=step_idx, thought=thought))
                    return AgentResponse(final_answer=output_text, steps=steps)

                # If the model answered naturally without using the prefix, treat it as final
                # only when no tool keyword was attempted.
                if "action:" not in output_text.lower() and "action input:" not in output_text.lower():
                    steps.append(AgentStep(step_number=step_idx, thought=thought))
                    return AgentResponse(final_answer=output_text, steps=steps)

                obs = (
                    "Malformed output: I could not parse a valid Action name. "
                    f"Use one of: {', '.join(self._tools.keys())}, or respond with 'Final Answer:'."
                )
                steps.append(
                    AgentStep(
                        step_number=step_idx,
                        thought=thought,
                        observation=obs,
                    )
                )
                messages.append({"role": "assistant", "content": output_text})
                messages.append({"role": "user", "content": f"Observation: {obs}"})
                continue

            parsed_input, observation = self._execute_tool(action_name, raw_input or "{}")
            steps.append(
                AgentStep(
                    step_number=step_idx,
                    thought=thought,
                    action=action_name,
                    action_input=parsed_input,
                    observation=observation,
                )
            )

            messages.append({"role": "assistant", "content": output_text})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        # Fallback if step budget is exhausted
        last_obs = next(
            (s.observation for s in reversed(steps) if s.observation),
            None,
        )
        fallback = (
            "I reached the maximum reasoning steps before producing a final summary."
            + (f"\n\nLast tool observation:\n\n{last_obs}" if last_obs else "")
        )
        return AgentResponse(
            final_answer=fallback,
            steps=steps,
            error="Maximum ReAct steps reached.",
        )
