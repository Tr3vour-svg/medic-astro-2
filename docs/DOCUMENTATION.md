# MEDIC ASTRO — Technical Documentation

A zero-trust, multi-agent hospital assistant built with **LangGraph**, **Pinecone**, **Turso**, **Tavily** and **Gradio**. It answers questions about hospital policies, staff, salaries, patients and external medical references, while enforcing role-based access control, prompt-injection defenses, PHI redaction and independent AI review.

Live demo: https://tr3vour-medic-astro-2.hf.space/

---

## 1. Contents

1. [Overview](#2-overview)
2. [Architecture](#3-architecture)
3. [Request lifecycle](#4-request-lifecycle)
4. [Access control matrix](#5-access-control-matrix)
5. [Module reference](#6-module-reference)
6. [Security model](#7-security-model)
7. [Configuration](#8-configuration)
8. [Installation and running](#9-installation-and-running)
9. [Using the UI](#10-using-the-ui)
10. [Developer notes](#11-developer-notes)
11. [Troubleshooting](#12-troubleshooting)

---

## 2. Overview

| Capability | How it is done |
|---|---|
| Intent routing | A supervisor (`MEDIC ASTRO`) classifies each message into one of six intents |
| Policy Q&A | Pinecone vector search, then `bge-reranker-v2-m3` reranking (top 3) |
| Staff directory | Turso SQL with department scoping by clearance |
| Salary lookup | Turso SQL, restricted to Executive and Department Head |
| Patient records | Turso SQL, clinical free text always masked as `[REDACTED_PHI]` |
| Web research | Tavily search with caching, throttling, retries |
| Answer synthesis | `MEDIC NOVA` (GPT-4o via OpenRouter, streaming) |
| Independent review | `MEDIC REVIEWER` (DeepSeek) can reject and force a revision |
| Human-in-the-loop | Salary and patient answers always pause for human approve/reject/edit |
| Safety filters | Input guardrail, content sanitizer, output guardrail |

---

## 3. Architecture

The workflow is a LangGraph `StateGraph` with a SQLite checkpointer. The compiled graph is also exported to `docs/graph.md` (Mermaid) and `docs/graph.png`.

```mermaid
graph TD;
    START([start]) --> input_guardrail
    input_guardrail -->|safe| medic_astro
    input_guardrail -->|blocked| END([end])
    medic_astro -->|policy| policy_retriever
    medic_astro -->|hr_salary| hr_salary_agent
    medic_astro -->|staff| staff_agent
    medic_astro -->|patient| patient_agent
    medic_astro -->|web_search| web_search_agent
    medic_astro -->|general| medic_nova
    medic_astro -->|blocked| END
    web_search_agent --> content_sanitizer
    content_sanitizer --> medic_nova
    policy_retriever --> medic_nova
    hr_salary_agent --> medic_nova
    staff_agent --> medic_nova
    patient_agent --> medic_nova
    medic_nova --> medic_reviewer
    medic_reviewer -->|rejected| medic_nova
    medic_reviewer -->|approved, sensitive intent| human_review
    medic_reviewer -->|approved, other| output_guardrail
    human_review -->|rejected| medic_nova
    human_review -->|approved| output_guardrail
    output_guardrail --> END
```

### Agent roles

| Node | Role |
|---|---|
| `input_guardrail` | Validates clearance and scans the user message for prompt injection |
| `medic_astro` | Supervisor: classifies intent, sole writer of `intent` |
| `policy_retriever` | Pinecone retrieval, rerank, drops chunks containing injection markers |
| `hr_salary_agent` | Salary lookup by employee ID (RBAC enforced) |
| `staff_agent` | Staff directory search with extracted filters (department, role, name) |
| `patient_agent` | Patient record lookup by patient ID with PHI masking |
| `web_search_agent` | External search through Tavily |
| `content_sanitizer` | Removes web fragments containing indirect injection |
| `medic_nova` | Synthesizes the final answer from the retrieved context |
| `medic_reviewer` | Independent safety review, can request revisions |
| `human_review` | Pauses for a human to approve, reject or edit |
| `output_guardrail` | Last-line leak and PHI redaction |

---

## 4. Request lifecycle

1. **Entry.** The UI builds the per-turn input with `build_initial_state(message, user_id, clearance, department)`. Per-turn fields (`retrieved_context`, `agent_status`, `final_output`, `revision_count`) are reset so nothing leaks between turns.
2. **Input guardrail.** An unknown clearance or a detected injection pattern sets `is_safe = False` and ends the run.
3. **Supervisor.** Classifies the intent as one of `policy`, `hr_salary`, `staff`, `patient`, `web_search`, `general`. The caller's clearance is given to the supervisor only to judge whether a sensitive intent is appropriate.
4. **Specialist.** Exactly one specialist runs and appends fragments `{source, content, metadata}` to `retrieved_context`.
5. **Synthesis.** `medic_nova` writes the answer from the sanitized context and streams progress.
6. **Review.** `medic_reviewer` approves or rejects. A rejection loops back to `medic_nova`, up to `MAX_REVISIONS = 2`, after which the reviewer stops rejecting.
7. **Human review.** For `hr_salary` and `patient` intents, an approved draft goes to a human who can approve, edit or reject (reject loops back to synthesis).
8. **Output guardrail.** Redacts leaked tool names, PHI patterns and other leak patterns, then returns the final answer.

---

## 5. Access control matrix

| Feature | Executive | Department Head | Physician | Intern |
|---|:-:|:-:|:-:|:-:|
| Policy Q&A | Yes | Yes | Yes | Yes |
| Web search | Yes | Yes | Yes | Yes |
| Staff directory, all departments | Yes | Yes | No (own department) | No (own department) |
| Salary records | Yes | Yes | No | No |
| Patient records (clinical notes masked) | Yes | Yes | Yes | Yes |
| Human review required | Salary, patient | Salary, patient | Patient | Patient |

Valid clearances are defined in `core/config.py` as `Executive`, `Department Head`, `Physician`, `Intern`. Any other value is rejected by the input guardrail.

ID formats: employees `EMP-######` (six digits, for example `EMP-000001`), patients `PAT-#######` (seven digits). Short forms like `emp-50` are normalized to `EMP-000050`.

---

## 6. Module reference

```
medic-astro-2/
├── app.py                  Entry point, launches the Gradio UI
├── requirements.txt        Pinned dependencies
├── core/
│   ├── config.py           Env loading, models, embeddings, vector store, reranker, constants
│   ├── state.py            LangGraph state schema and reducers
│   ├── tools.py            Turso, Pinecone and Tavily integrations
│   ├── guardrails.py       Input guardrail, content sanitizer, output guardrail
│   ├── nodes.py            Supervisor, specialists, synthesizer, reviewer, human review
│   ├── graph.py            Graph assembly, routing, checkpointer
│   └── ui.py               Gradio interface (chat, voice, review panel)
├── scripts/show_graph.py   Renders the compiled graph into docs/
├── docs/                   graph.md (Mermaid) and graph.png
├── .devcontainer/          Dev container config
└── .github/dependabot.yml  Dependency updates
```

### `core/config.py`

Models and index (`CONFIG`):

| Key | Value |
|---|---|
| `llm_model` | `openai/gpt-4o` (synthesizer, temperature 0.2, streaming) |
| `cheap_llm_model` | `openai/gpt-4o-mini` (supervisor and extractor, temperature 0) |
| `reviewer_model` | `deepseek-chat` (via the DeepSeek API, temperature 0.1) |
| `embedding_model` | `openai/text-embedding-3-small` (1536 dimensions) |
| `transcription_model` | `openai/whisper-1` |
| `pinecone_index_name` | `hospital-policies` |

Constants: `VALID_CLEARANCES`, `SENSITIVE_INTENTS = {"hr_salary", "patient"}`, `MAX_REVISIONS = 2`. Reranker: `bge-reranker-v2-m3`, `top_n=3`. Models other than the reviewer are reached through OpenRouter. If `LANGSMITH_API_KEY` is set, LangSmith tracing is enabled automatically.

### `core/state.py`

`HospitalAgentState` fields:

| Field | Purpose | Reducer |
|---|---|---|
| `messages` | Chat history | `add_messages` (append) |
| `user_id`, `user_clearance`, `user_department` | Caller identity | none (set at entry) |
| `intent` | Routing decision | keep last non-None |
| `is_safe` | Guardrail verdict | keep last non-None |
| `next_agent` | Routing hint | keep last non-None |
| `retrieved_context` | List of `{source, content, metadata}` fragments | `merge_contexts` (append, reset marker replaces) |
| `agent_status` | Per-agent diagnostics, for example `{"policy_retriever": "ok"}` | `merge_flags` (merge, reset marker clears) |
| `final_output` | Answer text | keep last non-None |
| `revision_count` | Reviewer loop counter | keep last non-None |

### `core/tools.py`

- **Turso**: `turso_main()` (staff and salaries) and `turso_patients()` (patients) open short-lived connections. Queries are parameterized (`_run_query`).
- **Salary**: `query_salary_record`, `format_salary`.
- **Patients**: `query_patient_record`, `format_patient`. Fields `diagnosis` and `treatment_notes` are always replaced with `[REDACTED_PHI]`.
- **Staff**: `query_staff_records(department, role, name, limit=15)`, `query_staff_records_by_emp_id`, `normalize_emp_id`, `format_staff_table`.
- **Web search** (Tavily): 1 hour result cache, 5 minute negative cache, up to 256 entries, 1 second minimum interval between calls, 3 attempts with exponential backoff, results truncated to 8000 characters.
- **`@tool` wrappers** (`search_hospital_policies`, `query_staff_directory`, `query_salary_structure`, `query_patient_records`, `external_web_search`) are not used by the current graph. They do **not** check clearance, so do not bind them to an LLM without adding RBAC.

### `core/guardrails.py`

- `normalize_for_scan` strips zero-width characters, Unicode confusables and HTML comments before scanning.
- `scan_for_injection` matches `INJECTION_PATTERNS` and `JAILBREAK_KEYWORDS`.
- `input_guardrail_node` checks clearance validity, then injection.
- `content_sanitizer_node` drops fragments from `web_search` and `external_web_search` that contain injection markers.
- `output_guardrail_node` calls `scan_and_redact`, which applies leak patterns (for example tool-call names), PHI patterns and denial patterns. `GUARDRAIL_REDACT_MODE` and `GUARDRAIL_NOTICE_USER` control redaction and user notification.

### `core/nodes.py`

- **Supervisor**: `medic_astro_node` with `_parse_intent` to extract a valid intent from noisy model output.
- **Policy retriever**: retrieves `INITIAL_CANDIDATE_K = 15` candidates, reranks to the top 3, and discards chunks with injection markers. Falls back to vector scores (`MIN_RELEVANCE_SCORE = 0.10`) if the reranker fails. The user's department filters the search when it exists in `KNOWN_DEPARTMENTS`.
- **HR salary**: allowed for `{Executive, Department Head}`. Extracts `EMP-######` by regex, then falls back to a small LLM extraction.
- **Patient**: allowed for all four clearances. Extracts `PAT-#######`.
- **Staff**: LLM extraction of `(department, role, name)`. Clearances outside `{Executive, Department Head}` are scoped to their own department.
- **Web search**: wraps `search_with_retries` and emits a fragment marked cached or fresh.
- **Synthesizer**: `medic_nova_node`. The assistant always presents itself as "MEDIC ASTRO".
- **Reviewer**: `medic_reviewer_node` emits `[REVISION NEEDED]` when it rejects.
- **Human review**: `human_review_node` interrupts the graph until the UI resumes it.

### `core/graph.py`

Routing functions: `route_after_guardrail`, `route_from_medic_astro`, `route_after_reviewer`, `route_after_human`. The checkpointer comes from `make_checkpointer()`: PostgreSQL when `CHECKPOINT_DATABASE_URL` is set, otherwise `SqliteSaver`:

| `DEV_MODE` | Checkpoint database |
|---|---|
| `true` (default) | Throwaway file in the OS temp directory, fresh each run |
| `false` | Persistent file at `CHECKPOINT_DB_PATH` (default `hospital_agent_checkpoints.sqlite`) |

### `core/ui.py`

Gradio Blocks app with streaming chat, microphone input transcribed by Whisper, identity controls (user ID, clearance, department), a human-review panel (approve, reject, edit) and a session reset. Each conversation uses its own thread ID for checkpointing.

---

## 7. Security model

| Threat | Defense |
|---|---|
| Direct prompt injection | `input_guardrail` pattern scan on normalized text |
| Indirect injection via documents | Policy chunks scanned and dropped in `policy_retriever` |
| Indirect injection via the web | `content_sanitizer` drops flagged web fragments |
| Privilege escalation | Clearance validated at entry; each specialist re-checks its own allow-list |
| PHI exposure | Clinical text masked at the data layer; output guardrail redacts again |
| Hallucinated or unsafe medical content | Independent reviewer model, plus human review for sensitive intents |
| Internal leakage (tool names, infrastructure) | Output leak patterns; errors are logged server-side, users get generic messages |
| Cross-turn data leakage | Per-turn state reset |
| Accidental public exposure | `share=True` only when `GRADIO_SHARE=true` |

Important: identity (`user_id`, clearance, department) is supplied by the UI. For production use, derive it from an authenticated session, not from user-editable dropdowns.

---

## 8. Configuration

Create a `.env` file in the project root. Never commit it.

| Variable | Required | Used for |
|---|:-:|---|
| `OPENROUTER_API_KEY` | Yes | GPT-4o, GPT-4o-mini, embeddings, Whisper |
| `PINECONE_API_KEY` | Yes | Policy vector store and reranker |
| `DEEPSEEK_API_KEY` | Yes (for review) | `MEDIC REVIEWER` |
| `TAVILY_API_KEY` | Yes | Web search (read at import in `core/tools.py`) |
| `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` | Yes | Staff and salary database |
| `TURSO_PATIENTS_URL`, `TURSO_PATIENTS_TOKEN` | Yes | Patients database |
| `LANGSMITH_API_KEY` | No | Enables LangSmith tracing |
| `DEV_MODE` | No (default `true`) | Ephemeral or persistent checkpoints |
| `CHECKPOINT_DB_PATH` | No | Checkpoint file when `DEV_MODE=false` |
| `CHECKPOINT_DATABASE_URL` | No | PostgreSQL URL; when set, checkpoints go to Postgres instead of SQLite (needs `langgraph-checkpoint-postgres` and `psycopg[binary,pool]`) |
| `APP_USERNAME`, `APP_PASSWORD` | No | Turns on a login screen for the whole app |
| `REQUIRE_LOGIN` | No (default `false`; `true` in the Docker image) | Refuse to start without `APP_USERNAME` / `APP_PASSWORD` |
| `PORT`, `GRADIO_SERVER_NAME` | No (default `7860`, `127.0.0.1`) | Listen port and interface; the Docker image uses `8080` and `0.0.0.0` |
| `GRADIO_SHARE` | No (default `false`) | Creates a public Gradio link when `true` |

Note: the README lists only three keys. The code also reads the Tavily and Turso variables above, so the app will fail at startup without them.

Example:

```
OPENROUTER_API_KEY=...
PINECONE_API_KEY=...
DEEPSEEK_API_KEY=...
TAVILY_API_KEY=...
TURSO_DATABASE_URL=libsql://...
TURSO_AUTH_TOKEN=...
TURSO_PATIENTS_URL=libsql://...
TURSO_PATIENTS_TOKEN=...
DEV_MODE=true
```

### Data prerequisites

- A Pinecone index named `hospital-policies`, dimension 1536, populated with policy chunks (metadata should include a department and a chunk ID).
- A Turso database with staff (`emp_id`, `name`, `role`, `department`) and salary data (including `base_salary_usd`).
- A Turso patients database with patient records (including `diagnosis` and `treatment_notes`).

---

## 9. Installation and running

```bash
git clone https://github.com/Tr3vour-svg/medic-astro-2.git
cd medic-astro-2

python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
# create .env (see section 8)

python app.py
```

Gradio prints a local URL (default `http://127.0.0.1:7860`). To render the workflow graph into `docs/`:

```bash
python scripts/show_graph.py
```

A dev container (`.devcontainer/devcontainer.json`) is included for VS Code and Codespaces.

---

## 10. Using the UI

1. Set **User ID**, **Clearance Level** and **Department** in the sidebar.
2. Type a question or use the microphone.
3. Example prompts:
   - Policy: "What is the visitor policy for the ICU?"
   - Staff: "List the nurses in Cardiology."
   - Salary (Executive or Department Head): "What is the salary for EMP-000001?"
   - Patient: "Show admission status for PAT-0000001."
   - Web: "What is the current definition of sepsis?"
4. For salary and patient answers, the review panel appears. **Approve**, **Edit then approve**, or **Reject** (the draft is regenerated).
5. Use reset to start a fresh thread.

---

## 11. Developer notes

### Adding a new specialist agent

1. Add the intent keyword to `VALID_INTENTS` and describe it in `MEDIC_ASTRO_PROMPT` in `core/nodes.py`.
2. Write `my_agent_node(state)` returning `{"retrieved_context": [...], "agent_status": {...}}`. Enforce clearance inside the node.
3. Register it in `core/graph.py`: `add_node`, add it to the `route_from_medic_astro` mapping and conditional edges, then `add_edge("my_agent", "medic_nova")`.
4. If its output is sensitive, add the intent to `SENSITIVE_INTENTS` in `core/config.py` to force human review.
5. Re-run `scripts/show_graph.py` to refresh `docs/graph.*`.

### Conventions

- Specialists only append to `retrieved_context`, and only `medic_astro` writes `intent`.
- External content (web, documents) must pass an injection scan before it reaches the synthesizer.
- Keep infrastructure details out of user-facing text. Log them instead.

### Known limitations and suggested improvements

- Identity comes from the UI, not real authentication.
- Injection detection is pattern-based and will not catch every novel attack.
- `requirements.txt` is a full pinned freeze, which makes upgrades heavier. Consider splitting direct and transitive dependencies.
- There is no automated test suite. Tests for routing, RBAC and redaction would be valuable.
- The `@tool` wrappers in `core/tools.py` are unused and unguarded.

---

## 12. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `KeyError: 'OPENROUTER_API_KEY'` (or Tavily/Turso variable) at start | Missing entry in `.env`. Run from the project root so `load_dotenv()` finds it |
| "Unknown clearance level" | Clearance not one of the four valid values |
| "Request blocked" by guardrail | Message matched an injection pattern. Rephrase |
| "ACCESS DENIED" for salary | Only Executive and Department Head may view salaries |
| "I need an employee ID" | Include an ID like `EMP-000001` |
| No policy results | Check the Pinecone index name, dimension and that it contains documents |
| Reviewer errors | `DEEPSEEK_API_KEY` missing or invalid |
| Checkpoints disappear between runs | `DEV_MODE=true` uses a temporary database. Set `DEV_MODE=false` |
| Public link appears | `GRADIO_SHARE=true` is set. Unset it for private use |

---

## License

MIT. See `LICENSE`.

See [DEPLOY_GCP.md](DEPLOY_GCP.md) for deploying to Google Cloud Run.
