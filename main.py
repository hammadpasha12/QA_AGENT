import uuid
import sqlite3
from typing import TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command

load_dotenv()

DB_PATH = "qa_checkpoints.db"

# ── Models — small/cheap for analysis, stronger for final synthesis ────────────
prd_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
feature_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
risk_model = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
testcase_model = ChatOpenAI(model="gpt-4o", temperature=0)


# ── Shared state ───────────────────────────────────────────────────────────────
class QAState(TypedDict):
    prd_input: str
    requirements: str      # PRD Intelligence Agent output
    user_flows: str        # Feature Breakdown Agent output
    risk_strategy: str     # Risk & Strategy Agent output
    test_cases: str        # Test Case Generation Agent output
    human_feedback: str    # Reviewer feedback when rejecting
    approved: bool         # Human approval decision


# ── Sequential first agent ────────────────────────────────────────────────────
def prd_intelligence_agent(state: QAState) -> dict:
    """Extracts requirements, business rules, validation rules, and risks."""
    response = prd_model.invoke([
        SystemMessage(content="""You are a PRD Intelligence Agent.
Analyze the PRD and extract — with clear section headers:
1. Functional Requirements
2. Business Rules
3. Validation Rules
4. Risk Identification"""),
        HumanMessage(content=f"PRD:\n\n{state['prd_input']}"),
    ])
    print("[PRD Intelligence] done")
    return {"requirements": response.content}


# ── Parallel agents (run after prd_intelligence) ──────────────────────────────
def feature_breakdown_agent(state: QAState) -> dict:
    """Breaks the PRD into flows, transitions, and dependency chains."""
    response = feature_model.invoke([
        SystemMessage(content="""You are a Feature Breakdown Agent.
Analyze the PRD and identify — with clear section headers:
1. User Flows (happy paths, step-by-step)
2. Error Flows
3. State Transitions
4. Dependency Chains"""),
        HumanMessage(content=f"PRD:\n\n{state['prd_input']}"),
    ])
    print("[Feature Breakdown] done")
    return {"user_flows": response.content}


def risk_strategy_agent(state: QAState) -> dict:
    """Defines the QA risk surface and testing strategy."""
    response = risk_model.invoke([
        SystemMessage(content="""You are a Risk & QA Strategy Agent.
Analyze the PRD and produce — with clear section headers:
1. Functional Coverage gaps
2. Negative / failure scenarios
3. Edge cases
4. Security coverage areas
5. Priority plan (P0 / P1 / P2)"""),
        HumanMessage(content=f"PRD:\n\n{state['prd_input']}"),
    ])
    print("[Risk & Strategy] done")
    return {"risk_strategy": response.content}


# ── Synthesis agent (re-runs with feedback on revision loop) ──────────────────
def test_case_generation_agent(state: QAState) -> dict:
    """Synthesizes all upstream outputs into structured test cases."""
    feedback = state.get("human_feedback", "")
    revision_block = (
        f"\n\n## Revision Instructions from Human Reviewer\n{feedback}\n\n"
        "Revise the test cases to fully address the feedback above."
        if feedback else ""
    )

    response = testcase_model.invoke([
        SystemMessage(content="""You are a Test Case Generation Agent specializing in web UI testing with Playwright.
Using the analysis provided, produce two sections:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 1 — STRUCTURED TEST CASES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Generate at least 20 structured test cases covering Functional, Negative, Edge, and Security categories.

Each test case MUST contain:
  TC-ID        : TC-001, TC-002 …
  Title        : short description
  Priority     : P0 / P1 / P2
  Category     : Functional | Negative | Edge | Security
  Preconditions
  Steps        : numbered list of human-readable actions
  Expected Result
  Requirement  : maps to a requirement ID or name
  Playwright-ID: PW-001, PW-002 … (link to SECTION 2 where applicable)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 2 — PLAYWRIGHT FUNCTIONAL TESTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
For every Functional and high-priority Negative test case from Section 1, generate a
ready-to-run Playwright (TypeScript) test using @playwright/test.

Rules for generated Playwright code:
  • Use `test.describe` blocks grouped by feature area.
  • Use `page.getByRole`, `page.getByLabel`, `page.getByPlaceholder`, or `page.getByTestId`
    for locators — avoid fragile CSS/XPath selectors.
  • Prefer `await expect(locator).toBeVisible()` / `toHaveText()` / `toBeEnabled()` assertions.
  • Include `test.beforeEach` for shared setup (navigate to base URL, clear cookies).
  • Annotate each test with its TC-ID in the test title, e.g. `test('[TC-003] Login with invalid password', ...)`.
  • Use `BASE_URL` from `process.env.BASE_URL ?? 'http://localhost:3000'`.
  • Output complete, runnable TypeScript — no pseudocode or placeholders.
  • Group all tests in a single file called `auth.spec.ts`.

Example skeleton (follow this style):
```typescript
import { test, expect } from '@playwright/test';

const BASE_URL = process.env.BASE_URL ?? 'http://localhost:3000';

test.describe('User Registration', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto(`${BASE_URL}/register`);
  });

  test('[TC-001] Successful registration with valid data', async ({ page }) => {
    await page.getByLabel('Email').fill('user@example.com');
    await page.getByLabel('Password').fill('SecurePass1!');
    await page.getByRole('button', { name: 'Sign Up' }).click();
    await expect(page.getByText('Verify your email')).toBeVisible();
  });
});
```"""),
        HumanMessage(content=f"""## Extracted Requirements
{state['requirements']}

## Feature Flows & Breakdowns
{state['user_flows']}

## Risk & Strategy
{state['risk_strategy']}{revision_block}"""),
    ])
    print("[Test Case Generation] done")
    return {"test_cases": response.content, "human_feedback": ""}


# ── Human review node (interrupt) ─────────────────────────────────────────────
def human_review_node(_: QAState) -> dict:
    """Pauses for human approval. Resumes via Command(resume=...) from the runner."""
    decision: str = interrupt(
        "Type 'approve' to accept the test cases, "
        "or describe your changes for a revision."
    )
    approved = decision.strip().lower() in ("approve", "yes", "y", "ok")
    return {
        "approved": approved,
        "human_feedback": "" if approved else decision,
    }


def _route_after_review(state: QAState) -> str:
    return END if state["approved"] else "test_case_generation"


# ── Checkpointer & compiled graph (module-level singletons) ───────────────────
# check_same_thread=False required: LangGraph's parallel fan-out uses threads.
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(_conn)


def _build_graph():
    g = StateGraph(QAState)

    g.add_node("prd_intelligence",    prd_intelligence_agent)
    g.add_node("feature_breakdown",   feature_breakdown_agent)
    g.add_node("risk_strategy",       risk_strategy_agent)
    g.add_node("test_case_generation", test_case_generation_agent)
    g.add_node("human_review",        human_review_node)

    # Step 1 — PRD Intelligence runs first (sequential)
    g.add_edge(START, "prd_intelligence")

    # Step 2 — Feature Breakdown & Risk Strategy run in parallel after PRD
    g.add_edge("prd_intelligence", "feature_breakdown")
    g.add_edge("prd_intelligence", "risk_strategy")

    # Step 3 — Test Case Generation waits for both parallel agents (fan-in)
    g.add_edge("feature_breakdown",   "test_case_generation")
    g.add_edge("risk_strategy",       "test_case_generation")

    # Step 4 — Human review (interrupt)
    g.add_edge("test_case_generation", "human_review")

    # Step 5 — Approved → END, rejected → revise test cases (loop)
    g.add_conditional_edges("human_review", _route_after_review)

    return g.compile(checkpointer=checkpointer)


graph = _build_graph()


# ── Runner ────────────────────────────────────────────────────────────────────
_DIVIDER = "=" * 70


def run_qa_pipeline(prd_text: str, thread_id: str | None = None) -> tuple[QAState, str]:
    thread_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Starting QA pipeline — thread: {thread_id}\n")
    print("Step 1/3 : PRD Intelligence…")

    # ── Initial invoke — runs until human_review interrupt ───────────────────
    graph.invoke(
        {
            "prd_input":      prd_text,
            "requirements":   "",
            "user_flows":     "",
            "risk_strategy":  "",
            "test_cases":     "",
            "human_feedback": "",
            "approved":       False,
        },
        config,
    )

    revision = 0

    # ── Human review loop ────────────────────────────────────────────────────
    while True:
        state = graph.get_state(config)

        if not state.next:
            break  # graph reached END

        values = state.values

        # On the first review, show all upstream outputs too
        if revision == 0:
            print(f"\n{_DIVIDER}\nPRD INTELLIGENCE AGENT OUTPUT\n{_DIVIDER}")
            print(values.get("requirements", ""))
            print(f"\n{_DIVIDER}\nFEATURE BREAKDOWN AGENT OUTPUT\n{_DIVIDER}")
            print(values.get("user_flows", ""))
            print(f"\n{_DIVIDER}\nRISK & STRATEGY AGENT OUTPUT\n{_DIVIDER}")
            print(values.get("risk_strategy", ""))

        rev_label = f"  (revision {revision})" if revision else ""
        print(f"\n{_DIVIDER}\nGENERATED TEST CASES{rev_label}\n{_DIVIDER}")
        print(values.get("test_cases", ""))

        print(f"\n{_DIVIDER}")
        print("HUMAN REVIEW — type 'approve' or enter feedback for revision:")
        print(_DIVIDER)
        decision = input("> ").strip()

        graph.invoke(Command(resume=decision), config)
        revision += 1

    # ── Final state ──────────────────────────────────────────────────────────
    final_state = graph.get_state(config).values

    print(f"\n{_DIVIDER}")
    status = "APPROVED" if final_state.get("approved") else "DONE"
    print(f"Test cases {status} after {revision} review round(s).")
    print(f"Run persisted to {DB_PATH!r}")
    print(f"  thread_id : {thread_id}")
    print(f"  inspect   : inspect_run({thread_id!r})")
    print(_DIVIDER)

    return final_state, thread_id


# ── Time-travel & debugging helpers ──────────────────────────────────────────
def inspect_run(thread_id: str) -> None:
    """Print every checkpoint snapshot stored for a run (oldest → newest)."""
    config = {"configurable": {"thread_id": thread_id}}
    history = list(graph.get_state_history(config))

    if not history:
        print(f"No checkpoints found for thread {thread_id!r}.")
        return

    snapshots = list(reversed(history))  # oldest first

    print(f"\n{len(snapshots)} checkpoints for thread {thread_id!r}:\n")
    print(f"  {'IDX':<4} {'STEP':<5} {'SOURCE':<12} {'NEXT NODE(S)':<30} POPULATED FIELDS")
    print(f"  {'-'*4} {'-'*5} {'-'*12} {'-'*30} {'-'*20}")

    for i, snap in enumerate(snapshots):
        step   = snap.metadata.get("step", "?")
        source = snap.metadata.get("source", "?")
        nxt    = ", ".join(snap.next) if snap.next else "— (done)"
        filled = [k for k, v in snap.values.items() if v]
        print(f"  [{i:02d}] {str(step):<5} {source:<12} {nxt:<30} {filled}")

    print()


def replay_from(thread_id: str, checkpoint_index: int) -> tuple[QAState, str]:
    """
    Re-run the graph from a historical checkpoint (time-travel).

    Loads snapshot at `checkpoint_index` (0 = earliest) and executes the
    remaining nodes in a fresh thread so the original run is preserved.
    """
    config = {"configurable": {"thread_id": thread_id}}
    history = list(graph.get_state_history(config))
    snapshots = list(reversed(history))

    if not snapshots:
        raise ValueError(f"No checkpoints found for thread {thread_id!r}.")
    if checkpoint_index >= len(snapshots):
        raise IndexError(
            f"Checkpoint index {checkpoint_index} out of range "
            f"(0–{len(snapshots) - 1})."
        )

    snap = snapshots[checkpoint_index]
    print(
        f"Replaying from checkpoint [{checkpoint_index}] "
        f"(step={snap.metadata.get('step')}, next={list(snap.next)})\n"
    )

    new_thread_id = f"{thread_id}__replay_{checkpoint_index}"
    new_config = {"configurable": {"thread_id": new_thread_id}}
    result: QAState = graph.invoke(snap.values, new_config)
    print(f"\nReplay complete — new thread_id: {new_thread_id}")
    return result, new_thread_id


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SAMPLE_PRD = """
    Product: User Authentication System
    Platform: E-commerce web application

    Overview:
    Build a secure login and registration system.

    Features:

    1. User Registration
       - Email + password sign-up
       - Email verification required before access
       - Password rules: 8+ chars, uppercase, lowercase, digit, special character
       - Username must be unique across the system

    2. User Login
       - Login via email + password
       - "Remember me" option persists session for 30 days
       - Max 5 consecutive failed attempts triggers lockout
       - Account locked for 30 minutes after lockout

    3. Password Reset
       - Reset link sent to registered email
       - Link expires after 1 hour
       - Cannot reuse any of the last 5 passwords

    4. Social Login
       - Google OAuth 2.0 sign-in
       - Ability to link a Google account to an existing email account

    Business Rules:
    - Passwords stored as bcrypt hashes (cost factor 12)
    - Sessions expire after 24 hours of inactivity
    - All authentication events written to audit log
    - GDPR: user data deletable on request within 30 days
    """

    _, _tid = run_qa_pipeline(SAMPLE_PRD)
    inspect_run(_tid)

    # Uncomment to replay from a specific checkpoint (index 0 = earliest):
    # replay_from(_tid, checkpoint_index=0)
