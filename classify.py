"""
Support Ticket Classifier
--------------------------
Reads a CSV of support tickets, classifies each one by URGENCY and CATEGORY
using an LLM via the Groq API, and writes an output CSV with the new columns.

Features:
- Batching (multiple tickets per API call to cut cost/time)
- Retry logic with exponential backoff (handles rate limits / transient errors)
- Checkpointing (resumable — safe to re-run if it crashes mid-way)
- Cost tracking (token usage -> estimated cost, printed at the end)

Usage:
    python classify.py
"""

import os
import json
import time
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

INPUT_CSV = "input.csv"
OUTPUT_CSV = "output.csv"
CHECKPOINT_CSV = "checkpoint.csv"

MODEL = "openai/gpt-oss-20b"   # fast + cheap, good enough for classification
BATCH_SIZE = 5                 # tickets per API call
MAX_RETRIES = 4
BASE_BACKOFF_SECONDS = 2

# Groq pricing for openai/gpt-oss-20b (per million tokens) — update if pricing changes
PRICE_PER_M_INPUT = 0.10
PRICE_PER_M_OUTPUT = 0.50

VALID_URGENCY = {"High", "Medium", "Low"}
VALID_CATEGORY = {"Billing", "Technical", "Account", "General"}

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a support ticket triage assistant. For each ticket, decide:

1. urgency: one of "High", "Medium", "Low"
2. category: one of "Billing", "Technical", "Account", "General"
3. reasoning: a short (1 sentence) explanation of WHY you picked that urgency/category

Guidelines:
- Judge urgency by business impact and implied risk, not just tone. A calmly
  written message about a production outage affecting revenue is HIGH urgency.
  An angry message about a minor cosmetic issue may still be LOW urgency.
- If a ticket touches multiple categories, pick the one that is the ROOT cause
  (e.g. a refund request caused by a bug is Technical, not Billing).
- Sarcasm and complaint tone do not automatically mean high urgency.

Return ONLY valid JSON: a list of objects, one per ticket, in the same order
you received them, each with keys: id, urgency, category, reasoning.
Do not include markdown fences, do not include any text outside the JSON list.
"""

def build_user_prompt(batch_df: pd.DataFrame) -> str:
    tickets = [
        {"id": int(row.id), "ticket_text": row.ticket_text}
        for row in batch_df.itertuples()
    ]
    return "Classify these tickets:\n" + json.dumps(tickets, ensure_ascii=False)


# ---------------------------------------------------------------------------
# API call with retry/backoff
# ---------------------------------------------------------------------------
def call_llm_with_retry(batch_df: pd.DataFrame):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(batch_df)},
                ],
                temperature=0,
            )
            raw_text = response.choices[0].message.content.strip()

            # some models wrap JSON in ```json fences despite instructions — strip defensively
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`")
                raw_text = raw_text.replace("json\n", "", 1).strip()

            parsed = json.loads(raw_text)

            usage = response.usage
            return parsed, usage.prompt_tokens, usage.completion_tokens

        except Exception as e:
            last_error = e
            wait = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            print(f"  [retry {attempt}/{MAX_RETRIES}] error: {e} -> waiting {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"Failed after {MAX_RETRIES} retries. Last error: {last_error}")


# ---------------------------------------------------------------------------
# Validation — catch hallucinated/invalid labels instead of trusting blindly
# ---------------------------------------------------------------------------
def validate_result(item: dict) -> dict:
    urgency = item.get("urgency", "")
    category = item.get("category", "")
    if urgency not in VALID_URGENCY:
        urgency = "Medium"  # safe fallback, flagged below
        item["_flagged"] = True
    if category not in VALID_CATEGORY:
        category = "General"
        item["_flagged"] = True
    item["urgency"] = urgency
    item["category"] = category
    return item


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(INPUT_CSV)
    total_rows = len(df)
    print(f"Loaded {total_rows} tickets from {INPUT_CSV}")

    # Resume from checkpoint if one exists
    if os.path.exists(CHECKPOINT_CSV):
        done_df = pd.read_csv(CHECKPOINT_CSV)
        done_ids = set(done_df["id"].tolist())
        print(f"Found checkpoint with {len(done_ids)} tickets already classified — resuming.")
    else:
        done_df = pd.DataFrame(columns=["id", "urgency", "category", "reasoning"])
        done_ids = set()

    remaining_df = df[~df["id"].isin(done_ids)].reset_index(drop=True)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    flagged_count = 0

    results = []

    num_batches = (len(remaining_df) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_num in range(num_batches):
        start = batch_num * BATCH_SIZE
        end = start + BATCH_SIZE
        batch_df = remaining_df.iloc[start:end]

        print(f"Batch {batch_num + 1}/{num_batches} (rows {start}-{end - 1})...")

        parsed, prompt_tokens, completion_tokens = call_llm_with_retry(batch_df)
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens

        for item in parsed:
            item = validate_result(item)
            if item.get("_flagged"):
                flagged_count += 1
            results.append({
                "id": item["id"],
                "urgency": item["urgency"],
                "category": item["category"],
                "reasoning": item.get("reasoning", ""),
            })

        # checkpoint after every batch so a crash doesn't lose progress
        batch_results_df = pd.DataFrame(results[-len(batch_df):])
        done_df = pd.concat([done_df, batch_results_df], ignore_index=True)
        done_df.to_csv(CHECKPOINT_CSV, index=False)

    # merge classifications back onto original data, preserving original row order
    final_df = df.merge(done_df, on="id", how="left")
    final_df.to_csv(OUTPUT_CSV, index=False)

    # cost calculation
    input_cost = (total_prompt_tokens / 1_000_000) * PRICE_PER_M_INPUT
    output_cost = (total_completion_tokens / 1_000_000) * PRICE_PER_M_OUTPUT
    total_cost = input_cost + output_cost

    print("\n--- Done ---")
    print(f"Classified: {len(results)} new tickets (total in output: {len(final_df)})")
    print(f"Flagged for manual review (invalid label -> fallback used): {flagged_count}")
    print(f"Prompt tokens: {total_prompt_tokens} | Completion tokens: {total_completion_tokens}")
    print(f"Estimated cost: ${total_cost:.6f}")
    print(f"Output written to: {OUTPUT_CSV}")

    # projection for the real 65k-row job
    if total_rows > 0:
        per_row_cost = total_cost / len(results) if results else 0
        projected_65k = per_row_cost * 65000
        print(f"\nProjected cost for 65,000 rows at this rate: ${projected_65k:.2f}")


if __name__ == "__main__":
    main()
