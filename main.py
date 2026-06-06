#!/usr/bin/env python3
"""
Multi-Engine AI Prompt Aggregator

Optimizes a raw question using Google Gemini, then distributes the optimized
prompt to multiple AI chat engines via a launched Chrome browser instance
(ChatGPT, Claude, Perplexity, Gemini), waits for responses, and aggregates
them into answers.md.

See instructions.md for requirements.
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Load .env file if present (supports GOOGLE_API_KEY etc. without exporting env vars)
try:
    from dotenv import load_dotenv
    load_dotenv()  # loads .env from current working directory
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")  # also try next to main.py
except ImportError:
    pass  # python-dotenv not installed; user must rely on real environment variables

from google import genai
from playwright.sync_api import sync_playwright, Page, BrowserContext, TimeoutError as PWTimeout

# ---------------------------
# Configuration
# ---------------------------

# Gemini model for prompt optimization.
# Google frequently deprecates model names (gemini-2.0-flash etc. become 404 "no longer available").
# Default + fallbacks are chosen to be current as of 2026.
GEMINI_MODEL = os.getenv("GEMINI_OPTIMIZER_MODEL", "gemini-2.5-flash")

# Additional models we will try (in order) if the preferred one is unavailable,
# rate-limited, or returns errors. This makes the tool resilient to model churn.
OPTIMIZER_FALLBACK_MODELS: List[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-1.5-flash",
    "gemini-2.0-flash-lite",
]

# Default engines to target (order matters for tab creation)
DEFAULT_ENGINES = ["chatgpt", "claude", "perplexity", "gemini"]

ENGINE_DEFS = {
    "chatgpt": {
        "name": "ChatGPT",
        "url": "https://chatgpt.com/",
        "notes": "May require login. Uses Enter or send button.",
    },
    "claude": {
        "name": "Claude",
        "url": "https://claude.ai/new",
        "notes": "Often requires login. Good Enter support.",
    },
    "perplexity": {
        "name": "Perplexity",
        "url": "https://www.perplexity.ai/",
        "notes": "Search-style input. Enter usually submits.",
    },
    "gemini": {
        "name": "Gemini",
        "url": "https://gemini.google.com/",
        "notes": "Google account may be required for full access.",
    },
}

# System instruction for prompt optimization
OPTIMIZER_INSTRUCTION = """You are an expert AI prompt engineer. Your task is to take a user's raw, initial question and rewrite it into a highly effective, detailed, and optimized prompt.

Rules:
- Make the prompt clear, specific, and unambiguous.
- Add necessary context, constraints, desired output format, tone, and step-by-step reasoning instructions where helpful.
- Preserve the user's original intent and key details.
- Structure the prompt for best results from frontier LLMs (use sections, examples, or explicit requirements if it improves quality).
- Output ONLY the rewritten/optimized prompt text. Do not add any explanations, prefixes like "Here is the optimized prompt:", or surrounding markdown fences.
- The output must be ready to paste directly into another LLM chat interface.
"""


def get_api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "Missing Gemini API key.\n"
            "Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable, "
            "or create a .env file in the project folder with:\n"
            "    GOOGLE_API_KEY=your-key-here"
        )
    return key


def optimize_prompt(raw_question: str, model: str | None = None) -> str:
    """Call Gemini to turn the raw question into a strong prompt. Saves nothing; returns text.

    If a specific model is passed it is tried first. On quota/429 errors we
    automatically try fallback models before giving up.
    """
    print("→ Optimizing prompt with Gemini...")
    client = genai.Client(api_key=get_api_key())

    # Combine instruction + user content
    contents = [
        {"role": "user", "parts": [{"text": OPTIMIZER_INSTRUCTION}]},
        {"role": "user", "parts": [{"text": f"Raw question:\n{raw_question}"}]},
    ]

    # Build candidate list. We put any explicit override first, then the
    # configured default, then the full list of known-current models.
    # Duplicates are removed while preserving order.
    candidates: List[str] = []
    for m in ([model] if model else []) + [GEMINI_MODEL] + OPTIMIZER_FALLBACK_MODELS:
        if m and m not in candidates:
            candidates.append(m)

    last_error = None
    for m in candidates:
        try:
            resp = client.models.generate_content(
                model=m,
                contents=contents,
            )
            text = (resp.text or "").strip()
            if not text:
                last_error = RuntimeError(f"Gemini ({m}) returned empty result.")
                continue
            if m != GEMINI_MODEL:
                print(f"   (Used fallback model: {m})")
            return text
        except Exception as e:
            msg = str(e)
            last_error = e
            # Treat both quota problems and model-unavailable problems as retryable.
            # Google deprecates model IDs regularly (404 "no longer available").
            if ("RESOURCE_EXHAUSTED" in msg or "429" in msg or "quota" in msg.lower()
                    or "NOT_FOUND" in msg or "404" in msg
                    or "no longer available" in msg.lower()):
                print(f"   {m} unavailable or rate limited, trying next model...")
                continue
            # Other unexpected error — fail fast
            raise RuntimeError(f"Gemini optimization failed on model {m}: {e}") from e

    # All models exhausted
    raise RuntimeError(
        f"Gemini optimization failed (all models tried: {', '.join(candidates)}). "
        f"Last error: {last_error}\n\n"
        "Suggestions:\n"
        "  • Re-run with --raw to skip optimization and send your original question directly.\n"
        "  • Set a working model via --optimizer-model gemini-1.5-flash (or GEMINI_OPTIMIZER_MODEL env var).\n"
        "  • Ensure your API key has billing enabled (you mentioned $10 balance)."
    ) from last_error


# ---------------------------
# Browser / Engine Helpers
# ---------------------------

def find_input_locator(page: Page) -> Optional[object]:
    """Try multiple robust strategies to locate the main chat input box."""
    strategies = [
        # 1. ARIA textbox (preferred when labeled)
        lambda: page.get_by_role("textbox").first,
        # 2. Contenteditable divs (very common in modern chat UIs)
        lambda: page.locator('div[contenteditable="true"]').last,
        # 3. Any visible textarea
        lambda: page.locator("textarea:visible").first,
        # 4. Common ChatGPT id
        lambda: page.locator("#prompt-textarea"),
        # 5. Data-testid patterns seen in ChatGPT / others
        lambda: page.locator('[data-testid*="prompt"], [data-testid*="composer"], [data-testid*="input"]').first,
        # 6. Generic role textbox again (broader)
        lambda: page.get_by_role("textbox", name=re.compile("ask|message|help|search|query", re.I)).first,
    ]

    for get_loc in strategies:
        try:
            loc = get_loc()
            # Touch it to see if it resolves without throwing immediately
            if loc and loc.count() > 0:
                # Make sure it's actionable
                loc.first.wait_for(state="visible", timeout=1500)
                return loc.first
        except Exception:
            continue
    return None


def find_send_button(page: Page) -> Optional[object]:
    """Locate a send/submit button near the composer."""
    candidates = [
        page.get_by_role("button", name=re.compile(r"send|submit|arrow|go", re.I)).first,
        page.locator('[data-testid*="send"], button[aria-label*="Send"], button[title*="Send"]').first,
        page.locator('button:has(svg)').last,  # many UIs use icon-only send buttons
    ]
    for loc in candidates:
        try:
            if loc.count() > 0:
                loc.first.wait_for(state="visible", timeout=800)
                if loc.first.is_enabled():
                    return loc.first
        except Exception:
            continue
    return None


def fill_and_submit(page: Page, prompt: str, engine_key: str) -> bool:
    """Inject the prompt into the chat input and trigger send. Returns True on apparent success."""
    # Give the page a second to finish any post-load UI setup (sidebars, modals, etc.)
    try:
        page.wait_for_load_state("networkidle", timeout=8000)
    except PWTimeout:
        pass

    time.sleep(0.8)  # small settle

    input_loc = find_input_locator(page)
    if not input_loc:
        # Last-ditch: try clicking anywhere in the main chat area to focus
        try:
            page.locator("main, [role='main'], #root, body").first.click(position={"x": 400, "y": 400})
            time.sleep(0.4)
            input_loc = find_input_locator(page)
        except Exception:
            pass

    if not input_loc:
        print(f"   ! Could not locate input field on {ENGINE_DEFS[engine_key]['name']}")
        return False

    try:
        input_loc.click(timeout=3000)
        time.sleep(0.2)
        # Clear existing content if any (Ctrl+A + Backspace / Delete works cross platform)
        input_loc.press("ControlOrMeta+A", timeout=1000)
        input_loc.press("Backspace", timeout=1000)
        time.sleep(0.15)

        # Fill works on contenteditable and textareas in modern Playwright
        input_loc.fill(prompt, timeout=10000)
        time.sleep(0.6)  # let UI react (character count, enable send, etc.)

        # Try explicit send button first (more reliable on some UIs)
        send_btn = find_send_button(page)
        if send_btn:
            try:
                send_btn.click(timeout=2000)
                return True
            except Exception:
                pass

        # Fallback: press Enter (works for almost all chat composers)
        input_loc.press("Enter", timeout=2000)
        return True
    except Exception as e:
        print(f"   ! Fill/submit error on {ENGINE_DEFS[engine_key]['name']}: {e}")
        return False


def extract_response_text(page: Page) -> str:
    """Best-effort extraction of the latest assistant/model response text."""
    # Engine-agnostic + common patterns. Order matters: more specific first.
    extraction_strategies = [
        # ChatGPT style
        '[data-message-author-role="assistant"]',
        # Claude / general message containers
        'div[data-testid*="message"], article[data-testid*="message"]',
        # Many UIs put final markdown/prose in these
        '.markdown, .prose, [class*="markdown"], [class*="response"]',
        # Perplexity / others
        '[class*="answer"], [class*="responseContent"], [class*="generated"]',
        # Gemini bubbles
        '[data-test-id*="response"], [class*="model-response"]',
        # Broad last "text block" in main
        'main [class*="text"], main p, main li',
    ]

    texts: List[str] = []
    for sel in extraction_strategies:
        try:
            loc = page.locator(sel)
            count = loc.count()
            if count > 0:
                # Prefer the last visible one
                last = loc.last
                txt = last.inner_text(timeout=2000) or ""
                txt = txt.strip()
                if len(txt) > 15:  # ignore tiny UI strings
                    texts.append(txt)
        except Exception:
            continue

    if texts:
        # Return the longest (usually the most complete last message)
        best = max(texts, key=len)
        return best

    # Very last resort: take a large chunk of the main content area
    try:
        main = page.locator("main").last
        if main.count() > 0:
            t = main.inner_text(timeout=1500) or ""
            # Heuristic: cut off at the last human-like prompt if present (rough)
            return t.strip()[-8000:]
    except Exception:
        pass

    return ""


def wait_for_response_complete(page: Page, engine_key: str, max_wait: int = 180) -> str:
    """
    Wait until generation appears finished.
    Uses two signals:
      - Absence of obvious "stop generating" controls
      - Response text has been stable for several consecutive polls
    """
    engine_name = ENGINE_DEFS[engine_key]["name"]
    print(f"   Waiting for {engine_name} to finish...")

    start = time.time()
    last_text = ""
    stable_passes = 0
    required_stable = 2  # ~3-4 seconds of no change

    while time.time() - start < max_wait:
        # 1. Check for stop/cancel button still present -> still generating
        try:
            stop_controls = page.get_by_role(
                "button", name=re.compile(r"stop|cancel|halt|pause generation", re.I)
            )
            if stop_controls.count() > 0 and stop_controls.first.is_visible():
                time.sleep(1.2)
                continue
        except Exception:
            pass

        # 2. Also check common data attrs used for streaming indicators
        try:
            streaming = page.locator(
                '[class*="streaming"], [class*="generating"], [data-streaming="true"], [aria-busy="true"]'
            )
            if streaming.count() > 0:
                time.sleep(1.0)
                continue
        except Exception:
            pass

        # 3. Extract and compare
        try:
            current = extract_response_text(page)
            if current and current == last_text and len(current) > 30:
                stable_passes += 1
                if stable_passes >= required_stable:
                    return current
            else:
                if current and len(current) > len(last_text or ""):
                    last_text = current
                stable_passes = 0
        except Exception:
            pass

        time.sleep(1.6)

    # Timeout: return whatever we have
    final = extract_response_text(page) or last_text or "[No response captured within timeout]"
    print(f"   (Timeout waiting for {engine_name})")
    return final


def run_distribution(
    optimized_prompt: str,
    engine_keys: List[str],
    profile_dir: Path,
) -> Dict[str, str]:
    """Launch persistent Chrome context, open tabs, distribute, wait, extract."""
    results: Dict[str, str] = {}

    with sync_playwright() as p:
        print("→ Launching new Chrome window (persistent profile for logins)...")
        context: BrowserContext = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            viewport={"width": 1360, "height": 860},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-default-browser-check",
            ],
            # ignore_https_errors=True,  # only if needed
        )

        page_map: Dict[str, Tuple[Page, str]] = {}

        try:
            # Open one tab per engine
            for key in engine_keys:
                if key not in ENGINE_DEFS:
                    print(f"   Skipping unknown engine: {key}")
                    continue
                eng = ENGINE_DEFS[key]
                page = context.new_page()
                print(f"   Opening {eng['name']} tab...")
                try:
                    page.goto(eng["url"], wait_until="domcontentloaded", timeout=35000)
                except PWTimeout:
                    print(f"   (Slow load for {eng['name']}; continuing)")
                # Let the page render its chat UI / possible login interstitials
                time.sleep(2.2)
                page_map[key] = (page, key)

            if not page_map:
                raise RuntimeError("No valid engine tabs were opened.")

            # Give the user a chance to log in if this is the first run with the profile
            print("\n→ Tabs are open in the new Chrome window.")
            print("   If any service asks you to sign in, please log in now in the visible window.")
            print("   The script will proceed in 6 seconds (or press Ctrl+C to abort).")
            try:
                time.sleep(6)
            except KeyboardInterrupt:
                print("\nAborted by user.")
                return results

            # Distribute the prompt
            print("\n→ Injecting optimized prompt into each tab...")
            for key, (page, _) in page_map.items():
                ok = fill_and_submit(page, optimized_prompt, key)
                if ok:
                    print(f"   ✓ Sent to {ENGINE_DEFS[key]['name']}")
                else:
                    print(f"   ✗ Failed to send to {ENGINE_DEFS[key]['name']}")
                time.sleep(0.7)  # slight stagger

            # Wait + extract per tab
            print("\n→ Waiting for all generations to finish (monitor the browser window)...")
            for key, (page, _) in page_map.items():
                try:
                    text = wait_for_response_complete(page, key, max_wait=180)
                    results[key] = text
                    print(f"   ✓ Captured response from {ENGINE_DEFS[key]['name']} ({len(text)} chars)")
                except Exception as e:
                    results[key] = f"[Extraction error: {e}]"
                    print(f"   ! Error capturing {ENGINE_DEFS[key]['name']}: {e}")

        finally:
            # Keep the browser open briefly so the user can inspect tabs
            print("\n→ Aggregation complete. Browser will stay open for review.")
            try:
                input("   Press Enter here when you are ready to close the browser window... ")
            except EOFError:
                pass
            try:
                context.close()
            except Exception:
                pass

    return results


def format_answers_md(raw_question: str, optimized_prompt: str, results: Dict[str, str]) -> str:
    lines = []
    lines.append("# Multi-Engine Answers\n")
    lines.append(f"**Original question:** {raw_question}\n")
    lines.append(f"**Optimized prompt** is saved in `prompt.md` (length: {len(optimized_prompt)} chars).\n")
    lines.append("---\n")

    for key in DEFAULT_ENGINES:  # preserve a nice order
        if key not in results:
            continue
        eng = ENGINE_DEFS[key]
        text = results[key].strip() or "_(no response captured)_"
        lines.append(f"## {eng['name']}\n")
        lines.append(text)
        lines.append("\n---\n")

    # Include any extra engines that were requested
    for key, text in results.items():
        if key in DEFAULT_ENGINES:
            continue
        eng = ENGINE_DEFS.get(key, {"name": key})
        lines.append(f"## {eng['name']}\n")
        lines.append(text.strip() or "_(no response)_")
        lines.append("\n---\n")

    lines.append("\n*Generated by Prompt-engine (instructions.md)*\n")
    return "\n".join(lines)


# ---------------------------
# CLI
# ---------------------------

def parse_engines_arg(value: str) -> List[str]:
    if not value or value.lower() == "all":
        return list(DEFAULT_ENGINES)
    keys = [k.strip().lower() for k in value.split(",") if k.strip()]
    valid = []
    for k in keys:
        if k in ENGINE_DEFS:
            valid.append(k)
        else:
            print(f"Warning: unknown engine '{k}' (valid: {', '.join(ENGINE_DEFS.keys())})")
    return valid or list(DEFAULT_ENGINES)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize a question with Gemini (or skip with --raw) then broadcast it to multiple AI chat engines (ChatGPT, Claude, Perplexity, Gemini) in a real Chrome window."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Raw initial question. If omitted, you will be prompted interactively.",
    )
    parser.add_argument(
        "--engines",
        default="all",
        help="Comma-separated list of engines or 'all'. Default: all. "
             "Valid: chatgpt,claude,perplexity,gemini",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Only run the prompt step (optimization or --raw) and write prompt.md, then exit without launching Chrome.",
    )
    parser.add_argument(
        "--profile-dir",
        default=".chrome-profile",
        help="Directory for persistent Chrome user data (cookies/logins). Default: .chrome-profile",
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=180,
        help="Max seconds to wait per engine for a response (default 180).",
    )
    parser.add_argument(
        "--raw",
        "--skip-optimize",
        dest="raw",
        action="store_true",
        help="Skip the Gemini optimization step entirely and send your raw question to all engines. "
             "Useful when you are out of Gemini quota (you have $10 balance — make sure billing is enabled on the project for the key).",
    )
    parser.add_argument(
        "--optimizer-model",
        dest="optimizer_model",
        help="Override which Gemini model to use for the optimization step (e.g. gemini-1.5-flash or gemini-2.0-flash-lite). "
             "Can also be set via GEMINI_OPTIMIZER_MODEL env var.",
    )

    args = parser.parse_args(argv)

    # Get question
    question = args.question
    if not question:
        try:
            question = input("Enter your initial/raw question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNo question provided. Exiting.")
            return 1
    if not question:
        print("Error: Empty question.")
        return 1

    # Step 1: Optimize (or skip)
    if args.raw:
        optimized = question
        print("→ --raw mode: skipping Gemini optimization. Using your original question directly.")
        prompt_path = Path("prompt.md")
        prompt_path.write_text(optimized, encoding="utf-8")
        print(f"✓ Saved prompt (raw) → {prompt_path} ({len(optimized)} characters)")
    else:
        try:
            optimized = optimize_prompt(question, model=args.optimizer_model)
        except Exception as e:
            err_str = str(e)
            print(f"ERROR during optimization: {e}")

            is_quota = ("RESOURCE_EXHAUSTED" in err_str or "429" in err_str or "quota" in err_str.lower()
                        or "NOT_FOUND" in err_str or "no longer available" in err_str.lower()
                        or "404" in err_str)

            if is_quota:
                print("\n→ Gemini issue (quota or model unavailable). Automatically falling back to using your raw question.")
                print("   (Tip: With $10 balance, ensure billing is enabled on the project for the API key. You can also try --optimizer-model gemini-1.5-flash or gemini-2.5-flash.)")
                optimized = question
            else:
                print("\nYou can re-run with --raw to bypass optimization and still distribute the original question to the browser tabs.")
                return 2

        prompt_path = Path("prompt.md")
        prompt_path.write_text(optimized, encoding="utf-8")
        print(f"✓ Saved {'raw' if optimized == question else 'optimized'} prompt → {prompt_path} ({len(optimized)} characters)")

    if args.no_browser:
        print("Done (no-browser mode).")
        return 0

    # Step 2+3: Browser distribution + aggregation
    engine_keys = parse_engines_arg(args.engines)
    profile_dir = Path(args.profile_dir).resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)

    try:
        results = run_distribution(optimized, engine_keys, profile_dir)
    except Exception as e:
        print(f"ERROR during browser automation: {e}")
        return 3

    # Write answers.md
    answers_md = format_answers_md(question, optimized, results)
    answers_path = Path("answers.md")
    answers_path.write_text(answers_md, encoding="utf-8")
    print(f"\n✓ Saved aggregated answers → {answers_path}")

    print("\nDone. Review prompt.md and answers.md (the browser tabs are still open if you haven't closed them).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
