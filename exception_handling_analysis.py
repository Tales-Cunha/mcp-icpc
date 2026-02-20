# %% [markdown]
# # Exception Handling Developer Profile Analysis
#
# **Dataset:** DevGPT snapshot_20231012 (commit sharings)
#
# **Goal:** Find developers asking ChatGPT about exception handling problems and analyze their prompt patterns.
#
# **Detection Strategy (Context7-Enhanced):**
# Uses real exception handling patterns from official language documentation:
# - Python: try/except/finally, raise, specific exceptions (ValueError, TypeError, KeyError, etc.)
# - JavaScript: try/catch/finally, Promise.reject, .catch(), async/await errors
# - Java: try/catch/finally, throw/throws, NullPointerException, IOException, etc.
# - Node.js: Error-first callbacks, unhandledRejection, async error handling
#
# Patterns sourced from: Python CPython docs, JavaScript.info, GeeksforGeeks Java, Node.js API docs

# %%
import json
import re
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure display
pd.set_option("display.max_colwidth", 100)
sns.set_style("whitegrid")

DATA_ROOT = Path(
    "/home/tales/.cache/kagglehub/datasets/mohamedafouad/devgpt/versions/1/snapshot_20231012"
)
COMMIT_FILE = DATA_ROOT / "20231012_230826_commit_sharings.json"

PROJECT_ROOT = Path.cwd()
OUTPUT_DIR = PROJECT_ROOT

MAX_SOURCES = None  # set to an int for a quick sample


# %%
def assert_data_file(path):
    """Validate that the data file exists at the given path."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing data file: {path}\n"
            "Expected Kaggle cache path. If you only have Git LFS pointers, download the dataset."
        )


assert_data_file(COMMIT_FILE)
print(f"Data file found: {COMMIT_FILE}")

# %% [markdown]
# ## 1. Load and Flatten Data


# %%
def load_json(path):
    """Load JSON data from a file path."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


raw_data = load_json(COMMIT_FILE)
num_sources = len(raw_data.get("Sources", []))
print(f"Loaded {num_sources} sources from commit sharings")


# %%
def flatten_commit_sharings(data, max_sources=None):
    """Flatten DevGPT commit sharings into a DataFrame."""
    rows = []
    sources = data.get("Sources", [])
    if max_sources is not None:
        sources = sources[:max_sources]

    for source_index, source in enumerate(sources):
        source_meta = {
            "source_index": source_index,
            "source_type": source.get("Type"),
            "github_url": source.get("URL"),
            "author": source.get("Author"),
            "repo_name": source.get("RepoName"),
            "repo_language": source.get("RepoLanguage"),
            "sha": source.get("Sha"),
            "message": source.get("Message"),
            "author_at": source.get("AuthorAt"),
            "commit_at": source.get("CommitAt"),
        }

        for sharing_index, sharing in enumerate(source.get("ChatgptSharing", []) or []):
            mention = sharing.get("Mention") or {}
            sharing_meta = {
                "chatgpt_sharing_index": sharing_index,
                "chatgpt_url": sharing.get("URL"),
                "chatgpt_title": sharing.get("Title"),
                "chatgpt_model": sharing.get("Model"),
                "chatgpt_status": sharing.get("Status"),
                "chatgpt_date_of_conversation": sharing.get("DateOfConversation"),
                "chatgpt_num_prompts": sharing.get("NumberOfPrompts"),
                "chatgpt_tokens_prompts": sharing.get("TokensOfPrompts"),
                "chatgpt_tokens_answers": sharing.get("TokensOfAnswers"),
                "mention_author": mention.get("MentionedAuthor"),
            }

            conversations = sharing.get("Conversations", []) or []
            if not conversations:
                continue

            for conv_index, conv in enumerate(conversations):
                code_snippets = conv.get("ListOfCode", []) or []
                is_developer_turn = conv_index % 2 == 0
                row = {
                    **source_meta,
                    **sharing_meta,
                    "conversation_index": conv_index,
                    "is_developer_turn": is_developer_turn,
                    "prompt": conv.get("Prompt", "") or "",
                    "answer": conv.get("Answer", "") or "",
                    "num_code_snippets": len(code_snippets),
                    "code_languages": [
                        s.get("Type") for s in code_snippets if s.get("Type")
                    ],
                }
                rows.append(row)

    return pd.DataFrame(rows)


# %%
conversations_df = flatten_commit_sharings(raw_data, max_sources=MAX_SOURCES)
print(f"Total conversations extracted: {len(conversations_df)}")
print(f"Developer turns: {conversations_df['is_developer_turn'].sum()}")
print(f"ChatGPT responses: {(~conversations_df['is_developer_turn']).sum()}")
print(f"Unique authors: {conversations_df['author'].nunique()}")
print(f"Unique ChatGPT conversations: {conversations_df['chatgpt_url'].nunique()}")

# %% [markdown]
# ## 2. Exception Patterns from Official Documentation (Context7)
#
# These patterns are sourced from official language documentation via Context7:
# - Python CPython docs: try/except/else/finally, specific exceptions
# - JavaScript.info: try/catch/finally, Promise error handling
# - GeeksforGeeks Java: try/catch, throw/throws, common exceptions
# - Node.js API: Error-first callbacks, async error handling

# %%
# =============================================================================
# PYTHON EXCEPTION PATTERNS (from CPython docs)
# Source: https://github.com/python/cpython/blob/main/Doc/tutorial/errors.rst
# =============================================================================
PYTHON_EXCEPTION_PATTERNS = {
    # Specific Python exception classes (from CPython docs)
    "python_builtin_exceptions": re.compile(
        r"\b(ZeroDivisionError|NameError|TypeError|ValueError|KeyError|"
        r"AttributeError|IndexError|FileNotFoundError|ImportError|ModuleNotFoundError|"
        r"RuntimeError|StopIteration|AssertionError|OSError|PermissionError|"
        r"ConnectionError|RecursionError|MemoryError|OverflowError|"
        r"SyntaxError|IndentationError|TabError|SystemExit|KeyboardInterrupt)\b"
    ),
    # Python try/except/else/finally pattern
    "python_try_except": re.compile(
        r"(try\s*:|except\s+\w+(\s+as\s+\w+)?|except\s*:|else\s*:|finally\s*:)",
        re.MULTILINE,
    ),
    # Python raise statement
    "python_raise": re.compile(r"\braise\s+(\w+Error|\w+Exception|Exception)\b"),
    # Python traceback pattern
    "python_traceback": re.compile(
        r"(Traceback \(most recent call last\)|File \"[^\"]+\", line \d+)"
    ),
}

# =============================================================================
# JAVASCRIPT EXCEPTION PATTERNS (from JavaScript.info)
# Source: https://javascript.info error-handling docs
# =============================================================================
JAVASCRIPT_EXCEPTION_PATTERNS = {
    # JS built-in error types
    "js_error_types": re.compile(
        r"\b(Error|TypeError|ReferenceError|SyntaxError|RangeError|"
        r"URIError|EvalError|AggregateError)\b"
    ),
    # JS try/catch/finally
    "js_try_catch": re.compile(
        r"(try\s*\{|catch\s*\(\s*\w*\s*\)\s*\{|finally\s*\{)", re.MULTILINE
    ),
    # JS throw statement
    "js_throw": re.compile(
        r"\bthrow\s+(new\s+)?(Error|TypeError|ReferenceError|\w+Error)\s*\("
    ),
    # Promise error handling (from JavaScript.info async docs)
    "js_promise_errors": re.compile(
        r"(Promise\.reject|\.catch\s*\(|\.then\s*\([^,]+,\s*\w+\)|"
        r"UnhandledPromiseRejection|unhandledRejection)"
    ),
    # Async/await error handling
    "js_async_errors": re.compile(
        r"(async\s+function.*try|await\s+.*\.catch|try\s*\{[^}]*await)"
    ),
}

# =============================================================================
# JAVA EXCEPTION PATTERNS (from GeeksforGeeks)
# Source: https://www.geeksforgeeks.org/java exception docs
# =============================================================================
JAVA_EXCEPTION_PATTERNS = {
    # Java built-in exceptions
    "java_exceptions": re.compile(
        r"\b(NullPointerException|ArithmeticException|ArrayIndexOutOfBoundsException|"
        r"StringIndexOutOfBoundsException|ClassNotFoundException|IOException|"
        r"FileNotFoundException|NumberFormatException|IllegalArgumentException|"
        r"IllegalStateException|NoSuchElementException|ConcurrentModificationException|"
        r"OutOfMemoryError|StackOverflowError|ClassCastException|"
        r"UnsupportedOperationException|InterruptedException|SecurityException)\b"
    ),
    # Java try/catch/finally
    "java_try_catch": re.compile(
        r"(try\s*\{|catch\s*\(\s*\w+(\s+\w+)?\s*\)\s*\{|finally\s*\{)", re.MULTILINE
    ),
    # Java throw/throws
    "java_throw_throws": re.compile(
        r"(\bthrow\s+new\s+\w+(Exception|Error)|throws\s+\w+(Exception|Error))"
    ),
}

# =============================================================================
# NODE.JS ERROR PATTERNS (from Node.js API docs)
# Source: https://nodejs.org/api/errors
# =============================================================================
NODEJS_ERROR_PATTERNS = {
    # Node.js error-first callback pattern
    "nodejs_error_first_callback": re.compile(
        r"(function\s*\(\s*err\s*,|=>\s*\{\s*if\s*\(\s*err\s*\)|"
        r"if\s*\(\s*err(or)?\s*\)\s*(return|throw)|"
        r"callback\s*\(\s*err|cb\s*\(\s*err)"
    ),
    # Node.js specific error codes
    "nodejs_error_codes": re.compile(
        r"\b(ENOENT|EACCES|ECONNREFUSED|ECONNRESET|ETIMEDOUT|ENOTFOUND|"
        r"EPERM|EEXIST|EISDIR|ENOTDIR|ENOTEMPTY|ERR_\w+)\b"
    ),
    # Node.js process error events
    "nodejs_process_errors": re.compile(
        r"(process\.on\s*\(\s*['\"]uncaughtException|"
        r"process\.on\s*\(\s*['\"]unhandledRejection|"
        r"uncaughtException|unhandledRejection)"
    ),
}

# =============================================================================
# HTTP/API ERROR PATTERNS
# =============================================================================
HTTP_ERROR_PATTERNS = {
    # HTTP status codes (4xx, 5xx)
    "http_status_errors": re.compile(
        r"(HTTP\s*(error\s*)?[45]\d{2}|status\s*(code\s*)?[45]\d{2}|"
        r"\b(400|401|403|404|405|408|429|500|501|502|503|504)\b\s*(error|status)?)"
    ),
    # API/network error phrases
    "network_errors": re.compile(
        r"(connection\s+(refused|reset|timed?\s*out|failed)|"
        r"network\s+error|request\s+(failed|timed?\s*out)|"
        r"fetch\s+failed|timeout\s+(error|exception)|"
        r"socket\s+(error|closed|hangup))",
        re.IGNORECASE,
    ),
}

# =============================================================================
# EXCEPTION HANDLING DISCUSSION PATTERNS
# Phrases that indicate discussing exception handling (not just code)
# =============================================================================
DISCUSSION_PATTERNS = {
    # Developer asking about error
    "asking_about_error": re.compile(
        r"(getting\s+(an?|this|the)\s+error|"
        r"(i|we)\s+(got|get|have|see|receive[d]?)\s+(an?|this|the)?\s*error|"
        r"(throws?|throwing|raised?|raising)\s+(an?|this)\s+(error|exception)|"
        r"error\s+(message|occurs?|when|while|says?)|"
        r"why\s+(am\s+i|do\s+i|does\s+it)\s+(get|see|have))",
        re.IGNORECASE,
    ),
    # Developer asking how to handle
    "asking_how_to_handle": re.compile(
        r"(how\s+(to|do\s+i|can\s+i|should\s+i)\s+(handle|catch|fix|resolve|debug)|"
        r"(best|proper|correct)\s+(way|practice)\s+to\s+(handle|catch)|"
        r"exception\s+handling|error\s+handling|"
        r"(handle|catch)\s+(this|the|an?)\s+(error|exception))",
        re.IGNORECASE,
    ),
    # ChatGPT explaining error cause
    "explaining_error_cause": re.compile(
        r"(the\s+error\s+(occurs?|happens?|is\s+caused|means|indicates)|"
        r"this\s+(error|exception)\s+(occurs?|happens?|means|indicates|is\s+thrown)|"
        r"(you('re|\s+are)|this\s+is)\s+(getting|receiving|seeing)\s+.*error|"
        r"the\s+(issue|problem)\s+(is|occurs?|happens?)|"
        r"because\s+.*\s+(null|undefined|missing|invalid))",
        re.IGNORECASE,
    ),
    # ChatGPT teaching exception handling
    "teaching_exception_handling": re.compile(
        r"(to\s+handle\s+(this|the|an?)?\s*(error|exception)|"
        r"(you\s+(can|should|need\s+to)|try\s+to)\s+(catch|handle|wrap)|"
        r"(use|add|implement)\s+(a\s+)?(try[-\s]?catch|try[-\s]?except|error\s+handl)|"
        r"(wrap|surround)\s+.*\s+(in|with)\s+(a\s+)?try|"
        r"(catch|except)\s+(the|this|any)\s+(error|exception))",
        re.IGNORECASE,
    ),
    # Debugging guidance
    "debugging_guidance": re.compile(
        r"(to\s+(fix|resolve|debug)\s+(this|the|your)|"
        r"(the\s+)?(fix|solution|resolution)\s+(is|would\s+be)|"
        r"to\s+(solve|address)\s+(this|the)\s+(issue|problem|error)|"
        r"(check|verify|ensure|make\s+sure)\s+.*\s+(before|to\s+avoid|to\s+prevent))",
        re.IGNORECASE,
    ),
}


def detect_exception_patterns(text, pattern_dict):
    """Detect exception patterns in text using a pattern dictionary."""
    if not text:
        return []
    matches = []
    for label, pattern in pattern_dict.items():
        if pattern.search(text):
            matches.append(label)
    return matches


def detect_all_exception_patterns(text):
    """Detect all exception patterns across all languages."""
    if not text:
        return {"language_patterns": [], "discussion_patterns": []}

    language_patterns = []
    discussion_patterns = []

    # Language-specific patterns
    for pattern_name in detect_exception_patterns(text, PYTHON_EXCEPTION_PATTERNS):
        language_patterns.append(f"python:{pattern_name}")
    for pattern_name in detect_exception_patterns(text, JAVASCRIPT_EXCEPTION_PATTERNS):
        language_patterns.append(f"js:{pattern_name}")
    for pattern_name in detect_exception_patterns(text, JAVA_EXCEPTION_PATTERNS):
        language_patterns.append(f"java:{pattern_name}")
    for pattern_name in detect_exception_patterns(text, NODEJS_ERROR_PATTERNS):
        language_patterns.append(f"nodejs:{pattern_name}")
    for pattern_name in detect_exception_patterns(text, HTTP_ERROR_PATTERNS):
        language_patterns.append(f"http:{pattern_name}")

    # Discussion patterns
    discussion_patterns = detect_exception_patterns(text, DISCUSSION_PATTERNS)

    return {
        "language_patterns": language_patterns,
        "discussion_patterns": discussion_patterns,
    }


# %% [markdown]
# ## 3. Apply Exception Detection

# %%
# Analyze BOTH prompt AND answer for each conversation turn
# The answer reveals what ChatGPT understood the topic to be


def analyze_conversation(row):
    """Analyze both prompt and answer for exception patterns."""
    prompt_analysis = detect_all_exception_patterns(row["prompt"])
    answer_analysis = detect_all_exception_patterns(row["answer"])
    title_analysis = detect_all_exception_patterns(row["chatgpt_title"])

    return {
        "prompt_lang_patterns": prompt_analysis["language_patterns"],
        "prompt_disc_patterns": prompt_analysis["discussion_patterns"],
        "answer_lang_patterns": answer_analysis["language_patterns"],
        "answer_disc_patterns": answer_analysis["discussion_patterns"],
        "title_lang_patterns": title_analysis["language_patterns"],
        "title_disc_patterns": title_analysis["discussion_patterns"],
    }


# Apply analysis
analysis_results = conversations_df.apply(
    analyze_conversation, axis=1, result_type="expand"
)
conversations_df = pd.concat([conversations_df, analysis_results], axis=1)

# Determine if exception-related based on ANY pattern match
conversations_df["has_exception_patterns"] = (
    (conversations_df["prompt_lang_patterns"].apply(len) > 0)
    | (conversations_df["prompt_disc_patterns"].apply(len) > 0)
    | (conversations_df["answer_lang_patterns"].apply(len) > 0)
    | (conversations_df["answer_disc_patterns"].apply(len) > 0)
    | (conversations_df["title_lang_patterns"].apply(len) > 0)
)

# Count patterns
print(
    f"Conversations with exception patterns: {conversations_df['has_exception_patterns'].sum()}"
)
print(
    f"  - In prompt (language): {conversations_df['prompt_lang_patterns'].apply(len).gt(0).sum()}"
)
print(
    f"  - In prompt (discussion): {conversations_df['prompt_disc_patterns'].apply(len).gt(0).sum()}"
)
print(
    f"  - In answer (language): {conversations_df['answer_lang_patterns'].apply(len).gt(0).sum()}"
)
print(
    f"  - In answer (discussion): {conversations_df['answer_disc_patterns'].apply(len).gt(0).sum()}"
)
print(f"  - In title: {conversations_df['title_lang_patterns'].apply(len).gt(0).sum()}")

# %%
# Get all unique patterns found
all_lang_patterns = []
all_disc_patterns = []

for col in ["prompt_lang_patterns", "answer_lang_patterns", "title_lang_patterns"]:
    for patterns in conversations_df[col]:
        all_lang_patterns.extend(patterns)

for col in ["prompt_disc_patterns", "answer_disc_patterns"]:
    for patterns in conversations_df[col]:
        all_disc_patterns.extend(patterns)

lang_pattern_counter = Counter(all_lang_patterns)
disc_pattern_counter = Counter(all_disc_patterns)

print("\nLanguage-specific patterns found:")
for pattern, count in lang_pattern_counter.most_common(15):
    print(f"  {pattern}: {count}")

print("\nDiscussion patterns found:")
for pattern, count in disc_pattern_counter.most_common():
    print(f"  {pattern}: {count}")

# %%
# Filter to developer turns in exception-related conversations
developer_exception_df = conversations_df[
    (conversations_df["is_developer_turn"] == True)
    & (conversations_df["has_exception_patterns"] == True)
].copy()

print(
    f"\nDeveloper prompts in exception-related conversations: {len(developer_exception_df)}"
)
print(f"Unique developers: {developer_exception_df['author'].nunique()}")
print(
    f"Unique ChatGPT conversations: {developer_exception_df['chatgpt_url'].nunique()}"
)

# %% [markdown]
# ## 4. Prompt Pattern Classification

# %%
CODE_HINT_RE = re.compile(
    r"```|\bdef\b|\bclass\b|\bimport\b|\bfunction\b|\bconst\b|\blet\b|\bvar\b|;\s*$",
    re.IGNORECASE | re.MULTILINE,
)
ERROR_MSG_RE = re.compile(r"(error|exception|traceback|failed|crash)", re.IGNORECASE)


def classify_prompt_pattern(prompt):
    """Classify prompt into a pattern label."""
    text = (prompt or "").strip()
    lower = text.lower()
    has_code = bool(CODE_HINT_RE.search(text))
    has_error = bool(ERROR_MSG_RE.search(text))

    if has_code and has_error:
        return "CODE_ERROR"
    if lower.startswith("how to") or "how do i" in lower or "how can i" in lower:
        return "HOW_TO"
    if "best practice" in lower or "proper way" in lower or "recommended" in lower:
        return "DESIGN"
    if (
        "fix" in lower
        or "not working" in lower
        or "doesn't work" in lower
        or "broken" in lower
    ):
        return "FIX_THIS"
    if "why" in lower or "unexpected" in lower or "debug" in lower or "issue" in lower:
        return "DEBUG"
    return "OTHER"


developer_exception_df["prompt_pattern"] = developer_exception_df["prompt"].apply(
    classify_prompt_pattern
)

print("Prompt pattern distribution:")
print(developer_exception_df["prompt_pattern"].value_counts())

# %% [markdown]
# ## 5. Language Detection from Patterns


# %%
def detect_primary_language(row):
    """Detect primary language from exception patterns."""
    all_patterns = (
        row["prompt_lang_patterns"]
        + row["answer_lang_patterns"]
        + row["title_lang_patterns"]
    )

    lang_counts = Counter()
    for p in all_patterns:
        lang = p.split(":")[0]
        lang_counts[lang] += 1

    if lang_counts:
        return lang_counts.most_common(1)[0][0]
    return "unknown"


developer_exception_df["detected_language"] = developer_exception_df.apply(
    detect_primary_language, axis=1
)

print("\nDetected languages from exception patterns:")
print(developer_exception_df["detected_language"].value_counts())

# %% [markdown]
# ## 6. Developer Profiles


# %%
def build_developer_profiles(df):
    """Build developer-level profiles."""
    profiles = []
    grouped = df.groupby("author", dropna=False)

    for author, group in grouped:
        author_value = author if pd.notna(author) else "unknown"

        # Prompt patterns
        pattern_counts = group["prompt_pattern"].value_counts().to_dict()
        dominant_pattern = (
            max(pattern_counts, key=pattern_counts.get) if pattern_counts else "OTHER"
        )

        # Language patterns
        all_lang_patterns = []
        for col in ["prompt_lang_patterns", "answer_lang_patterns"]:
            for patterns in group[col]:
                all_lang_patterns.extend(patterns)
        lang_pattern_counts = Counter(all_lang_patterns)

        # Discussion patterns
        all_disc_patterns = []
        for col in ["prompt_disc_patterns", "answer_disc_patterns"]:
            for patterns in group[col]:
                all_disc_patterns.extend(patterns)
        disc_pattern_counts = Counter(all_disc_patterns)

        # Detected languages
        detected_langs = group["detected_language"].value_counts().to_dict()

        # Metadata
        repo_names = sorted(set(group["repo_name"].dropna().tolist()))
        languages = group["repo_language"].value_counts(dropna=True).to_dict()
        titles = group["chatgpt_title"].dropna().unique().tolist()
        chatgpt_urls = group["chatgpt_url"].unique().tolist()
        github_urls = group["github_url"].unique().tolist()

        profiles.append(
            {
                "author": author_value,
                "exception_conversation_count": len(group),
                "dominant_prompt_pattern": dominant_pattern,
                "prompt_pattern_counts": pattern_counts,
                "detected_languages": detected_langs,
                "language_patterns": dict(lang_pattern_counts.most_common(10)),
                "discussion_patterns": dict(disc_pattern_counts.most_common(5)),
                "conversation_titles": titles[:5],
                "repo_names": repo_names,
                "repo_languages": languages,
                "chatgpt_urls": chatgpt_urls[:5],
                "github_urls": github_urls[:3],
            }
        )

    return pd.DataFrame(profiles)


profiles_df = build_developer_profiles(developer_exception_df)
profiles_df = profiles_df.sort_values("exception_conversation_count", ascending=False)

print(f"Total developers with exception-related conversations: {len(profiles_df)}")

# %%
# Top developers
profiles_df.head(10)[
    [
        "author",
        "exception_conversation_count",
        "dominant_prompt_pattern",
        "detected_languages",
    ]
]

# %% [markdown]
# ## 7. Sample Conversations

# %%
print("Sample exception-related conversations:")
print("=" * 70)

for idx, row in developer_exception_df.head(5).iterrows():
    print(f"\nTitle: {row['chatgpt_title']}")
    print(f"Prompt Pattern: {row['prompt_pattern']}")
    print(f"Detected Language: {row['detected_language']}")
    print(f"Lang Patterns: {row['prompt_lang_patterns'][:3]}...")
    print(f"Disc Patterns: {row['prompt_disc_patterns']}")
    prompt = str(row["prompt"])[:200] if row["prompt"] else ""
    print(f"Prompt: {prompt}...")
    print("-" * 70)

# %% [markdown]
# ## 8. Visualizations

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Prompt pattern distribution
pattern_counts = developer_exception_df["prompt_pattern"].value_counts()
axes[0, 0].bar(pattern_counts.index, pattern_counts.values, color="steelblue")
axes[0, 0].set_title("Developer Prompt Pattern Distribution")
axes[0, 0].set_xlabel("Pattern")
axes[0, 0].set_ylabel("Count")
axes[0, 0].tick_params(axis="x", rotation=45)

# 2. Detected languages
lang_counts = developer_exception_df["detected_language"].value_counts()
axes[0, 1].pie(
    lang_counts.values, labels=lang_counts.index, autopct="%1.1f%%", startangle=90
)
axes[0, 1].set_title("Detected Languages from Exception Patterns")

# 3. Top language patterns
if lang_pattern_counter:
    top_lang_patterns = pd.Series(
        dict(lang_pattern_counter.most_common(10))
    ).sort_values()
    axes[1, 0].barh(top_lang_patterns.index, top_lang_patterns.values, color="seagreen")
    axes[1, 0].set_title("Top Language-Specific Exception Patterns")
    axes[1, 0].set_xlabel("Count")

# 4. Discussion patterns
if disc_pattern_counter:
    disc_patterns = pd.Series(dict(disc_pattern_counter.most_common(5))).sort_values()
    axes[1, 1].barh(disc_patterns.index, disc_patterns.values, color="coral")
    axes[1, 1].set_title("Discussion Patterns (How developers ask)")
    axes[1, 1].set_xlabel("Count")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "exception_analysis_plots.png", dpi=150)
plt.show()

# %% [markdown]
# ## 9. Summary Statistics

# %%
print("=" * 70)
print("EXCEPTION HANDLING ANALYSIS SUMMARY (Context7 Enhanced)")
print("=" * 70)
print(f"\nDataset: DevGPT snapshot_20231012 (commits)")
print(f"Total conversations extracted: {len(conversations_df):,}")
print(f"Developer turns: {conversations_df['is_developer_turn'].sum():,}")
print(f"\n--- Detection Results ---")
print(
    f"Conversations with exception patterns: {conversations_df['has_exception_patterns'].sum()}"
)
print(f"Developer prompts in exception conversations: {len(developer_exception_df):,}")
print(f"Unique developers: {developer_exception_df['author'].nunique()}")
print(
    f"Unique ChatGPT conversations: {developer_exception_df['chatgpt_url'].nunique()}"
)

print(f"\n--- Detected Languages ---")
for lang, count in developer_exception_df["detected_language"].value_counts().items():
    print(f"  {lang}: {count}")

print(f"\n--- Prompt Patterns ---")
for pattern, count in developer_exception_df["prompt_pattern"].value_counts().items():
    print(f"  {pattern}: {count} ({100 * count / len(developer_exception_df):.1f}%)")

print(f"\n--- Top Language Patterns (from Context7 docs) ---")
for pattern, count in lang_pattern_counter.most_common(10):
    print(f"  {pattern}: {count}")

print(f"\n--- Discussion Patterns ---")
for pattern, count in disc_pattern_counter.most_common():
    print(f"  {pattern}: {count}")

print(f"\n--- Top 5 Developers ---")
for _, row in profiles_df.head(5).iterrows():
    print(f"  {row['author']}: {row['exception_conversation_count']} conversations")
print("=" * 70)

# %% [markdown]
# ## 10. Export Results

# %%
# Export exception conversations
exception_csv = OUTPUT_DIR / "exception_conversations.csv"
export_cols = [
    "author",
    "repo_name",
    "repo_language",
    "github_url",
    "chatgpt_url",
    "chatgpt_title",
    "chatgpt_model",
    "prompt_pattern",
    "detected_language",
    "prompt_lang_patterns",
    "prompt_disc_patterns",
    "answer_lang_patterns",
    "answer_disc_patterns",
    "prompt",
    "answer",
]
developer_exception_df[export_cols].to_csv(exception_csv, index=False)
print(f"Saved: {exception_csv}")

# Export developer profiles
profiles_json = OUTPUT_DIR / "developer_profiles.json"
profiles_df.to_json(profiles_json, orient="records", indent=2)
print(f"Saved: {profiles_json}")

# Export pattern statistics
patterns_json = OUTPUT_DIR / "exception_patterns.json"
with open(patterns_json, "w") as f:
    json.dump(
        {
            "language_patterns": dict(lang_pattern_counter.most_common()),
            "discussion_patterns": dict(disc_pattern_counter.most_common()),
            "sources": {
                "python": "CPython docs - https://github.com/python/cpython/blob/main/Doc/tutorial/errors.rst",
                "javascript": "JavaScript.info - https://javascript.info error handling",
                "java": "GeeksforGeeks Java - https://www.geeksforgeeks.org/java exception docs",
                "nodejs": "Node.js API - https://nodejs.org/api/errors",
            },
        },
        f,
        indent=2,
    )
print(f"Saved: {patterns_json}")

# Export summary stats
summary_txt = OUTPUT_DIR / "analysis_summary.txt"
with open(summary_txt, "w") as f:
    f.write("DevGPT Exception Handling Analysis Summary (Context7 Enhanced)\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Total conversations: {len(conversations_df)}\n")
    f.write(f"Developer turns: {conversations_df['is_developer_turn'].sum()}\n")
    f.write(
        f"Exception-related conversations: {conversations_df['has_exception_patterns'].sum()}\n"
    )
    f.write(f"Developer prompts in exception convs: {len(developer_exception_df)}\n")
    f.write(f"Unique developers: {developer_exception_df['author'].nunique()}\n\n")

    f.write("Detected Languages:\n")
    for lang, count in (
        developer_exception_df["detected_language"].value_counts().items()
    ):
        f.write(f"  {lang}: {count}\n")

    f.write("\nPrompt Patterns:\n")
    for p, c in developer_exception_df["prompt_pattern"].value_counts().items():
        f.write(f"  {p}: {c}\n")

    f.write("\nTop Language Patterns (Context7 sourced):\n")
    for pattern, count in lang_pattern_counter.most_common(15):
        f.write(f"  {pattern}: {count}\n")

    f.write("\nDiscussion Patterns:\n")
    for pattern, count in disc_pattern_counter.most_common():
        f.write(f"  {pattern}: {count}\n")

print(f"Saved: {summary_txt}")
