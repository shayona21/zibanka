#%% libraries
import pandas as pd
import json
# pip install google-genai

import os
import time
import unicodedata
from pathlib import Path
from google import genai
from google.genai import types
from werkzeug.utils import secure_filename

#constants 
MODEL_NAME = "gemini-2.5-flash"
BATCH_SIZE = 50

#%% helpers 
def srt_to_dataframe(file_path):
    """
    Convert SRT subtitle file into pandas DataFrame.

    Output columns:
    index, start_time, end_time, dialogue

    Multi-line subtitles are preserved using <n>
    """

    with open(file_path, "r", encoding="utf-8-sig") as file:
        content = file.read()

    blocks = content.strip().split("\n\n")

    rows = []

    for block in blocks:
        lines = block.strip().split("\n")

        if len(lines) < 3:
            continue

        subtitle_index = lines[0].strip()

        time_line = lines[1].strip()
        start_time, end_time = time_line.split(" --> ")

        # Preserve subtitle line breaks
        dialogue = "<n>".join(lines[2:]).strip()

        rows.append({
            "index": int(subtitle_index),
            "start_time": start_time,
            "end_time": end_time,
            "dialogue": dialogue
        })

    df = pd.DataFrame(rows)

    return df


def trim_df(df): 
    return df[["index", "dialogue"]].copy()


def split_dataframe_into_batches(df, batch_size=BATCH_SIZE):
    """
    Split dataframe into sequential batches.

    Returns:
        List of smaller dataframes
    """

    batches = []

    for start_idx in range(0, len(df), batch_size):
        batch_df = df.iloc[start_idx:start_idx + batch_size]
        batches.append(batch_df)

    return batches

# %%

def dataframe_batch_to_json(batch_df):
    """
    Convert dataframe batch into JSON string.

    Output format:
    [
        {
            "index": 1,
            "dialogue": "hello"
        }
    ]
    """

    records = batch_df.to_dict(orient="records")

    json_string = json.dumps(
        records,
        ensure_ascii=False,
        indent=2
    )

    return json_string
# %% model providers (Claude or Gemini) and the shared prompt
PROVIDERS = {
    "claude": "Claude",
    "gemini": "Gemini",
}
DEFAULT_PROVIDER = "claude"
CLAUDE_MODEL_NAME = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
CLAUDE_EFFORT = os.environ.get("CLAUDE_EFFORT", "medium")   # low / medium / high
CLAUDE_MAX_TOKENS = 32000
API_ATTEMPTS = 2   # a failed or unreadable API response is retried once

# Native script of each input language, with its Unicode ranges. Used both in the
# prompt and to catch output written in the wrong script (the "mixed languages" problem).
LANGUAGE_SCRIPTS = {
    "Hindi": ("Devanagari", [(0x0900, 0x097F), (0xA8E0, 0xA8FF)]),
    "Marathi": ("Devanagari", [(0x0900, 0x097F), (0xA8E0, 0xA8FF)]),
    "Bengali": ("Bengali", [(0x0980, 0x09FF)]),
    "Telugu": ("Telugu", [(0x0C00, 0x0C7F)]),
    "Tamil": ("Tamil", [(0x0B80, 0x0BFF)]),
    "Urdu": ("Urdu (Perso-Arabic)", [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
                                     (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    "Gujarati": ("Gujarati", [(0x0A80, 0x0AFF)]),
    "Kannada": ("Kannada", [(0x0C80, 0x0CFF)]),
    "Malayalam": ("Malayalam", [(0x0D00, 0x0D7F)]),
    "Odia (Oriya)": ("Odia", [(0x0B00, 0x0B7F)]),
}


def build_transliteration_prompt(input_language):
    """
    Builds the instruction prompt. The same prompt is sent to Claude and Gemini.
    """

    script_name = LANGUAGE_SCRIPTS.get(input_language, (input_language, []))[0]

    prompt = f"""
You convert subtitle dialogue from Romanized {input_language} into native {input_language} script ({script_name}).

You are given a JSON array of subtitle lines from an SRT file. Each object has:
- "index": the subtitle number
- "dialogue": the subtitle text, typed in informal Romanized {input_language}

How to convert:
- Convert in context, not with a fixed letter-by-letter mapping. Subtitle romanization is informal: vowel length, retroflex consonants (t/ṭ, d/ḍ, n/ṇ, l/ḷ) and doubled consonants are often unmarked or spelled inconsistently. For example, "nenu", "nēnu" and "neenu" can all be the same word. Work out the intended word from the sentence and the neighbouring lines, then write it the way a native {input_language} writer would spell it.
- If a line uses a formal romanization scheme (ISO 15919, IAST or ITRANS, for example with diacritics like ā, ṭ, ṇ), follow that scheme exactly instead of guessing.
- English words must also be written in {script_name} script, the way {input_language} speakers say them. For example, "Sorry", "Thank you", "OK" and "Please" are written phonetically in {script_name}, not left in English letters.
- Transliterate, never translate: keep the same words, only change the script. Do not add, remove, shorten, merge or reorder words.
- Text that is already in {script_name} script (for example speaker labels in brackets) stays exactly as it is.
- The output may contain only {script_name} script, digits, punctuation and spaces. Never write any part of a line in another language's script: no Latin, and no Devanagari, Tamil, Kannada, Bengali or any other script that is not {script_name}.

Keep exactly as they are:
- "XXX", wherever it appears, alone or inside a line.
- "<n>" markers, in the same positions (they are line breaks inside one subtitle).
- Punctuation, ellipses and brackets.

SDH lines: if the dialogue starts with "SDH", keep the word "SDH" in English and translate the bracketed English description into {input_language}, written in {script_name} script.

Uncertain words: if a word could reasonably be read more than one way and the context does not settle it, choose the reading that best fits the dialogue and list it under "uncertain", so a reviewer can check it against the audio. Use an empty list when you are confident.

Output STRICT VALID JSON ONLY: no markdown, no code fences, no commentary. Return a JSON array with exactly one object for every input object, in the same order, with the same "index" values. Each object must have exactly these keys:
{{"index": <same index as the input>, "translit_dialogue": "<the line in {script_name} script>", "uncertain": [{{"word": "<romanized word>", "chosen": "<what you wrote>", "alternatives": ["<other possible spelling>"]}}]}}
"""
    return prompt.strip()


def build_full_prompt(batch_json, input_language):
    return f"""{build_transliteration_prompt(input_language)}

Here is the input JSON array:
{batch_json}"""


def parse_json_array(response_text):
    """
    Parse the model's reply as JSON. Tolerates a stray markdown fence or text
    around the array, which models occasionally add despite the instructions.
    """

    text = (response_text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def create_client(provider):
    if provider == "claude":
        required = ["ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_ORGANIZATION_ID",
                    "ANTHROPIC_SERVICE_ACCOUNT_ID"]
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            raise ValueError(f"Missing environment variables for Claude: {', '.join(missing)}")

        import anthropic
        import google.auth.transport.requests
        import google.oauth2.id_token
        from anthropic import WorkloadIdentityCredentials

        def fetch_google_identity_token():
            # Google-signed token for the VM's service account (only works on the GCP VM)
            return google.oauth2.id_token.fetch_id_token(
                google.auth.transport.requests.Request(), "https://api.anthropic.com")

        return anthropic.Anthropic(
            credentials=WorkloadIdentityCredentials(
                identity_token_provider=fetch_google_identity_token,
                federation_rule_id=os.environ["ANTHROPIC_FEDERATION_RULE_ID"],
                organization_id=os.environ["ANTHROPIC_ORGANIZATION_ID"],
                service_account_id=os.environ["ANTHROPIC_SERVICE_ACCOUNT_ID"],
                workspace_id=os.environ.get("ANTHROPIC_WORKSPACE_ID"),
            ),
        )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def call_gemini_for_batch(
            client,
            batch_json,
            input_language,
            model_name=MODEL_NAME):
    """
    Sends one JSON batch to Gemini and returns parsed JSON output.
    """

    response = client.models.generate_content(
        model=model_name,
        contents=build_full_prompt(batch_json, input_language),
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json"
        )
    )

    return parse_json_array(response.text)


def call_claude_for_batch(client, batch_json, input_language, model_name=None):
    """
    Sends one JSON batch to Claude and returns parsed JSON output.
    Streams the reply so long batches don't hit the SDK's request timeout.
    """

    with client.messages.stream(
        model=model_name or CLAUDE_MODEL_NAME,
        max_tokens=CLAUDE_MAX_TOKENS,
        messages=[{"role": "user", "content": build_full_prompt(batch_json, input_language)}],
        extra_body={"output_config": {"effort": CLAUDE_EFFORT}},
    ) as stream:
        message = stream.get_final_message()

    if message.stop_reason == "max_tokens":
        raise ValueError("Claude's reply was cut off (too long). Try a smaller batch size.")

    text = "".join(block.text for block in message.content if block.type == "text")
    return parse_json_array(text)


def call_model_for_batch(provider, client, batch_json, input_language):
    """
    Call the selected provider, retrying once if the call fails or the reply
    is not valid JSON.
    """

    call = call_claude_for_batch if provider == "claude" else call_gemini_for_batch
    for attempt in range(1, API_ATTEMPTS + 1):
        try:
            return call(client=client, batch_json=batch_json, input_language=input_language)
        except Exception as exc:
            if attempt == API_ATTEMPTS:
                raise RuntimeError(f"{PROVIDERS[provider]} request failed: {exc}") from exc
            print(f"{PROVIDERS[provider]} request failed ({exc}); retrying.")
            time.sleep(5)


def foreign_characters(text, input_language):
    """
    Letters in `text` that are not in the language's native script, ignoring
    the parts that are meant to stay as they are (XXX, SDH, <n>).
    """

    ranges = LANGUAGE_SCRIPTS.get(input_language, (None, []))[1]
    if not ranges:
        return ""
    text = str(text).replace("<n>", " ").replace("XXX", " ")
    if text.lstrip().startswith("SDH"):
        text = text.lstrip()[3:]
    found = []
    for char in text:
        if not unicodedata.category(char)[0] in ("L", "M"):
            continue   # digits, punctuation, spaces, joiners
        if any(low <= ord(char) <= high for low, high in ranges):
            continue
        if char not in found:
            found.append(char)
    return "".join(found)


def find_problem_rows(batch_df, rows_by_index, input_language):
    """
    Rows the model left out, or wrote partly in another script.
    Returns {index: reason}.
    """

    problems = {}
    for index in batch_df["index"]:
        row = rows_by_index.get(int(index))
        if row is None:
            problems[int(index)] = "missing from the model's reply"
            continue
        stray = foreign_characters(row.get("translit_dialogue", ""), input_language)
        if stray:
            problems[int(index)] = f"contains characters from another script: {stray}"
    return problems


def normalize_batch_result(batch_result, batch_num):
    """
    Validate model output for one batch and normalize it to a list of dicts.
    """

    if isinstance(batch_result, dict):
        batch_result = [batch_result]

    if not isinstance(batch_result, list):
        raise ValueError(
            f"Batch {batch_num} returned {type(batch_result).__name__}, expected a JSON array."
        )

    normalized_rows = []

    for row_num, row in enumerate(batch_result, start=1):
        if not isinstance(row, dict):
            raise ValueError(
                f"Batch {batch_num}, row {row_num} returned {type(row).__name__}, expected an object."
            )

        if "index" not in row or "translit_dialogue" not in row:
            raise ValueError(
                f"Batch {batch_num}, row {row_num} is missing required keys. "
                f"Found keys: {sorted(row.keys())}"
            )

        try:
            row["index"] = int(row["index"])
        except (TypeError, ValueError):
            raise ValueError(f"Batch {batch_num}, row {row_num} has an invalid index: {row['index']!r}")

        if not isinstance(row.get("uncertain"), list):
            row["uncertain"] = []

        normalized_rows.append(row)

    return normalized_rows


def emit_progress(progress_callback, current_batch, total_batches, message):
    if progress_callback is None:
        return

    progress_callback(
        {
            "current_batch": current_batch,
            "total_batches": total_batches,
            "percent": int((current_batch / total_batches) * 100) if total_batches else 100,
            "message": message,
        }
    )


def get_output_file_name(file_path, requested_name=None):
    input_path = Path(file_path)
    source_stem = Path(requested_name).stem if requested_name else input_path.stem
    safe_stem = secure_filename(source_stem) or "output"
    if safe_stem.endswith("_output"):
        return f"{safe_stem}.srt"

    return f"{safe_stem}_output.srt"

#running transliteration for each 50 row batch in an episode dialogue SRT file
#%%
def main(file_path, input_language, batch_size=BATCH_SIZE, progress_callback=None,
         provider=DEFAULT_PROVIDER):

    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")
    provider_name = PROVIDERS[provider]

    #converts srt file to dataframe, trims dataframe
    df = srt_to_dataframe(file_path)
    #trims to only index and dialogue columns
    trimmed_df = trim_df(df)

    #connects to the selected model (API key from .env)
    client = create_client(provider)

    #splits dataframe into batches of 50 rows
    batch_list = split_dataframe_into_batches(trimmed_df, batch_size=batch_size)
    total_batches = len(batch_list)

    all_results = []
    review_problems = {}    # index -> reason the line needs checking
    review_uncertain = []   # (index, word, chosen, alternatives)

    #iterates thru each batch, sends to the model
    for batch_num, batch_df in enumerate(batch_list):
        batch_message = f"Processing batch {batch_num + 1} of {total_batches} with {provider_name}"
        print(batch_message)
        emit_progress(progress_callback, batch_num, total_batches, batch_message)

        batch_result = call_model_for_batch(
            provider, client, dataframe_batch_to_json(batch_df), input_language)
        rows_by_index = {
            row["index"]: row
            for row in normalize_batch_result(batch_result=batch_result, batch_num=batch_num + 1)
        }

        # Lines that came back missing or in the wrong script are sent once more on their own.
        problems = find_problem_rows(batch_df, rows_by_index, input_language)
        if problems:
            retry_message = (f"{provider_name} batch {batch_num + 1}: {len(problems)} line(s) "
                             f"missing or in the wrong script, retrying them.")
            print(retry_message)
            emit_progress(progress_callback, batch_num, total_batches, retry_message)
            retry_df = batch_df[batch_df["index"].isin(problems)]
            try:
                retry_result = call_model_for_batch(
                    provider, client, dataframe_batch_to_json(retry_df), input_language)
                for row in normalize_batch_result(retry_result, batch_num + 1):
                    if row["index"] in problems and not foreign_characters(
                            row["translit_dialogue"], input_language):
                        rows_by_index[row["index"]] = row
            except Exception as exc:
                print(f"Retry failed: {exc}")
            problems = find_problem_rows(batch_df, rows_by_index, input_language)

        review_problems.update(problems)
        for index in batch_df["index"]:
            row = rows_by_index.get(int(index))
            if row is None:
                continue
            all_results.append({"index": row["index"], "translit_dialogue": row["translit_dialogue"]})
            for item in row.get("uncertain") or []:
                if isinstance(item, dict) and item.get("word"):
                    review_uncertain.append((row["index"], item.get("word", ""), item.get("chosen", ""),
                                             item.get("alternatives") or []))

        response_message = f"{provider_name} batch {batch_num + 1} response received."
        print(response_message)
        emit_progress(progress_callback, batch_num + 1, total_batches, response_message)

        time.sleep(1) #sleep 1 second between each batch

    #model output is a list of dictionaries
    gemini_output_df = pd.DataFrame(all_results, columns=["index", "translit_dialogue"])

    #merges model output with original dataframe (missing lines keep their romanized text)
    final_df = df.merge(gemini_output_df[["index", "translit_dialogue"]],on="index",how="left")

    emit_progress(progress_callback, total_batches, total_batches, "Merging batch results.")

    review = {"problems": review_problems, "uncertain": review_uncertain, "provider": provider_name}
    return gemini_output_df, final_df, review


def write_review_notes(review, final_df, review_path):
    """
    Plain-text list of lines to check against the audio. Returns the path, or
    None when there is nothing to check.
    """

    if not review["problems"] and not review["uncertain"]:
        return None

    dialogue = dict(zip(final_df["index"], final_df["dialogue"]))
    lines = [f"Lines to check ({review['provider']}).", ""]

    if review["problems"]:
        lines.append("NEEDS FIXING: the model left these lines out or used the wrong script.")
        lines.append("Lines it left out are kept in Roman script in the SRT.")
        for index in sorted(review["problems"]):
            lines.append(f"  #{index}: {review['problems'][index]}")
            lines.append(f"      original: {str(dialogue.get(index, '')).replace('<n>', ' / ')}")
        lines.append("")

    if review["uncertain"]:
        lines.append("UNSURE: words that could be read more than one way. Check them against the audio.")
        for index, word, chosen, alternatives in review["uncertain"]:
            other = ", ".join(str(a) for a in alternatives)
            lines.append(f"  #{index}: {word} -> {chosen}" + (f"  (or: {other})" if other else ""))

    Path(review_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(review_path)


def process_srt_file(file_path, input_language,
            batch_size=BATCH_SIZE, output_file_name=None, output_dir="output", progress_callback=None,
            provider=DEFAULT_PROVIDER):
    """
    Run transliteration for an SRT file and write the processed SRT to disk.
    Returns (output_path, review_path); review_path is None when nothing needs checking.
    """

    _, final_df, review = main(
        file_path=file_path,
        input_language=input_language,
        batch_size=batch_size,
        progress_callback=progress_callback,
        provider=provider)

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    output_filename = get_output_file_name(
        file_path=file_path,
        requested_name=output_file_name)
    
    output_path = output_dir_path / output_filename

    dataframe_to_srt(final_df, output_path)

    review_path = write_review_notes(
        review, final_df, output_dir_path / f"{Path(output_filename).stem}_review.txt")
    if review_path:
        emit_progress(progress_callback, 1, 1,
                      f"{len(review['problems'])} line(s) need fixing, {len(review['uncertain'])} "
                      f"word(s) unsure: see {review_path.name}")
    emit_progress(progress_callback, 1, 1, f"Output ready: {output_filename}")

    return output_path, review_path

# %% converting final df back to srt file

def dataframe_to_srt(final_df, output_path):
    srt_blocks = []

    for _, row in final_df.iterrows():

        subtitle_index = int(row["index"])
        start_time = row["start_time"]
        end_time = row["end_time"]

        if pd.notna(row["translit_dialogue"]):
            subtitle_text = row["translit_dialogue"]
        else:
            subtitle_text = row["dialogue"]

        subtitle_text = subtitle_text.replace("<n>", "\n")

        block = f"{subtitle_index}\n{start_time} --> {end_time}\n{subtitle_text}"
        srt_blocks.append(block)

    srt_content = "\n\n".join(srt_blocks)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(srt_content)

    print(f"SRT file saved to: {output_path}")

# %%
