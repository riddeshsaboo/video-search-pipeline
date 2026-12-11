"""
Ollama / Llama 3 Intent Extraction Service  (robust version)
-------------------------------------------------------------
Turns a free-form natural-language query into a structured JSON intent.

Pipeline
    1. A deterministic, typo-tolerant, order-independent rule-based parser
       always runs first (fast, predictable, works offline).
    2. If Ollama is reachable, the LLM is asked too. Its output is then
       VALIDATED and NORMALISED (colours, times, camera ids ...) and any value
       that is not grounded in the user's text (hallucination) is dropped.
    3. Both results are merged: the rule-based result wins on conflicts, the
       LLM fills in whatever the rules could not understand.

Public API (unchanged):
    extract_intent(query)       -> (intent: dict, used_fallback: bool)
    mock_extract_intent(query)  -> dict
    get_active_model()          -> str | None
"""

import json
import logging
import re
import time
from difflib import get_close_matches

import requests

log = logging.getLogger(__name__)

# ── Ollama configuration ─────────────────────────────────────────

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TIMEOUT = (3, 25)        # (connect, read) seconds – 5s total was far too short for a cold model
OLLAMA_RETRIES = 2              # retry once if the model returns unusable output
MODEL_CACHE_TTL = 30            # seconds to cache the installed-model lookup
DEFAULT_MODELS = ["llama3.2:1b", "llama3.2", "llama3", "llama3.2:latest", "llama3:latest", "tinyllama"]

SYSTEM_PROMPT = """You are a video search intent extraction system.

Convert the user's query into ONE JSON object. The query may contain spelling
mistakes, slang, missing words or unusual word order - interpret it sensibly.

Allowed fields (omit any field that is not mentioned - never guess, never invent):
- object_type: "person" or "vehicle"
- shirt: colour of the upper-body clothing (shirt, t-shirt, top, jacket, hoodie ...)
- pants: colour of the lower-body clothing (pants, jeans, trousers, shorts ...)
- vehicle_type: "car", "truck", "motorcycle", "bus", "van" ...
- vehicle_color: colour of the vehicle
- camera_id: "CAM_" + two digits, e.g. camera 3 -> "CAM_03"
- camera_name: location name such as "Front Gate", "Room", "Parking Lot", "Corridor", "Back Door"
- time_after: 24-hour "HH:MM"  (words like after, since, from, later than)
- time_before: 24-hour "HH:MM" (words like before, until, till, by, earlier than)

Rules:
- Return ONLY valid JSON. No explanations, no markdown.
- Use only values that appear in the query. Do NOT copy values from the examples below.
- Fix obvious typos (e.g. "shrit" = shirt, "aftr" = after).
- "between X and Y" -> time_after = X, time_before = Y.

Examples:

User: Show the person wearing a red shirt after 10 PM.
Output: {"object_type": "person", "shirt": "red", "time_after": "22:00"}

User: Find vehicles in camera 2 before 9 PM.
Output: {"object_type": "vehicle", "camera_id": "CAM_02", "time_before": "21:00"}

User: guy near front gate red shrit aftr ten pm
Output: {"object_type": "person", "camera_name": "Front Gate", "shirt": "red", "time_after": "22:00"}

User: black truck cam 3 before 6 in the morning
Output: {"object_type": "vehicle", "vehicle_type": "truck", "vehicle_color": "black", "camera_id": "CAM_03", "time_before": "06:00"}

User: someone in blue jeans and green top between 8 and 9:30 pm
Output: {"object_type": "person", "shirt": "green", "pants": "blue", "time_after": "20:00", "time_before": "21:30"}

User: Find person in the room.
Output: {"object_type": "person", "camera_name": "Room"}
"""

# ── Vocabulary (edit these to extend the parser) ─────────────────

COLOR_ALIASES = {
    "red": "red", "maroon": "red", "crimson": "red", "scarlet": "red",
    "blue": "blue", "navy": "blue", "cyan": "blue",
    "green": "green", "olive": "green",
    "yellow": "yellow", "gold": "yellow", "golden": "yellow",
    "white": "white",
    "black": "black",
    "gray": "gray", "grey": "gray", "charcoal": "gray",
    "orange": "orange",
    "purple": "purple", "violet": "purple",
    "pink": "pink",
    "brown": "brown", "beige": "brown", "khaki": "brown",
    "silver": "silver",
    # common short misspellings / abbreviations (too short for fuzzy matching)
    "blu": "blue", "blk": "black", "blck": "black", "grn": "green", "gry": "gray",
}

UPPER_GARMENTS = {
    "shirt", "shirts", "tshirt", "tshirts", "tee", "top", "tops", "jacket", "hoodie",
    "sweater", "sweatshirt", "kurta", "coat", "blouse", "polo", "jumper", "pullover",
}
LOWER_GARMENTS = {
    "pants", "pant", "trousers", "trouser", "jeans", "shorts", "leggings", "slacks",
    "jogger", "joggers", "bottoms",
}

# word -> canonical vehicle_type (None = generic "vehicle")
VEHICLE_TYPES = {
    "vehicle": None, "vehicles": None,
    "car": "car", "cars": "car", "sedan": "car", "jeep": "car", "taxi": "car", "cab": "car",
    "suv": "suv",
    "truck": "truck", "trucks": "truck", "lorry": "truck", "pickup": "truck",
    "van": "van", "vans": "van",
    "bus": "bus", "buses": "bus",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle",
    "bike": "motorcycle", "bikes": "motorcycle",
    "bicycle": "bicycle", "cycle": "bicycle",
}

PERSON_WORDS = {
    "person", "persons", "people", "man", "men", "woman", "women", "someone", "somebody",
    "guy", "guys", "boy", "girl", "lady", "gentleman", "male", "female", "pedestrian",
    "individual", "human", "kid", "child", "worker", "employee", "visitor", "intruder",
    "stranger",
}

WEAR_WORDS = {"wearing", "dressed", "wears", "wore"}

# phrase -> camera_name.  Order matters: most specific first.
LOCATIONS = [
    ("front gate", "Front Gate"), ("main gate", "Front Gate"), ("gate", "Front Gate"),
    ("parking lot", "Parking Lot"), ("car park", "Parking Lot"), ("parking", "Parking Lot"),
    ("back door", "Back Door"), ("rear door", "Back Door"),
    ("corridor", "Corridor"), ("hallway", "Corridor"),
    ("room", "Room"),
]
_LOCATION_PATTERNS = [(re.compile(r"\b" + re.escape(p) + r"s?\b"), n) for p, n in LOCATIONS]

# ── Token classification ─────────────────────────────────────────

_KIND: dict[str, tuple[str, str | None]] = {}
for _w, _c in COLOR_ALIASES.items():
    _KIND[_w] = ("color", _c)
for _w in UPPER_GARMENTS:
    _KIND[_w] = ("shirt", None)
for _w in LOWER_GARMENTS:
    _KIND[_w] = ("pants", None)
for _w, _t in VEHICLE_TYPES.items():
    _KIND[_w] = ("vehicle", _t)
for _w in PERSON_WORDS:
    _KIND[_w] = ("person", None)
for _w in WEAR_WORDS:
    _KIND[_w] = ("wear", None)

# Words that may sit between a colour and the thing it describes
_PRE_FILLERS = {"a", "an", "the", "dark", "light", "bright", "deep", "pale", "plain", "solid",
                "color", "colour", "colored", "coloured"}
_POST_FILLERS = {"is", "was", "are", "in", "of", "as", "that", "a", "an", "the",
                 "color", "colour", "colored", "coloured"}

# Typo correction only targets these (long, distinctive words) so ordinary
# English words such as "from" or "front" are never "corrected" by accident.
_FUZZY_VOCAB = sorted(
    {w for w in _KIND if len(w) >= 4}
    | {"corridor", "parking", "hallway"}
)
_PROTECTED = {"front", "from", "other", "while", "where", "there", "those", "three", "track"}


def _canon(tok: str) -> str:
    """Correct a probable typo ('shrit' -> 'shirt', 'blu' stays, 'wering' -> 'wearing')."""
    if tok in _KIND or len(tok) < 4 or tok in _PROTECTED:
        return tok
    m = get_close_matches(tok, _FUZZY_VOCAB, n=1, cutoff=0.82)
    if m:
        return m[0]
    for v in _FUZZY_VOCAB:  # transposed letters: shrit/shirt, pnats/pants
        if len(v) == len(tok) and v[0] == tok[0] and sorted(v) == sorted(tok):
            return v
    return tok


# ── Number words, camera ─────────────────────────────────────────

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_NUM_RE = "|".join(_NUM_WORDS)

_CAM_RE = re.compile(
    r"(?<![a-z])(?:camera|cam|cctv)(?![a-z])[\s_#:\-]*"
    r"(?:(?:number|num|no|id)\b\.?[\s_#:\-]*)?"
    rf"(\d{{1,3}}|{_NUM_RE})\b"
)


def _extract_camera(text: str) -> tuple[str | None, str]:
    m = _CAM_RE.search(text)
    cam = None
    if m:
        g = m.group(1)
        cam = f"CAM_{(int(g) if g.isdigit() else _NUM_WORDS[g]):02d}"
    return cam, _CAM_RE.sub(" ", text)


# ── Time parsing ─────────────────────────────────────────────────

_AFTER_KW = {"after", "since", "from", "past", "later", "beyond", "post", "starting",
             "following", "between"}
_BEFORE_KW = {"before", "until", "till", "by", "prior", "earlier", "upto", "preceding"}
_TIME_KW = _AFTER_KW | _BEFORE_KW | {"at", "around", "about", "approximately"}
_KW_ALIASES = {"b4": "before", "bfr": "before", "til": "till", "untill": "until",
               "aft": "after", "aftr": "after", "afer": "after"}
_ALL_KW = sorted(_AFTER_KW | _BEFORE_KW)

_TIME_CAND_RE = re.compile(
    r"(?<![\w:.])(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?\s?m\b\.?|p\.?\s?m\b\.?|o'?\s?clock\b)?(?!\w)",
    re.IGNORECASE,
)
_RANGE_CONNECTOR_RE = re.compile(r"^\s*(?:and|to|till|until|through|[-–—])\s*$", re.IGNORECASE)

_DAYPARTS = [
    (re.compile(r"\bmorning\b"), ("05:00", "12:00")),
    (re.compile(r"\bafternoon\b"), ("12:00", "17:00")),
    (re.compile(r"\bevening\b"), ("17:00", "21:00")),
    (re.compile(r"\b(?:tonight|night)\b"), ("21:00", None)),
]


def _kw_norm(w: str) -> str:
    if w in _KW_ALIASES:
        return _KW_ALIASES[w]
    if w in _ALL_KW or len(w) < 4:
        return w
    m = get_close_matches(w, _ALL_KW, n=1, cutoff=0.8)
    return m[0] if m else w


def _prev_words(text: str, pos: int, n: int) -> list[str]:
    return re.findall(r"[a-z][a-z0-9']*", text[:pos])[-n:]


def _digitize_number_words(text: str) -> str:
    """'ten pm' -> '10 pm', 'after eight' -> 'after 8' (only in time-like contexts)."""
    text = re.sub(
        rf"\b({_NUM_RE})\b(?=\s*(?:a\.?\s?m|p\.?\s?m|o'?\s?clock)\b)",
        lambda m: str(_NUM_WORDS[m.group(1)]), text)
    text = re.sub(
        rf"\b(after|before|at|by|since|until|till|from|between|past)\s+({_NUM_RE})\b",
        lambda m: f"{m.group(1)} {_NUM_WORDS[m.group(2)]}", text)
    return text


def _to_24h(hour: int, minute: int | None, suffix: str, flags: dict) -> str | None:
    minute = minute or 0
    if minute > 59:
        return None
    if suffix in ("am", "pm"):
        if not 1 <= hour <= 12:
            return None
        h = hour % 12 + (12 if suffix == "pm" else 0)
    else:
        if hour > 23 or (suffix == "oclock" and hour > 12):
            return None
        h = hour
        if 1 <= hour <= 12:                      # "10 at night" -> 22:00
            if flags.get("night"):
                if hour == 12:
                    h = 0
                elif hour >= 6:
                    h = hour + 12
            elif flags.get("pm_part") and hour < 12:
                h = hour + 12
    return f"{h:02d}:{minute:02d}"


def _extract_times(text: str) -> tuple[dict, str]:
    flags = {
        "night": bool(re.search(r"\b(?:night|tonight)\b", text)),
        "pm_part": bool(re.search(r"\b(?:evening|afternoon)\b", text)),
    }

    cands = []
    for m in _TIME_CAND_RE.finditer(text):
        cands.append({
            "hour": int(m.group(1)),
            "minute": int(m.group(2)) if m.group(2) else None,
            "suffix": re.sub(r"[\s.']", "", (m.group(3) or "").lower()),
            "start": m.start(), "end": m.end(), "ok": False,
        })

    # 1) explicit times (10pm, 10:30, 10 o'clock) and bare numbers after a time keyword
    for c in cands:
        if c["suffix"] or c["minute"] is not None:
            c["ok"] = True
        else:
            pw = _prev_words(text, c["start"], 1)
            if pw and _kw_norm(pw[0]) in _TIME_KW:
                c["ok"] = True

    # 2) bare numbers joined to an accepted time by a range connector ("8-10pm", "8 and 10 pm")
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(cands):
            if c["ok"]:
                continue
            for j in (i - 1, i + 1):
                if 0 <= j < len(cands) and cands[j]["ok"]:
                    a, b = (cands[j], c) if j < i else (c, cands[j])
                    if _RANGE_CONNECTOR_RE.match(text[a["end"]:b["start"]]):
                        c["ok"] = True
                        changed = True
                        break

    acc = [c for c in cands if c["ok"]]

    # 3) decide after / before for each time
    prev = None
    for c in acc:
        role = None
        if prev is not None and _RANGE_CONNECTOR_RE.match(text[prev["end"]:c["start"]]):
            role = "before" if prev["role"] == "after" else "after"
        else:
            for w in reversed(_prev_words(text, c["start"], 3)):
                w = _kw_norm(w)
                if w in _BEFORE_KW:
                    role = "before"
                    break
                if w in _AFTER_KW:
                    role = "after"
                    break
        c["role"] = role or "after"
        prev = c

    # 4) "between 8 and 10 pm" -> the 8 inherits PM
    for a, b in zip(acc, acc[1:]):
        if (not a["suffix"] and b["suffix"] in ("am", "pm") and 1 <= a["hour"] <= 12
                and _RANGE_CONNECTOR_RE.match(text[a["end"]:b["start"]])):
            sfx = b["suffix"]
            a_min = (a["hour"] % 12 + (12 if sfx == "pm" else 0)) * 60 + (a["minute"] or 0)
            b_min = (b["hour"] % 12 + (12 if sfx == "pm" else 0)) * 60 + (b["minute"] or 0)
            if a_min >= b_min:                   # "9 to 5 pm" -> 9 am ; "10 to 6 am" -> 10 pm
                sfx = "am" if sfx == "pm" else "pm"
            a["suffix"] = sfx

    out: dict = {}
    for c in acc:
        val = _to_24h(c["hour"], c["minute"], c["suffix"], flags)
        if val:
            out.setdefault("time_before" if c["role"] == "before" else "time_after", val)

    for c in reversed(acc):                       # mask so digits are not reused
        text = text[:c["start"]] + " " + text[c["end"]:]

    # 5) midnight / noon, then vague parts of the day
    if not acc:
        m = re.search(r"\b(midnight|noon|midday)\b", text)
        if m:
            role = "after"
            for w in reversed(_prev_words(text, m.start(), 3)):
                w = _kw_norm(w)
                if w in _BEFORE_KW:
                    role = "before"
                    break
                if w in _AFTER_KW:
                    break
            out["time_before" if role == "before" else "time_after"] = (
                "00:00" if m.group(1) == "midnight" else "12:00")
        else:
            best = None
            for pat, (a, b) in _DAYPARTS:
                dm = pat.search(text)
                if dm and (best is None or dm.start() < best[0]):
                    best = (dm.start(), a, b)
            if best:
                out["time_after"] = best[1]
                if best[2]:
                    out["time_before"] = best[2]
    return out, text


# ── Rule-based analysis ──────────────────────────────────────────

def _normalize_misc(q: str) -> str:
    q = re.sub(r"\bt[\s\-]?shirts?\b", "tshirt", q)
    q = re.sub(r"\btee[\s\-]?shirts?\b", "tshirt", q)
    q = re.sub(r"\bsweat\s+shirts?\b", "sweatshirt", q)
    q = re.sub(r"\btrack\s*pants\b", "pants", q)
    return q


def _find_color(toks: list, i: int, used: set) -> int | None:
    """Locate the colour that describes the noun at index i ('red shirt' or 'shirt is red')."""
    j = i - 1
    while j >= 0 and toks[j][2] in _PRE_FILLERS:
        j -= 1
    if j >= 0 and toks[j][0] == "color" and j not in used:
        return j
    j = i + 1
    while j < len(toks) and toks[j][2] in _POST_FILLERS:
        j += 1
    if j < len(toks) and toks[j][0] == "color" and j not in used:
        return j
    return None


def _analyze(query: str) -> tuple[dict, dict]:
    """Return (intent, grounding_context)."""
    original = query.lower().strip()
    q = _normalize_misc(original)

    cam_id, q = _extract_camera(q)
    q = _digitize_number_words(q)
    times, q = _extract_times(q)

    s = " ".join(_canon(t) for t in re.findall(r"[a-z]+", q))

    camera_name = None
    for pat, name in _LOCATION_PATTERNS:
        if pat.search(s):
            camera_name = name
            s = pat.sub(" ", s, count=1)
            break

    toks = []
    for w in s.split():
        kind, val = _KIND.get(w, ("other", None))
        toks.append((kind, val, w))

    has_person = any(k == "person" for k, _, _ in toks)
    has_wear = any(k == "wear" for k, _, _ in toks)
    garment_idx = [i for i, (k, _, _) in enumerate(toks) if k in ("shirt", "pants")]
    vehicle_idx = [i for i, (k, _, _) in enumerate(toks) if k == "vehicle"]

    used: set = set()
    shirt = pants = vcolor = None
    for i, (k, _, _) in enumerate(toks):
        if k not in ("shirt", "pants", "vehicle"):
            continue
        if (k == "shirt" and shirt) or (k == "pants" and pants) or (k == "vehicle" and vcolor):
            continue
        j = _find_color(toks, i, used)
        if j is None:
            continue
        used.add(j)
        if k == "shirt":
            shirt = toks[j][1]
        elif k == "pants":
            pants = toks[j][1]
        else:
            vcolor = toks[j][1]

    free = [v for idx, (k, v, _) in enumerate(toks) if k == "color" and idx not in used]

    vehicle_only = bool(vehicle_idx) and not has_person and not garment_idx
    if vehicle_only:
        if free and not vcolor:
            vcolor = free[0]                         # "black vehicle" / "vehicle ... black"
    elif not garment_idx and (has_person or has_wear) and not vehicle_idx:
        for c in free:                               # "someone in red and blue"
            if not shirt:
                shirt = c
            elif not pants:
                pants = c

    if has_person or garment_idx:
        obj = "person"
    elif vehicle_idx:
        obj = "vehicle"
    elif shirt or pants:
        obj = "person"
    else:
        obj = None

    intent: dict = {}
    if obj:
        intent["object_type"] = obj
    if obj == "person":
        if shirt:
            intent["shirt"] = shirt
        if pants:
            intent["pants"] = pants
    elif obj == "vehicle":
        vtype = next((toks[i][1] for i in vehicle_idx if toks[i][1]), None)
        if vtype:
            intent["vehicle_type"] = vtype
        if vcolor:
            intent["vehicle_color"] = vcolor
    if cam_id:
        intent["camera_id"] = cam_id
    if camera_name:
        intent["camera_name"] = camera_name
    intent.update(times)

    ctx = {
        "text": original,
        "colors": {v for k, v, _ in toks if k == "color"},
        "vehicle_types": {v for k, v, _ in toks if k == "vehicle" and v},
        "time_cue": bool(re.search(
            rf"\d|midnight|noon|midday|morning|afternoon|evening|night|o'?\s?clock|\b(?:{_NUM_RE})\b",
            original)),
        "cam_cue": bool(re.search(r"(?<![a-z])(?:camera|cam|cctv)(?![a-z])", original)),
    }
    return intent, ctx


def mock_extract_intent(query: str) -> dict:
    """Rule-based intent extraction (typo tolerant, word-order independent)."""
    if not isinstance(query, str) or not query.strip():
        return {}
    return _analyze(query)[0]


# ── LLM output validation ────────────────────────────────────────

def _first_str(v) -> str:
    if isinstance(v, (list, tuple)) and v:
        v = v[0]
    if v is None or isinstance(v, (dict, list, tuple, bool)):
        return ""
    return str(v).strip()


def _norm_color(v) -> str | None:
    w = _first_str(v).lower()
    if not w:
        return None
    w = _canon(w)
    return COLOR_ALIASES.get(w)


def _coerce_hhmm(v) -> str | None:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?\s*(a\.?m\.?|p\.?m\.?)?",
                     _first_str(v).lower())
    if not m:
        return None
    sfx = re.sub(r"[\s.]", "", m.group(3) or "")
    return _to_24h(int(m.group(1)), int(m.group(2)) if m.group(2) else None, sfx, {})


def _sanitize_llm_intent(raw: dict, ctx: dict) -> dict:
    """Normalise the LLM JSON and drop anything not supported by the query text."""
    out: dict = {}

    ot = _first_str(raw.get("object_type")).lower()
    vt_from_ot = None
    if ot in PERSON_WORDS:
        out["object_type"] = "person"
    elif ot in VEHICLE_TYPES:
        out["object_type"] = "vehicle"
        vt_from_ot = VEHICLE_TYPES[ot]

    for key in ("shirt", "pants", "vehicle_color"):
        c = _norm_color(raw.get(key))
        if c and c in ctx["colors"]:                 # grounding check
            out[key] = c

    vt = VEHICLE_TYPES.get(_canon(_first_str(raw.get("vehicle_type")).lower())) or vt_from_ot
    if vt and vt in ctx["vehicle_types"]:
        out["vehicle_type"] = vt

    if ctx["cam_cue"]:
        m = re.search(r"\d+", _first_str(raw.get("camera_id")))
        if m:
            out["camera_id"] = f"CAM_{int(m.group()):02d}"

    name = _first_str(raw.get("camera_name"))
    if name:
        low = name.lower()
        canonical = {n.lower(): n for _, n in LOCATIONS}
        words = [w for w in re.findall(r"[a-z]+", low) if len(w) > 3]
        if low in ctx["text"] or any(w in ctx["text"] for w in words):
            out["camera_name"] = canonical.get(low, name.title())

    if ctx["time_cue"]:
        for key in ("time_after", "time_before"):
            t = _coerce_hhmm(raw.get(key))
            if t:
                out[key] = t
    return out


def _merge(llm: dict, rule: dict) -> dict:
    """Rule-based values win; the LLM fills gaps. Keep person/vehicle fields consistent."""
    merged = {**llm, **rule}
    obj = merged.get("object_type")
    if obj == "person":
        for k in ("vehicle_type", "vehicle_color"):
            merged.pop(k, None)
    elif obj == "vehicle":
        for k in ("shirt", "pants"):
            merged.pop(k, None)
    return merged


# ── Ollama access ────────────────────────────────────────────────

_model_cache: tuple[float, str | None] = (0.0, None)


def get_active_model() -> str | None:
    """Return the best installed model (cached briefly to avoid a request per query)."""
    global _model_cache
    now = time.time()
    if now - _model_cache[0] < MODEL_CACHE_TTL:
        return _model_cache[1]

    model = None
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if resp.status_code == 200:
            installed = [m.get("name") for m in resp.json().get("models", []) if m.get("name")]
            for target in DEFAULT_MODELS:
                for inst in installed:
                    if inst == target or inst.startswith(target + ":"):
                        model = inst
                        break
                if model:
                    break
            if not model and installed:
                model = installed[0]
    except Exception as exc:
        log.debug("Ollama not reachable: %s", exc)

    _model_cache = (now, model)
    return model


def _ollama_extract(query: str, model: str) -> dict:
    """Call Ollama's generate endpoint and parse the JSON response."""
    payload = {
        "model": model,
        "prompt": f"User: {query}\nOutput:",
        "system": SYSTEM_PROMPT,
        "format": "json",
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.0, "num_predict": 160},
    }

    last_err: Exception | None = None
    for _ in range(OLLAMA_RETRIES):
        try:
            resp = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=OLLAMA_TIMEOUT)
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()

            try:
                intent = json.loads(raw)
            except json.JSONDecodeError:
                m = re.search(r"\{.*\}", raw, re.DOTALL)   # tolerate markdown fences / chatter
                if not m:
                    raise ValueError(f"No JSON object in Ollama response: {raw!r}")
                intent = json.loads(m.group())

            if not isinstance(intent, dict):
                raise ValueError("Ollama returned non-dict JSON")
            return intent
        except Exception as exc:
            last_err = exc
    raise last_err  # type: ignore[misc]


# ── Public entry point ───────────────────────────────────────────

def extract_intent(query: str) -> tuple[dict, bool]:
    """Extract a structured intent from any free-form query.

    Returns (intent_dict, used_fallback). `used_fallback` is True when the LLM
    was not used (unreachable / failed) and only the rule-based parser ran.
    """
    if not isinstance(query, str) or not query.strip():
        return {}, True

    rule_intent, ctx = _analyze(query)

    model = get_active_model()
    if model:
        try:
            raw = _ollama_extract(query, model)
            llm_intent = _sanitize_llm_intent(raw, ctx)
            return _merge(llm_intent, rule_intent), False
        except Exception as exc:
            log.warning("Ollama extraction failed (%s); using rule-based result", exc)

    return rule_intent, True