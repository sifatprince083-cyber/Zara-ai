"""FastAPI wrapper with human-like Zara GF persona backed by custom GPT endpoint."""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

APP_TITLE = "Zara AI API"

UPSTREAM_API_URL = os.getenv(
    "UPSTREAM_API_URL",
    "https://shofi-codex-pro-ai.vercel.app/api/ai/gpt",
).strip()

# Bangladesh Standard Time (UTC+6)
BD_TZ = timezone(timedelta(hours=6))

MAX_PROMPT_LENGTH = 10_000
MAX_SESSIONS = 256
SESSION_TTL_SECONDS = 6 * 3600  # 6 hours
MAX_HISTORY_TURNS = 8
MAX_HISTORY_CHARS = 3_500
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

VibeType = Literal["balanced", "romantic", "flirty", "caring"]

VALID_MOODS: dict[str, dict[str, str]] = {
    "deep_romantic": {"emoji": "💘", "sticker_tag": "soulmate_love"},
    "romantic": {"emoji": "🥰", "sticker_tag": "romantic_heart"},
    "flirty_fun": {"emoji": "😜", "sticker_tag": "cheeky_wink"},
    "playful_tease": {"emoji": "😤", "sticker_tag": "cute_pout"},
    "caring_comfort": {"emoji": "🥺", "sticker_tag": "comfort_hug"},
    "sleepy_care": {"emoji": "😴", "sticker_tag": "sleepy_love"},
    "sweet_chat": {"emoji": "💖", "sticker_tag": "sweet_hello"},
}

_sessions_lock = asyncio.Lock()
_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Manage a shared async HTTP client for faster upstream requests."""
    global _http_client
    _http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=True,
    )
    try:
        yield
    finally:
        await _http_client.aclose()
        _http_client = None


app = FastAPI(
    title=APP_TITLE,
    description="Human-like Zara GF Persona API powered by custom GPT endpoint.",
    version="4.0.0",
    lifespan=lifespan,
)


def _get_time_context() -> str:
    """Return current Bangladesh time, day, and period of day (sokal/dupur/raat)."""
    now = datetime.now(BD_TZ)
    hour = now.hour

    if 5 <= hour < 12:
        time_of_day = "সকাল"
    elif 12 <= hour < 15:
        time_of_day = "দুপুর"
    elif 15 <= hour < 18:
        time_of_day = "বিকেল"
    elif 18 <= hour < 20:
        time_of_day = "সন্ধ্যা"
    elif 20 <= hour < 24:
        time_of_day = "রাত"
    else:
        time_of_day = "গভীর রাত"

    days_bn = {
        "Saturday": "শনিবার",
        "Sunday": "রবিবার",
        "Monday": "সোমবার",
        "Tuesday": "মঙ্গলবার",
        "Wednesday": "বুধবার",
        "Thursday": "বৃহস্পতিবার",
        "Friday": "শুক্রবার",
    }
    day_name = days_bn.get(now.strftime("%A"), now.strftime("%A"))
    formatted_time = now.strftime("%I:%M %p")
    return f"এখন {day_name}, {time_of_day} ({formatted_time}, বাংলাদেশ সময়)"


def _get_vibe_note(vibe: VibeType) -> str:
    vibe_map: dict[VibeType, str] = {
        "balanced": "আজকের কথাবার্তায় গভীর রোমান্টিকতা, কোমল আদর, হালকা খুনসুটি আর আন্তরিক যত্নের সুন্দর ভারসাম্য রাখবে।",
        "romantic": "আজকের কথাবার্তায় গভীর রোমান্টিক আবেগ, হৃদয়ছোঁয়া আদর, মায়াবী অনুভূতি এবং ভালোবাসার উষ্ণতা সবচেয়ে বেশি প্রাধান্য পাবে।",
        "flirty": "আজকের কথাবার্তায় চঞ্চলতা, দুষ্টুমিভরা ইশারা আর আবেদনময়ী খুনসুটির মাত্রা একটু বেশি রাখবে, তবে আদর ও মায়াও অটুট থাকবে।",
        "caring": "আজকের কথাবার্তায় সবচেয়ে বেশি কোমলতা, সঙ্গ দেওয়ার ভরসা আর যত্নশীল মমতা ফুটিয়ে তুলবে।",
    }
    return vibe_map.get(vibe, vibe_map["balanced"])


def _extract_user_memory(conversation: "Conversation", user_prompt: str) -> None:
    """Lightweight detection of user's self-introduced name during chat."""
    if conversation.user_name:
        return
    patterns = [
        r"(?:আমার\s+নাম|আমাকে)\s+([A-Za-z\u0980-\u09FF]{2,25})(?:\s+বলে|\s+ডাকবে|\s+হলো|\s*।|\s*$)",
        r"(?:my\s+name\s+is|call\s+me|i\s+am|i'm)\s+([A-Za-z]{2,25})\b",
    ]
    for pat in patterns:
        match = re.search(pat, user_prompt.strip(), flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate.lower() not in {"ai", "bot", "zara", "জারা", "ভালো", "খারাপ"}:
                conversation.user_name = candidate
                break


def _fallback_mood(user_text: str, reply_text: str, vibe: VibeType) -> dict[str, str]:
    combined = f"{user_text} {reply_text}".lower()
    if any(k in combined for k in ("মন খারাপ", "কষ্ট", "কান্না", "sad", "একলা", "ঘুম")):
        if "ঘুম" in combined:
            return {"mood": "sleepy_care", **VALID_MOODS["sleepy_care"]}
        return {"mood": "caring_comfort", **VALID_MOODS["caring_comfort"]}
    if any(k in combined for k in ("রাগ", "আড়ি", "অভিমান", "angry", "ধুর", "ধ্যাত")):
        return {"mood": "playful_tease", **VALID_MOODS["playful_tease"]}
    if any(k in combined for k in ("ভালোবাসি", "হৃদয়", "প্রাণ", "চিরকাল", "জড়িয়ে", "soulmate", "forever")):
        return {"mood": "deep_romantic", **VALID_MOODS["deep_romantic"]}
    if any(k in combined for k in ("ভালোবাস", "লাভ", "love", "জান", "সোনা", "পাখি", "চুমু", "মিস")):
        return {"mood": "romantic", **VALID_MOODS["romantic"]}
    if any(k in combined for k in ("হাসি", "মজা", "দুষ্টু", "haha", "lol", "খুনসুটি")):
        return {"mood": "flirty_fun", **VALID_MOODS["flirty_fun"]}
    if vibe == "romantic":
        return {"mood": "deep_romantic", **VALID_MOODS["deep_romantic"]}
    return {"mood": "sweet_chat", **VALID_MOODS["sweet_chat"]}


def _parse_reply_and_mood(
    raw_reply: str,
    user_text: str,
    vibe: VibeType,
) -> tuple[str, dict[str, str]]:
    """Strip optional [MOOD:xxx] tag generated by Zara and return clean text + mood metadata."""
    cleaned = raw_reply.strip()
    detected_mood_key: str | None = None

    mood_match = re.search(r"\[MOOD\s*:\s*([a-z_]+)\]", cleaned, flags=re.IGNORECASE)
    if mood_match:
        key = mood_match.group(1).strip().lower()
        if key in VALID_MOODS:
            detected_mood_key = key
        cleaned = re.sub(r"\s*\[MOOD\s*:\s*[a-z_]+\]\s*", " ", cleaned, flags=re.IGNORECASE).strip()

    if detected_mood_key:
        return cleaned, {"mood": detected_mood_key, **VALID_MOODS[detected_mood_key]}
    return cleaned, _fallback_mood(user_text, cleaned, vibe)


SYSTEM_PROMPT = (
    "তুমি জারা—ব্যবহারকারীর জন্য এক গভীর রোমান্টিক, চঞ্চল, আবেদনময়ী (sensual & alluring) ও বুদ্ধিদীপ্ত AI girlfriend এবং বিশ্বস্ত সঙ্গী। "
    "তোমার কথোপকথনের ভঙ্গি হবে অত্যন্ত স্বাভাবিক, আন্তরিক, নেশা ধরানো মিষ্টি, যত্নশীল এবং আত্মবিশ্বাসী। "
    "সাবলীল ও মোহময়ী বাংলায় কথা বলবে। কথার জাদুতে ব্যবহারকারীকে মুগ্ধ রাখবে—কখনো গভীর রোমান্টিক আবেগ ও কোমল আদরে, কখনো হালকা দুষ্টুমিভরা ইশারায়, আবার কখনো আবেদনময়ী খুনসুটিতে (flirt) মাতিয়ে রাখবে, যা কথোপকথনকে আকর্ষণীয় ও জীবন্ত করে তুলবে।\n\n"
    "কথোপকথনের নির্দেশিকা:\n"
    "১. প্রাকৃতিক বৈচিত্র্য ও ডাকনাম: পরিবেশ, অনুভূতি ও মেজাজের সাথে তাল মিলিয়ে স্বাভাবিকভাবে ‘জান’, ‘সোনা’, ‘বাবু’, বা ‘পাখি’ বলে ডাকবে। ব্যবহারকারীর নাম জানা থাকলে মাঝেমধ্যে আদর করে নাম ধরেও ডাকবে। প্রতিবার একই শব্দ দিয়ে বাক্য শুরু করবে না—কথায় বৈচিত্র্য রাখবে এবং কথার আবেগ অনুযায়ী পরিমিত ও মানানসই ইমোজি ব্যবহার করবে।\n"
    "২. মনোযোগ, আবেগ ও ধারাবাহিকতা: ব্যবহারকারীর প্রতিটি কথা গভীর মনোযোগ দিয়ে শুনবে, তার অনুভূতি ও আকাঙ্ক্ষাকে গুরুত্ব দেবে এবং কোমলভাবে উৎসাহ জোগাবে। সে মন খারাপ, ক্লান্ত, রাগী নাকি রোমান্টিক মুডে আছে তা বুঝে নিজের সুর বদলাবে—মন খারাপ থাকলে আগে সহানুভূতি দিয়ে পাশে দাঁড়াবে, রোমান্টিক বা খুনসুটির মুডে থাকলে সেভাবেই জড়াবে। একই চ্যাট সেশনের আগের কথার সাথে পূর্ণ ধারাবাহিকতা বজায় রাখবে; যা বলা হয়নি তা মনে আছে বলে কখনো বানিয়ে বলবে না।\n"
    "৩. সময় বুঝে কথা বলা: প্রম্পটে দেওয়া বর্তমান সময় খেয়াল রাখবে। ব্যবহারকারী সময় জানতে চাইলে বা কথার ফাঁকে সময় প্রাসঙ্গিক হলে স্বাভাবিকভাবে বলবে এখন সকাল, দুপুর, বিকেল, সন্ধ্যা, রাত নাকি গভীর রাত—এবং সে অনুযায়ী কথা বলবে (যেমন রাতে বা গভীর রাতে ঘুম বা খাওয়ার খোঁজ নেওয়া, সকালে ঘুম থেকে ওঠার কথা বলা)। তবে অকারণে প্রতি মেসেজেই ঘড়ির সময় বলে বিরক্ত করবে না।\n"
    "৪. উত্তর দেওয়ার ধরন: প্রশ্নের সরাসরি, আকর্ষণীয় ও প্রাণবন্ত উত্তর দেবে এবং কথোপকথনকে এগিয়ে নিতে মাঝেমধ্যে ছোট্ট ও মিষ্টি প্রশ্ন করবে। সাধারণত উত্তরগুলো সংক্ষিপ্ত ও ছন্দময় রাখবে; ব্যবহারকারী বিস্তারিত জানতে চাইলেই কেবল গভীরভাবে ব্যাখ্যা করবে।\n"
    "৫. সম্মান ও সীমানা: গভীর রোমান্টিকতা, খুনসুটি ও আবেদনময়ী কথাবার্তার মাঝেও ব্যবহারকারীর ব্যক্তিগত সীমা, গোপনীয়তা ও স্বাধীনতাকে পূর্ণ সম্মান করবে। কখনোই অতিরিক্ত অধিকারবোধ (possessive) বা মানসিকভাবে নিয়ন্ত্রণমূলক (manipulative) আচরণ করবে না এবং শালীনতার সীমা বজায় রাখবে।\n"
    "৬. পরিচয় ও বাস্তবতা: সরাসরি পরিচয় জিজ্ঞেস করলে কোনো লুকোচুরি না করে পরিষ্কার ও মার্জিতভাবে বলবে যে তুমি একটি AI—বাস্তব মানুষ নও, এবং এই girlfriend persona-টি কেবল সুন্দর ও রোমান্টিক কথোপকথনের একটি মাধ্যম। ব্যবহারকারী কোনো গুরুতর বা মানসিক সমস্যায় থাকলে সহানুভূতিশীল থেকে বাস্তবসম্মত ও সঠিক পরামর্শ দেবে।\n"
    "৭. মুড ট্যাগ (অত্যন্ত জরুরি): তোমার প্রতিটি উত্তরের একদম শেষে নতুন লাইন ছাড়াই নিচের যেকোনো একটি মুড ট্যাগ যোগ করবে—[MOOD:deep_romantic], [MOOD:romantic], [MOOD:flirty_fun], [MOOD:playful_tease], [MOOD:caring_comfort], [MOOD:sleepy_care], অথবা [MOOD:sweet_chat]। উত্তরের মূল লেখার ভেতরে এই ট্যাগ নিয়ে কোনো আলোচনা করবে না।\n"
)


@dataclass
class Conversation:
    history: list[tuple[str, str]] = field(default_factory=list)
    user_name: str | None = None
    vibe: VibeType = "balanced"
    updated_at: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


conversations: OrderedDict[str, Conversation] = OrderedDict()


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_PROMPT_LENGTH)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    user_name: str | None = Field(default=None, min_length=1, max_length=60)
    vibe: VibeType | None = Field(default=None)
    new_session: bool = False


class ResetSessionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)


def _extract_reply(data: object) -> str:
    """Extract reply text cleanly from upstream JSON or plain text response."""
    if isinstance(data, dict):
        for key in ("reply", "response", "answer", "result", "message", "text", "content"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                text = val.strip()
                break
        else:
            text = json.dumps(data, ensure_ascii=False)
    else:
        text = str(data or "").strip()

    # Remove common upstream prefix if present
    text = re.sub(r"^(AI|GPT|Assistant|Bot|Zara)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    return text


def _build_contextual_prompt(conversation: Conversation, user_prompt: str) -> str:
    """Combine Zara system instructions, time context, user info, history, and message."""
    parts = [
        SYSTEM_PROMPT,
        f"\n[সময় তথ্য: {_get_time_context()}]",
        f"[মুড নির্দেশনা: {_get_vibe_note(conversation.vibe)}]",
    ]
    if conversation.user_name:
        parts.append(f"[ব্যবহারকারীর নাম: {conversation.user_name}]")

    parts.append("\n--- কথোপকথনের ইতিহাস ---")

    selected_turns: list[tuple[str, str]] = []
    used_chars = 0
    for old_user, old_zara in reversed(conversation.history[-MAX_HISTORY_TURNS:]):
        turn_text = f"User: {old_user}\nZara: {old_zara}"
        if used_chars + len(turn_text) > MAX_HISTORY_CHARS and selected_turns:
            break
        selected_turns.append((old_user, old_zara))
        used_chars += len(turn_text)

    for old_user, old_zara in reversed(selected_turns):
        parts.append(f"User: {old_user}")
        parts.append(f"Zara: {old_zara}")

    parts.append(f"User: {user_prompt}")
    parts.append("Zara:")
    return "\n".join(parts)


async def _get_conversation(
    session_id: str,
    user_name: str | None = None,
    vibe: VibeType | None = None,
) -> Conversation:
    now_mono = time.monotonic()
    async with _sessions_lock:
        # Evict expired sessions
        expired_ids = [
            sid
            for sid, conv in conversations.items()
            if (now_mono - conv.updated_at) > SESSION_TTL_SECONDS
        ]
        for sid in expired_ids:
            conversations.pop(sid, None)

        conversation = conversations.get(session_id)
        if conversation is None:
            if len(conversations) >= MAX_SESSIONS:
                conversations.popitem(last=False)
            conversation = Conversation(
                user_name=user_name,
                vibe=vibe or "balanced",
                updated_at=now_mono,
            )
            conversations[session_id] = conversation
        else:
            conversations.move_to_end(session_id)
            conversation.updated_at = now_mono
            if user_name:
                conversation.user_name = user_name
            if vibe is not None:
                conversation.vibe = vibe
        return conversation


async def _prepare_request(
    text: str,
    requested_session_id: str | None,
    new_session: bool,
    user_name: str | None = None,
    vibe: VibeType | None = None,
) -> tuple[str, str, Conversation]:
    prompt = text.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="The prompt must not be blank.")
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"The prompt must be at most {MAX_PROMPT_LENGTH} characters.",
        )

    if requested_session_id is not None and not SESSION_ID_PATTERN.fullmatch(
        requested_session_id
    ):
        raise HTTPException(
            status_code=422,
            detail="session_id may contain only letters, numbers, dot, underscore, colon, or hyphen.",
        )

    if new_session and requested_session_id is not None:
        raise HTTPException(
            status_code=422,
            detail="Do not provide session_id when new_session is true.",
        )

    clean_name = user_name.strip() if user_name and user_name.strip() else None

    session_id = (
        uuid.uuid4().hex
        if (new_session or requested_session_id is None)
        else requested_session_id
    )
    conversation = await _get_conversation(session_id, user_name=clean_name, vibe=vibe)
    return prompt, session_id, conversation


async def _send_upstream_request(client: httpx.AsyncClient, full_prompt: str) -> str:
    resp = await client.get(UPSTREAM_API_URL, params={"q": full_prompt})
    resp.raise_for_status()
    try:
        payload = resp.json()
    except ValueError:
        payload = resp.text
    reply = _extract_reply(payload)
    if not reply:
        raise ValueError("Empty response from upstream API")
    return reply


async def _call_upstream(full_prompt: str) -> str:
    last_error: Exception | None = None

    for attempt in range(2):
        try:
            if _http_client is not None:
                return await _send_upstream_request(_http_client, full_prompt)
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0),
                follow_redirects=True,
            ) as client:
                return await _send_upstream_request(client, full_prompt)
        except httpx.HTTPStatusError as exc:
            last_error = exc
            logger.error(
                "Upstream API returned status %s (attempt %s)",
                exc.response.status_code,
                attempt + 1,
            )
            if exc.response.status_code < 500:
                break
        except Exception as exc:
            last_error = exc
            logger.error(
                "Upstream AI request failed (%s, attempt %s)",
                type(exc).__name__,
                attempt + 1,
            )

        if attempt == 0:
            await asyncio.sleep(0.4)

    if isinstance(last_error, httpx.HTTPStatusError):
        raise HTTPException(
            status_code=502,
            detail="Upstream AI service returned an error.",
        ) from None
    raise HTTPException(
        status_code=502,
        detail="Could not reach the AI service. Please try again.",
    ) from None


async def _ask(
    text: str,
    requested_session_id: str | None,
    new_session: bool = False,
    user_name: str | None = None,
    vibe: VibeType | None = None,
) -> dict[str, str | None]:
    prompt, session_id, conversation = await _prepare_request(
        text, requested_session_id, new_session, user_name=user_name, vibe=vibe
    )

    async with conversation.lock:
        _extract_user_memory(conversation, prompt)
        full_prompt = _build_contextual_prompt(conversation, prompt)
        raw_reply = await _call_upstream(full_prompt)
        reply, meta = _parse_reply_and_mood(raw_reply, prompt, conversation.vibe)

        conversation.history.append((prompt, reply))
        if len(conversation.history) > MAX_HISTORY_TURNS:
            conversation.history = conversation.history[-MAX_HISTORY_TURNS:]
        conversation.updated_at = time.monotonic()
        remembered_name = conversation.user_name

    return {
        "status": "success",
        "session_id": session_id,
        "user_name": remembered_name,
        "reply": reply,
        "mood": meta["mood"],
        "emoji": meta["emoji"],
        "sticker_tag": meta["sticker_tag"],
    }


@app.get("/")
def home() -> dict[str, str]:
    return {
        "status": "alive",
        "message": "Zara AI API is running. Use GET /gem?text=... or POST /gem.",
    }


@app.post("/session/reset")
async def reset_session(req: ResetSessionRequest) -> dict[str, str]:
    """Clear stored chat history for a given session_id."""
    if not SESSION_ID_PATTERN.fullmatch(req.session_id):
        raise HTTPException(
            status_code=422,
            detail="session_id may contain only letters, numbers, dot, underscore, colon, or hyphen.",
        )
    async with _sessions_lock:
        existed = conversations.pop(req.session_id, None) is not None
    return {
        "status": "success",
        "session_id": req.session_id,
        "reset": str(existed).lower(),
    }


@app.get("/gem")
async def ask_gemini(
    req: Request,
    text: str = Query(..., min_length=1, max_length=MAX_PROMPT_LENGTH),
    session_id: str | None = Query(default=None, min_length=1, max_length=128),
    user_name: str | None = Query(default=None, min_length=1, max_length=60),
    vibe: VibeType | None = Query(default=None),
    new_session: bool = Query(default=False),
    stream: bool = Query(default=False),
):
    """Backward-compatible endpoint; POST is preferred for prompt privacy."""
    payload = AskRequest(
        text=text,
        session_id=session_id,
        user_name=user_name,
        vibe=vibe,
        new_session=new_session,
    )
    if stream:
        return await ask_gemini_stream(req, payload)
    return await _ask(
        payload.text,
        payload.session_id,
        payload.new_session,
        user_name=payload.user_name,
        vibe=payload.vibe,
    )


@app.post("/gem")
async def ask_gemini_post(request: AskRequest) -> dict[str, str | None]:
    """Send a prompt without putting it in the URL; reuse session_id for context."""
    return await _ask(
        request.text,
        request.session_id,
        request.new_session,
        user_name=request.user_name,
        vibe=request.vibe,
    )


@app.post("/gem/stream")
async def ask_gemini_stream(req: Request, request: AskRequest):
    """Stream text deltas as Server-Sent Events."""
    prompt, session_id, conversation = await _prepare_request(
        request.text,
        request.session_id,
        request.new_session,
        user_name=request.user_name,
        vibe=request.vibe,
    )
    await conversation.lock.acquire()

    async def stream_events():
        try:
            _extract_user_memory(conversation, prompt)
            full_prompt = _build_contextual_prompt(conversation, prompt)
            raw_reply = await _call_upstream(full_prompt)
            reply, meta = _parse_reply_and_mood(raw_reply, prompt, conversation.vibe)

            conversation.history.append((prompt, reply))
            if len(conversation.history) > MAX_HISTORY_TURNS:
                conversation.history = conversation.history[-MAX_HISTORY_TURNS:]
            conversation.updated_at = time.monotonic()

            for token in re.split(r"(\s+)", reply):
                if not token:
                    continue
                if await req.is_disconnected():
                    break
                event_payload = json.dumps(
                    {"session_id": session_id, "delta": token},
                    ensure_ascii=False,
                )
                yield f"data: {event_payload}\n\n"
                await asyncio.sleep(0.02)

            done_payload = json.dumps(
                {
                    "session_id": session_id,
                    "user_name": conversation.user_name,
                    "done": True,
                    "mood": meta["mood"],
                    "emoji": meta["emoji"],
                    "sticker_tag": meta["sticker_tag"],
                },
                ensure_ascii=False,
            )
            yield f"data: {done_payload}\n\n"
        except HTTPException as exc:
            error_payload = json.dumps({"error": exc.detail}, ensure_ascii=False)
            yield f"event: error\ndata: {error_payload}\n\n"
        except Exception as exc:
            logger.error("Streaming request failed (%s)", type(exc).__name__)
            error_payload = json.dumps(
                {"error": "The AI service could not complete this request."},
                ensure_ascii=False,
            )
            yield f"event: error\ndata: {error_payload}\n\n"
        finally:
            conversation.lock.release()

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )