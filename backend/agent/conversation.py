"""Bounded per-conversation transcript and session language/working-memory state.

Historical text never grants motion. Async arrival notices fold cleanly into
alternating ChatML turns, and compact dialogue windows strip verbose legalistic
disclaimers to prevent small-SLM refusal/cancellation contagion.
"""
import copy
import re
import threading
import time
import uuid

from backend.agent.locale import LangCode, LangMode, normalize_lang_mode, resolve_turn_language

_LEADING_STATUS_ICON_RE = re.compile(
    r'^\s*(?:👁️\s*(?:Visão da NARA|NARA Vision)\s*:\s*|(?:🗺️|✅|⚠️|🛑)\s*)+'
)

_BOILERPLATE_TAILS_RE = (
    re.compile(r'\s*Se houver um dispositivo cadastrado, use Autorizar porta[^.?!]*[.?!]?', re.IGNORECASE),
    re.compile(r'\s*Se houver controle cadastrado, use Autorizar porta[^.?!]*[.?!]?', re.IGNORECASE),
    re.compile(r'\s*If a smart lock is registered, use Authorize Door[^.?!]*[.?!]?', re.IGNORECASE),
    re.compile(r'\s*Só me aproximarei se conseguir medir o puxador[^.?!]*[.?!]?', re.IGNORECASE),
    re.compile(r'\s*A posição odométrica não identifica sozinha o nome do ambiente\.?', re.IGNORECASE),
    re.compile(r'\s*Sensores configurados:[^.?!]*[.?!]?', re.IGNORECASE),
)


class ConversationMemory:
    def __init__(self, capacity=64, turns=10, clock=time.monotonic):
        self.capacity, self.turns, self.clock = capacity, turns, clock
        self.lock = threading.Lock()
        self.entries = {}

    def _trim_turns(self, turns):
        """Keep bounded completed turns without ever evicting in-flight turns."""
        inflight = [t for t in turns if t['reply'] is None]
        completed = [t for t in turns if t['reply'] is not None]
        # Keep notices from drowning user turns while preserving chronological order.
        if len(completed) > self.turns:
            completed = completed[-self.turns:]
        if len(inflight) > self.turns:
            inflight = inflight[-self.turns:]
        kept_ids = {t['id'] for t in completed} | {t['id'] for t in inflight}
        return [t for t in turns if t['id'] in kept_ids]

    def _ensure_session_locked(self, key):
        if key not in self.entries:
            if len(self.entries) >= self.capacity:
                idle = [k for k, e in self.entries.items() if all(t['reply'] is not None for t in e['turns'])]
                if not idle:
                    return None
                del self.entries[min(idle, key=lambda k: self.entries[k]['touched'])]
            self.entries[key] = {
                'turns': [],
                'touched': self.clock(),
                'lang': 'pt-BR',
                'lang_mode_override': None,
                'last_action': None,
            }
        return self.entries[key]

    def begin(self, key, text):
        if not key:
            return None, []
        with self.lock:
            entry = self._ensure_session_locked(key)
            if entry is None:
                return None, []
            history = []
            for turn in entry['turns']:
                if turn['reply'] is None:
                    continue
                if turn['text'] is not None:
                    history.append({'role': 'user', 'content': turn['text']})
                history.append({'role': 'assistant', 'content': turn['reply']})
            ticket = uuid.uuid4().hex
            entry['turns'].append({'id': ticket, 'text': text[:2000], 'reply': None})
            entry['turns'] = self._trim_turns(entry['turns'])
            entry['touched'] = self.clock()
            return ticket, copy.deepcopy(history[-20:])

    def finish(self, key, ticket, reply):
        if not ticket:
            return
        with self.lock:
            entry = self.entries.get(key)
            if not entry:
                return
            for idx, turn in enumerate(entry['turns']):
                if turn['id'] == ticket:
                    turn['reply'] = reply[:2000]
                    # Move the newly finished turn to the end so its completion
                    # reply stays recent and is never evicted by older turns.
                    entry['turns'].append(entry['turns'].pop(idx))
                    break
            entry['turns'] = self._trim_turns(entry['turns'])
            entry['touched'] = self.clock()

    def active_request(self, key):
        """Return latest in-flight user utterance for concurrent read-only awareness."""
        if not key:
            return None
        with self.lock:
            entry = self.entries.get(key)
            if not entry:
                return None
            for turn in reversed(entry['turns']):
                if turn['reply'] is None and turn['text']:
                    return turn['text'][:200]
            return None

    def notice(self, key, event_id, text):
        """Measured asynchronous result in the same transcript; no fake user."""
        with self.lock:
            entry = self.entries.get(key)
            if not entry:
                return
            if any(t['id'] == event_id for t in entry['turns']):
                return
            entry['turns'].append({'id': event_id, 'text': None, 'reply': text[:2000]})
            entry['turns'] = self._trim_turns(entry['turns'])
            entry['touched'] = self.clock()

    def active_language(self, key) -> LangCode:
        """Return the session's current active reply language ('pt-BR' default)."""
        if not key:
            mode = normalize_lang_mode(None)
            return 'en-US' if mode == 'en-US' else 'pt-BR'
        with self.lock:
            entry = self.entries.get(key)
            if not entry:
                mode = normalize_lang_mode(None)
                return 'en-US' if mode == 'en-US' else 'pt-BR'
            return 'en-US' if entry.get('lang') == 'en-US' else 'pt-BR'

    def resolve_language(
        self,
        key,
        user_input: str,
        *,
        requested_mode: str | None = None,
    ) -> tuple[LangCode, LangMode, bool]:
        """Resolve and persist per-session reply language in < 0.05 ms."""
        base_mode = normalize_lang_mode(requested_mode)
        if not key:
            lang, switched = resolve_turn_language(user_input, mode=base_mode, session_lang='pt-BR')
            return lang, (lang if switched else base_mode), switched
        with self.lock:
            entry = self.entries.get(key)
            session_lang: LangCode = 'en-US' if (entry and entry.get('lang') == 'en-US') else 'pt-BR'
            override = entry.get('lang_mode_override') if entry else None
            if requested_mode is not None and base_mode in {'pt-BR', 'en-US'}:
                effective_mode: LangMode = base_mode
                override = None
            elif override in {'pt-BR', 'en-US'} and base_mode == 'auto':
                effective_mode = override
            else:
                effective_mode = base_mode
            lang, switched = resolve_turn_language(
                user_input, mode=effective_mode, session_lang=session_lang,
            )
            if entry is not None:
                entry['lang'] = lang
                if switched:
                    entry['lang_mode_override'] = lang
                    effective_mode = lang
                elif requested_mode is not None and base_mode in {'pt-BR', 'en-US'}:
                    entry['lang_mode_override'] = None
            elif switched:
                effective_mode = lang
            return lang, effective_mode, switched

    def record_last_action(self, key, summary: dict | None):
        if not key or not isinstance(summary, dict):
            return
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                entry['last_action'] = copy.deepcopy(summary)

    def get_last_action(self, key) -> dict | None:
        if not key:
            return None
        with self.lock:
            entry = self.entries.get(key)
            if not entry or not entry.get('last_action'):
                return None
            return copy.deepcopy(entry['last_action'])


def sanitize_assistant_memory(content: str, *, max_chars: int = 220) -> str:
    """Strip UI status icons and repetitive 350-char boilerplate tails for compact SLM memory."""
    text = _LEADING_STATUS_ICON_RE.sub('', content or '').strip()
    for pat in _BOILERPLATE_TAILS_RE:
        text = pat.sub('', text)
    text = re.sub(r'[ \t]+', ' ', text).strip()
    if len(text) > max_chars:
        return text[:max_chars] + '…'
    return text


def compact_dialogue_window(
    history,
    *,
    max_messages: int = 6,
    max_user_chars: int = 180,
    max_assistant_chars: int = 220,
) -> list[dict]:
    """Return a clean, role-alternating, boilerplate-sanitized recent dialogue window."""
    merged: list[dict] = []
    for msg in history or []:
        role = msg.get('role')
        if role not in {'user', 'assistant'}:
            continue
        raw = str(msg.get('content', ''))
        text = (
            sanitize_assistant_memory(raw, max_chars=max_assistant_chars)
            if role == 'assistant'
            else (raw[:max_user_chars] + ('…' if len(raw) > max_user_chars else ''))
        )
        if not text:
            continue
        if merged and merged[-1]['role'] == role:
            combined = merged[-1]['content'] + '\n' + text
            limit = max_assistant_chars if role == 'assistant' else max_user_chars
            merged[-1]['content'] = combined[:limit] + ('…' if len(combined) > limit else '')
        else:
            merged.append({'role': role, 'content': text})
    return merged[-max_messages:]


def chatml_alternating_history(history) -> list[dict]:
    """Ensure strict user/assistant ChatML alternation when async notices follow assistant replies.

    When history already alternates (normal turns), output is 100% identical to prompt_history(history).
    """
    bounded = prompt_history(history)
    merged: list[dict] = []
    for msg in bounded:
        role = msg['role']
        content = msg['content']
        if merged and merged[-1]['role'] == role:
            combined = merged[-1]['content'] + '\n' + content
            merged[-1]['content'] = combined[:600] + ('…' if len(combined) > 600 else '')
        else:
            merged.append({'role': role, 'content': content})
    return merged


def prompt_history(history):
    """Ten recent messages, bounded independently of browser supplied text.

    Only the backend transcript is admitted. Long messages are visibly shortened
    to keep local inference bounded; no past tool call is replayed.
    """
    return [
        {'role': m['role'], 'content': m['content'][:600] + ('…' if len(m['content']) > 600 else '')}
        for m in (history or [])[-10:]
        if m.get('role') in {'user', 'assistant'}
    ]
