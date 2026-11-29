"""Вход облачной функции (Яндекс / AWS) и любого HTTP: прямой вызов {"text", "state", "llm_up"?} или HTTP-событие
(body = тот же JSON, base64 тоже). Конфиг — BITSKITTEN_NOLLM_CONF (путь к YAML), по умолчанию examples/support.yaml
пакета. Ответ: {"text", "action", "state", "slots", "signals"}. Любая ошибка разбора — 400, не падение функции."""
import base64
import json
import os
import warnings

from .bot import Bot

MAX_BODY = 64_000
_BOT = {}


def get_bot():
    path = os.environ.get("BITSKITTEN_NOLLM_CONF")
    if not path and os.environ.get("NOLLMBOT_CONF"):  # the name before bitskitten 0.7
        path = os.environ["NOLLMBOT_CONF"]
        warnings.warn("NOLLMBOT_CONF is the old name: set BITSKITTEN_NOLLM_CONF", DeprecationWarning)
    path = path or os.path.join(os.path.dirname(__file__), "examples", "support.yaml")
    if path not in _BOT:
        _BOT[path] = Bot.from_yaml(path)
    return _BOT[path]


def _parse(event):
    """(запрос, это_http). Ограничение длины — до разбора JSON (глубокая вложенность → RecursionError ловится)."""
    if isinstance(event, (bytes, str)):
        event = {"body": event if isinstance(event, str) else event.decode("utf-8", "replace")}
    if not isinstance(event, dict):
        raise ValueError("событие — не объект")
    is_http = any(k in event for k in ("body", "requestContext", "httpMethod"))
    if not is_http:
        return event, False
    body = event.get("body") or ""
    if len(body) > MAX_BODY * 2:
        raise ValueError("тело слишком большое")
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8", "replace")
    if len(body) > MAX_BODY:
        raise ValueError("тело слишком большое")
    req = json.loads(body) if body.strip() else {}
    if not isinstance(req, dict):
        raise ValueError("тело — не объект")
    return req, True


def handler(event, context=None):
    is_http = False
    try:
        req, is_http = _parse(event)
        text = req.get("text")
        if not isinstance(text, str):
            raise ValueError("нужно поле text (строка)")
        llm_up = req.get("llm_up")
        step = get_bot().turn(text, req.get("state"), llm_up if isinstance(llm_up, bool) else None)
        out, code = {"text": step.text, "action": step.action, "state": step.memory, "slots": step.slots,
                     "signals": step.signals}, 200
    except (ValueError, RecursionError, UnicodeError, json.JSONDecodeError) as e:
        out, code = {"error": str(e)[:200]}, 400
    except Exception as e:  # noqa: BLE001 — функция отвечает JSON-ошибкой, а не падает
        out, code = {"error": type(e).__name__}, 500
    if not is_http:
        return out if code == 200 else dict(out, statusCode=code)
    return {"statusCode": code, "headers": {"Content-Type": "application/json; charset=utf-8"},
            "body": json.dumps(out, ensure_ascii=False)}
