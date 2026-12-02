"""
Groq API client wrapper with:
1. Multi-key pool auto-discovery from `.env`, `.env1`, `.env2`... (`GROQ_API_KEY*`)
   and automatic zero-downtime key rotation across different Groq organizations when TPD/RPD hits!
2. Windows UTF-8-SIG (.env BOM) safe loading.
3. Tight per-step max_tokens & reasoning_effort="low" for gpt-oss reasoning models.
4. Safe output sanitization (<think> removal, list-to-str normalization, JSON extraction).
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from groq import Groq, RateLimitError, APIStatusError, APIConnectionError, APITimeoutError

from src.config import ROOT_DIR


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when ALL Groq API keys in the pool have exhausted their daily TPD/RPD quota."""


@dataclass
class LLMResponse:
    text: str
    raw_text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    latency_sec: float
    finish_reason: str


def load_groq_key_pool(root_dir: Path = ROOT_DIR) -> list[str]:
    """
    Quét tự động toàn bộ khóa GROQ_API_KEY* từ `.env` và các tệp `.env1`, `.env2`, ...
    Loại bỏ trùng lặp và giữ nguyên thứ tự ưu tiên.
    """
    keys: list[str] = []
    env_files = sorted(
        [p for p in root_dir.glob(".env*") if p.is_file() and not p.name.endswith(".example")],
        key=lambda p: (0 if p.name == ".env" else 1, p.name),
    )
    for ef in env_files:
        vals = dotenv_values(ef, encoding="utf-8-sig")
        for k_name, k_val in vals.items():
            if not k_val:
                continue
            if k_name.upper().startswith("GROQ_API_KEY"):
                for part in re.split(r"[;,\s]+", str(k_val).strip()):
                    part = part.strip()
                    if part.startswith("gsk_") and part not in keys:
                        keys.append(part)
    # Fallback biến môi trường hệ thống nếu có
    sys_k = os.environ.get("GROQ_API_KEY", "").strip()
    if sys_k.startswith("gsk_") and sys_k not in keys:
        keys.append(sys_k)
    if not keys:
        raise RuntimeError(f"Không tìm thấy bất kỳ GROQ_API_KEY hợp lệ nào trong {root_dir}")
    return keys


def clean_llm_text(content: Any) -> str:
    """Safely normalize SDK output (str/list/None) and strip <think> blocks."""
    if content is None:
        return ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            elif hasattr(item, "text"):
                parts.append(str(getattr(item, "text", "")))
        text = "\n".join(parts)
    else:
        text = str(content)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def extract_json_payload(text: str) -> Any:
    if not text or not text.strip():
        raise ValueError("Empty LLM response")

    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = cleaned[first_brace : last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    first_bracket = cleaned.find("[")
    last_bracket = cleaned.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidate = cleaned[first_bracket : last_bracket + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from output: {text[:200]!r}")


def _parse_reset_seconds(val: str | None) -> float:
    if not val:
        return 0.0
    total = 0.0
    for amount, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", val):
        num = float(amount)
        if unit == "h":
            total += num * 3600.0
        elif unit == "m":
            total += num * 60.0
        elif unit == "s":
            total += num
        elif unit == "ms":
            total += num / 1000.0
    return total


class GroqLLMClient:
    """Production-grade Groq client with Round-Robin load-balancing & automatic key failover."""

    def __init__(self, env_path: Path | None = None, min_interval_sec: float = 0.12):
        self.root_dir = env_path.parent if env_path else ROOT_DIR
        self.keys: list[str] = load_groq_key_pool(self.root_dir)
        self.clients: list[Groq] = [
            Groq(api_key=k, timeout=45.0, max_retries=0) for k in self.keys
        ]
        self.key_idx: int = 0
        self._rr_counter: int = 0
        self._exhausted_keys: set[tuple[str, int]] = set()
        self._exhausted_orgs: set[tuple[str, str]] = set()
        self.min_interval_sec = min_interval_sec
        self._last_call_ts: dict[tuple[int, str], float] = {}
        self._remaining_tokens: dict[tuple[int, str], int] = {}
        self.total_calls: int = 0
        self.total_tokens_used: int = 0

    def _pick_active_key(self, model: str) -> int | None:
        active = [i for i in range(len(self.keys)) if (model, i) not in self._exhausted_keys]
        if not active:
            return None
        chosen = active[self._rr_counter % len(active)]
        self._rr_counter += 1
        self.key_idx = chosen
        return chosen

    def _switch_to_next_available_key(self, model: str, last_err_msg: str) -> bool:
        m_org = re.search(r"organization\s+`(org_[a-zA-Z0-9]+)`", last_err_msg)
        if m_org:
            self._exhausted_orgs.add((model, m_org.group(1)))
        self._exhausted_keys.add((model, self.key_idx))

        latest_keys = load_groq_key_pool(self.root_dir)
        for nk in latest_keys:
            if nk not in self.keys:
                self.keys.append(nk)
                self.clients.append(Groq(api_key=nk, timeout=45.0, max_retries=0))

        nxt = self._pick_active_key(model)
        if nxt is not None:
            print(
                f"  [Key Pool Failover] Key exhausted -> active pool now has "
                f"{sum(1 for i in range(len(self.keys)) if (model, i) not in self._exhausted_keys)}/{len(self.keys)} "
                f"keys (using key #{nxt + 1} for {model})"
            )
            return True
        return False

    def generate(
        self,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
        seed: int | None = None,
        max_retries: int = 7,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        est_prompt_tokens = max(40, int(sum(len(m["content"]) for m in messages) / 3.4) + 80)

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if seed is not None:
            kwargs["seed"] = seed
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"

        attempt = 0
        if self._pick_active_key(model) is None:
            raise DailyQuotaExhaustedError(f"All {len(self.keys)} keys already exhausted for {model}")

        while attempt < max_retries:
            attempt += 1
            rem_tok = self._remaining_tokens.get((self.key_idx, model))
            if rem_tok is not None and rem_tok < (est_prompt_tokens + max_tokens + 150):
                # Try hopping to another active key that still has TPM headroom before sleeping!
                other_active = [
                    i for i in range(len(self.keys))
                    if (model, i) not in self._exhausted_keys
                    and self._remaining_tokens.get((i, model), 8000) >= (est_prompt_tokens + max_tokens + 150)
                ]
                if other_active:
                    self.key_idx = other_active[0]
                else:
                    sleep_for = min(18.0, max(2.0, (est_prompt_tokens + max_tokens - rem_tok) / 130.0))
                    time.sleep(sleep_for)

            elapsed = time.perf_counter() - self._last_call_ts.get((self.key_idx, model), 0.0)
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)

            t0 = time.perf_counter()
            try:
                raw = self.clients[self.key_idx].chat.completions.with_raw_response.create(**kwargs)
                latency = time.perf_counter() - t0
                self._last_call_ts[(self.key_idx, model)] = time.perf_counter()

                rem_tok_hdr = raw.headers.get("x-ratelimit-remaining-tokens")
                if rem_tok_hdr is not None and rem_tok_hdr.isdigit():
                    self._remaining_tokens[(self.key_idx, model)] = int(rem_tok_hdr)

                parsed = raw.parse()
                choice = parsed.choices[0]
                raw_content = choice.message.content
                cleaned = clean_llm_text(raw_content)

                usage = parsed.usage
                p_tok = getattr(usage, "prompt_tokens", 0) or 0
                c_tok = getattr(usage, "completion_tokens", 0) or 0
                t_tok = getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok)
                r_tok = 0
                details = getattr(usage, "completion_tokens_details", None)
                if details is not None:
                    r_tok = getattr(details, "reasoning_tokens", 0) or 0

                self.total_calls += 1
                self.total_tokens_used += t_tok

                return LLMResponse(
                    text=cleaned,
                    raw_text="" if raw_content is None else str(raw_content),
                    model=model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=t_tok,
                    latency_sec=latency,
                    finish_reason=str(choice.finish_reason or ""),
                )

            except RateLimitError as err:
                err_msg = str(err)
                headers = getattr(err.response, "headers", {}) if getattr(err, "response", None) else {}
                retry_after_hdr = headers.get("retry-after")
                retry_sec = float(retry_after_hdr) if (retry_after_hdr and retry_after_hdr.replace(".", "", 1).isdigit()) else 0.0
                reset_tok_sec = _parse_reset_seconds(headers.get("x-ratelimit-reset-tokens"))

                is_daily = (
                    "tokens per day" in err_msg.lower()
                    or "(tpd)" in err_msg.lower()
                    or "requests per day" in err_msg.lower()
                    or "(rpd)" in err_msg.lower()
                    or retry_sec > 300.0
                    or reset_tok_sec > 300.0
                )
                if is_daily:
                    # Try rotating to next key in pool without consuming retry count!
                    if self._switch_to_next_available_key(model, err_msg):
                        attempt -= 1
                        continue
                    raise DailyQuotaExhaustedError(
                        f"All {len(self.keys)} Groq key(s) exhausted daily quota on '{model}': {err_msg}"
                    ) from err

                wait_s = max(retry_sec, reset_tok_sec, 4.0 * attempt) + 1.5
                wait_s = min(wait_s, 65.0)
                print(f"  [TPM/RPM 429 on {model} key#{self.key_idx+1}] Waiting {wait_s:.1f}s (attempt {attempt}/{max_retries})...")
                time.sleep(wait_s)

            except APIStatusError as err:
                if err.status_code == 400 and "json_validate_failed" in str(err).lower():
                    latency = time.perf_counter() - t0
                    body = getattr(err, "body", {}) or {}
                    failed_gen = ""
                    if isinstance(body, dict):
                        failed_gen = str(body.get("error", {}).get("failed_generation", ""))
                    return LLMResponse(
                        text=clean_llm_text(failed_gen),
                        raw_text=failed_gen,
                        model=model,
                        prompt_tokens=est_prompt_tokens,
                        completion_tokens=max_tokens // 2,
                        reasoning_tokens=0,
                        total_tokens=est_prompt_tokens + max_tokens // 2,
                        latency_sec=latency,
                        finish_reason="json_validate_failed",
                    )
                if err.status_code >= 500 and attempt < max_retries:
                    time.sleep(3.0 * attempt)
                    continue
                raise

            except (APIConnectionError, APITimeoutError) as net_err:
                if attempt < max_retries:
                    print(f"  [Network/Timeout on {model}] Retrying ({attempt}/{max_retries}): {net_err}")
                    time.sleep(3.0 * attempt)
                    continue
                raise

        raise RuntimeError(f"Exhausted {max_retries} retries on Groq API for model {model}")
