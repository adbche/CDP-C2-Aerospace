"""DeepSeek-R1 decision-agent v2: three candidate plans from situation-v1."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request

from command_agent.decision import (
    CandidatePlan,
    DecisionResult,
    excluded_targets,
    score_candidate,
)
from command_agent.domain import Plan, PlanStep, to_dict, utc_now
from command_agent.llm_config import resolve
from command_agent.perception import Situation


SYSTEM_PROMPT = """You are the red-side Command-Agent decision core in an AFSIM simulation.
You may only use the provided situation report. Never invent platforms, tracks, airports, weapons, or target IDs.
Return exactly three candidate plans named aggressive, balanced and conservative.
Allowed skills: intercept, engage, return_to_base, hold.
For engage, choose an existing track_id and an optional platform_id.
Do not choose weapon_id, salvo, or airport_id; the action layer resolves those.
Return task-level intent, target and constraints, not executable tool arguments.
Output one JSON object and nothing else:
{
  "candidates": [
    {
      "name": "aggressive",
      "intent": "short intent",
      "steps": [{"step_id": "step-1", "skill": "engage", "track_id": "t-1",
                 "parameters": {"platform_id": "red-1"}}],
      "knowledge_refs": [],
      "rationale_summary": "why this candidate"
    }
  ]
}
Every candidate must have 1-3 steps. Do not include markdown fences or prose.
"""


def _hit_field(item, name: str) -> str:
    if isinstance(item, dict):
        return str(item.get(name, ""))
    return str(getattr(item, name, ""))


class DeepSeekDecisionAgent:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
        config_path: str | None = None,
        json_retries: int = 1,
        temperature: float = 0.0,
        max_steps: int = 3,
        strict_raw_mode: bool = False,
    ):
        self.api_key = resolve("deepseek", "api_key", api_key,
                               "DEEPSEEK_API_KEY", "", config_path)
        self.base_url = resolve(
            "deepseek", "base_url", base_url, "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com", config_path,
        ).rstrip("/")
        if self.base_url.endswith("/chat/completions"):
            self.base_url = self.base_url[: -len("/chat/completions")].rstrip("/")
        self.model = resolve("deepseek", "model", model, "DEEPSEEK_MODEL",
                             "deepseek-chat", config_path)
        self.timeout = timeout
        self.strict_raw_mode = bool(strict_raw_mode)
        self.json_retries = 0 if self.strict_raw_mode else max(0, int(json_retries))
        self.temperature = float(temperature)
        self.max_steps = max(1, int(max_steps))
        # Server-side identity of the model that actually answered. ``self.model``
        # is only what we *asked* for ("deepseek-chat" is an alias that the
        # provider may resolve to a dated build), so the response body is the
        # only honest source for a paper table.
        self.last_model_resolved: str | None = None
        self.last_system_fingerprint: str | None = None
        self.last_usage: dict | None = None
        self._thread_local = threading.local()
        self.request_count = 0

    def _system_prompt(self) -> str:
        if self.max_steps == 3:
            return SYSTEM_PROMPT
        return SYSTEM_PROMPT.replace("1-3 steps", f"1-{self.max_steps} steps")

    @property
    def thread_model_resolved(self) -> str | None:
        return getattr(self._thread_local, "model_resolved", None) or self.last_model_resolved

    @property
    def thread_usage(self) -> dict | None:
        return getattr(self._thread_local, "usage", None) or self.last_usage

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _is_json_error(exc: ValueError) -> bool:
        text = str(exc)
        return ("DEEPSEEK_INVALID_JSON" in text
                or "DEEPSEEK_DECISION_NOT_OBJECT" in text)

    def decide(self, situation: Situation, memory: dict | None = None,
               knowledge_hits=None) -> DecisionResult:
        if not self.available:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        self._thread_local.model_resolved = None
        self._thread_local.usage = None
        base_messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self._user_prompt(
                situation, memory, knowledge_hits)},
        ]
        candidates = None
        last_json_error: ValueError | None = None
        net_tries = 1 if self.strict_raw_mode else 2
        for parse_attempt in range(self.json_retries + 1):
            messages = list(base_messages)
            if parse_attempt > 0:
                messages.extend([
                    {"role": "assistant",
                     "content": str(last_content) if last_content is not None else ""},
                    {"role": "user", "content":
                     "Your previous answer was not valid JSON. Return only one "
                     "valid JSON object matching the requested candidates schema. "
                     "No markdown, no prose, no trailing commas."},
                ])
            body = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": 4000,
                "stream": False,
            }
            if ".aliyuncs.com" in self.base_url and "r1" not in self.model.lower():
                body["enable_thinking"] = False
            payload = None
            for network_attempt in range(net_tries):
                try:
                    payload = self._post(f"{self.base_url}/chat/completions", body)
                    break
                except RuntimeError:
                    if network_attempt >= net_tries - 1:
                        raise
            if payload is None:
                raise RuntimeError("DeepSeek returned no payload")
            self.request_count += 1
            if isinstance(payload.get("model"), str):
                self.last_model_resolved = payload["model"]
                self._thread_local.model_resolved = payload["model"]
            if isinstance(payload.get("system_fingerprint"), str):
                self.last_system_fingerprint = payload["system_fingerprint"]
            if isinstance(payload.get("usage"), dict):
                self.last_usage = payload["usage"]
                self._thread_local.usage = payload["usage"]
            try:
                last_content = payload["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(f"Unexpected DeepSeek response shape: {exc}") from exc
            try:
                candidates = self._parse_candidates(last_content, situation, memory)
                break
            except ValueError as exc:
                if not self._is_json_error(exc):
                    raise
                last_json_error = exc
                if parse_attempt >= self.json_retries:
                    raise
        if candidates is None:
            raise last_json_error or ValueError("DEEPSEEK_INVALID_JSON")
        if self.strict_raw_mode:
            selected = max(candidates, key=lambda item: item.score)
            self._validate_entity_contract(selected.plan.steps, situation, memory)
        else:
            selected = self._select_candidate(candidates)
        return DecisionResult(
            schema_version="decision-v1",
            run_id=situation.run_id,
            observation_id=situation.observation_id,
            situation_source=situation.source,
            selected_plan_id=selected.plan.plan_id,
            candidates=candidates,
        )

    def _user_prompt(self, situation: Situation, memory: dict | None = None,
                     knowledge_hits=None) -> str:
        memory_text = (
            "\nShared memory summary (JSON):\n"
            + json.dumps(memory, ensure_ascii=False, sort_keys=True)
            + "\nDo not engage target IDs listed in a successful recent record."
            if memory else ""
        )
        knowledge_text = ""
        if knowledge_hits:
            lines = [
                f"- {_hit_field(item, 'id')}: "
                f"{_hit_field(item, 'title')} — "
                f"{_hit_field(item, 'text')}"
                for item in knowledge_hits
            ]
            knowledge_text = "\nRetrieved knowledge:\n" + "\n".join(lines)
        return (
            "Current red-side situation-v1 (JSON):\n"
            + json.dumps(to_dict(situation), ensure_ascii=False, sort_keys=True)
            + memory_text
            + knowledge_text
            + "\n\nProduce three candidates. Use only entities listed above. "
            "If there is no track, use hold. If a target is outside weapon range, "
            "use intercept or hold rather than engage."
        )

    @staticmethod
    def _extract_json_object(text: str):
        start = text.find("{")
        if start < 0:
            raise ValueError("DEEPSEEK_INVALID_JSON")
        depth = 0
        in_string = False
        escaped = False
        end = -1
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end < 0:
            raise ValueError("DEEPSEEK_INVALID_JSON")
        raw = text[start:end]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            repaired = re.sub(r",\s*([}\]])", r"\1", raw)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError as exc:
                raise ValueError("DEEPSEEK_INVALID_JSON") from exc

    @staticmethod
    def _select_candidate(candidates: tuple[CandidatePlan, ...]) -> CandidatePlan:
        """Prefer an explicit engage candidate over intercept-only alternatives.

        R1 sometimes scores an intercept-only conservative plan higher than a
        valid FIRE plan.  The agent still exposes all three candidates, but the
        selected plan must not silently drop an available engagement.
        """
        engaging = [
            item for item in candidates
            if any(step.skill == "engage" for step in item.plan.steps)
        ]
        return max(engaging or list(candidates), key=lambda item: item.score)

    def _parse_candidates(self, content: str, situation: Situation,
                          memory: dict | None = None) -> tuple[CandidatePlan, ...]:
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
        data = self._extract_json_object(text)
        if not isinstance(data, dict):
            raise ValueError("DEEPSEEK_DECISION_NOT_OBJECT")
        raw_candidates = data.get("candidates")
        if not isinstance(raw_candidates, list) or len(raw_candidates) != 3:
            raise ValueError("DEEPSEEK_INVALID_CANDIDATES")

        track_ids = {track.track_id for track in situation.tracks}
        platform_ids = {platform.platform_id for platform in situation.own_platforms}
        excluded = excluded_targets(memory)
        candidates: list[CandidatePlan] = []
        for index, raw in enumerate(raw_candidates):
            if not isinstance(raw, dict):
                raise ValueError("DEEPSEEK_INVALID_CANDIDATE")
            name = str(raw.get("name") or "").strip().lower()
            if name not in {"aggressive", "balanced", "conservative"}:
                raise ValueError(f"DEEPSEEK_UNKNOWN_CANDIDATE:{name}")
            if any(item.name == name for item in candidates):
                raise ValueError("DEEPSEEK_DUPLICATE_CANDIDATE")
            steps = self._parse_steps(
                raw.get("steps"),
                track_ids,
                platform_ids,
                excluded,
                max_steps=self.max_steps,
                check_entities=not self.strict_raw_mode,
            )
            plan = Plan(
                schema_version="plan-v1",
                plan_id=f"plan-{situation.observation_id}-r1-{name}",
                observation_id=situation.observation_id,
                intent=str(raw.get("intent") or name),
                steps=steps,
                knowledge_refs=self._knowledge_refs(raw.get("knowledge_refs")),
                rationale_summary=str(raw.get("rationale_summary") or ""),
                created_at_utc=utc_now(),
            )
            candidate = CandidatePlan(name, plan, 0.0, str(raw.get("rationale_summary") or ""))
            candidates.append(CandidatePlan(
                name, plan, score_candidate(situation, candidate, max_steps=self.max_steps), candidate.explanation
            ))
        if len(candidates) != 3:
            raise ValueError("DEEPSEEK_INVALID_CANDIDATES")
        return tuple(candidates)

    @staticmethod
    def _validate_entity_contract(steps: tuple[PlanStep, ...], situation: Situation,
                                  memory: dict | None = None) -> None:
        track_ids = {track.track_id for track in situation.tracks}
        platform_ids = {platform.platform_id for platform in situation.own_platforms}
        excluded = excluded_targets(memory)
        for step in steps:
            if step.skill in {"engage", "intercept"} and step.track_id not in track_ids:
                raise ValueError("DEEPSEEK_UNKNOWN_TRACK")
            if step.track_id in excluded:
                raise ValueError("DEEPSEEK_MEMORY_TARGET")
            platform_id = step.parameters.get("platform_id")
            if platform_id is not None and platform_id not in platform_ids:
                raise ValueError("DEEPSEEK_UNKNOWN_PLATFORM")

    @staticmethod
    def _knowledge_refs(value) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError("DEEPSEEK_INVALID_KNOWLEDGE_REFS")
        return tuple(value)

    @staticmethod
    def _parse_steps(value, track_ids: set[str], platform_ids: set[str],
                     excluded: frozenset[str], *, max_steps: int = 3,
                     check_entities: bool = True) -> tuple[PlanStep, ...]:
        if not isinstance(value, list) or not 1 <= len(value) <= max(1, int(max_steps)):
            raise ValueError("DEEPSEEK_INVALID_STEPS")
        steps: list[PlanStep] = []
        for index, raw in enumerate(value, start=1):
            if not isinstance(raw, dict):
                raise ValueError("DEEPSEEK_INVALID_STEP")
            skill = raw.get("skill")
            if skill not in {"intercept", "engage", "return_to_base", "hold"}:
                raise ValueError(f"DEEPSEEK_UNKNOWN_SKILL:{skill}")
            track_id = raw.get("track_id")
            if check_entities:
                if skill in {"engage", "intercept"} and track_id not in track_ids:
                    raise ValueError("DEEPSEEK_UNKNOWN_TRACK")
                if track_id in excluded:
                    raise ValueError("DEEPSEEK_MEMORY_TARGET")
            parameters = raw.get("parameters") or {}
            if not isinstance(parameters, dict):
                raise ValueError("DEEPSEEK_INVALID_PARAMETERS")
            platform_id = parameters.get("platform_id")
            if check_entities and platform_id is not None and platform_id not in platform_ids:
                raise ValueError("DEEPSEEK_UNKNOWN_PLATFORM")
            # decision-v1 is task-level; weapon/salvo/airport are resolved by
            # the action layer.  Ignore legacy action-level hints.
            task_parameters = (
                {"platform_id": platform_id} if platform_id is not None else {}
            )
            steps.append(PlanStep(
                step_id=str(raw.get("step_id") or f"step-{index}"),
                skill=skill,
                track_id=track_id,
                parameters=task_parameters,
            ))
        return tuple(steps)

    def _post(self, url: str, body: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "command-agent/1.0",
            },
            method="POST",
        )
        try:
            host = (request.host or "").split(":")[0].lower()
            if host in {"127.0.0.1", "localhost"} or host.endswith((".aliyuncs.com", ".cn", ".volces.com")):
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                resp_ctx = opener.open(request, timeout=self.timeout)
            else:
                resp_ctx = urllib.request.urlopen(request, timeout=self.timeout)
            with resp_ctx as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            # A read timeout is a budget event, not a malformed answer: the
            # arbiter reports it as L2/latency_exceeded rather than L1.
            raise TimeoutError(
                f"DeepSeek request timed out after {self.timeout}s"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError(
                    f"DeepSeek request timed out after {self.timeout}s"
                ) from exc
            raise RuntimeError(f"DeepSeek request failed: {exc.reason}") from exc
