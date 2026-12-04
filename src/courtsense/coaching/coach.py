"""Grounded rule-based and optional HTTP LLM coaching providers."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

from courtsense.coaching.payload import assert_no_raw_mesh_in_payload
from courtsense.domain.models import CoachingReport, CoachingTip

_DRILLS_BY_CRITERION: dict[str, str] = {
    "set_point_elbow_angle": (
        "Form shooting close to the rim: pause for 1 second at your shooting pocket with a ~90-degree elbow "
        "before rising into a one-motion release (3 sets of 10 reps)."
    ),
    "release_elbow_angle": (
        "Wall-extension reps: finish every shot with full elbow extension and locked wrist snap held until the "
        "ball hits the floor (3 sets of 12 reps)."
    ),
    "knee_flexion_load_angle": (
        "Catch-low rhythm drill: receive the pass in an athletic quarter-squat load before starting upward "
        "extension so legs initiate the shot (3 sets of 10 reps)."
    ),
    "forearm_vertical_alignment_deg": (
        "One-hand mirror alignment drill: stack wrist directly above elbow along the shot line without elbow "
        "flare before releasing (3 sets of 10 reps)."
    ),
    "trunk_lean_release_deg": (
        "Two-foot stick-landing jumpers: land on the same floor spot with shoulders stacked over hips for 1 full "
        "second after release (3 sets of 8 reps)."
    ),
    "follow_through_hold_s": (
        "Gooseneck freeze drill: hold your wrist-down follow-through pose until the ball touches the rim or net "
        "(3 sets of 10 makes)."
    ),
    "lift_to_release_duration_s": (
        "One-motion metronome catch-and-shoot: eliminate any hitch at the set point by linking hip rise directly "
        "into wrist snap (3 sets of 10 reps)."
    ),
    "release_wrist_height": (
        "High-release arc drill over a broomstick/closeout hand placed in front of the brow (3 sets of 8 reps)."
    ),
    "ball_release_angle": (
        "Rainbow arc target drill: shoot from 4.5 m aiming to clear an elevated visual cue to keep entry angle "
        "around 46-51 degrees (3 sets of 10 reps)."
    ),
    "ball_release_speed": (
        "Distance calibration ladder: alternate 4 m, 5 m, and 6 m catch-and-shoot reps focusing on matching leg "
        "impulse to rim distance (3 cycles)."
    ),
}

_DEFAULT_DRILL = (
    "Slow-motion shadow reps with video playback review focusing on matching the reference window smoothly "
    "(3 sets of 8 reps)."
)


def _compute_payload_hash(payload: Mapping[str, Any]) -> str:
    existing = payload.get("structured_input_hash")
    if isinstance(existing, str) and existing:
        return existing
    core = {k: v for k, v in payload.items() if k != "structured_input_hash"}
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_signed(value: float, units: str) -> str:
    sign = "+" if value >= 0.0 else ""
    unit_suffix = f" {units}" if units else ""
    return f"{sign}{value:.2f}{unit_suffix}"


@runtime_checkable
class CoachingProvider(Protocol):
    """Protocol for coaching report generators consuming structured coaching payloads."""

    def generate(self, payload: dict[str, Any]) -> CoachingReport: ...


class RuleGroundedCoach:
    """Deterministic coaching generator grounded strictly in measured criterion grades."""

    def __init__(self, *, max_tips: int = 4) -> None:
        if max_tips <= 0:
            raise ValueError("max_tips must be positive")
        self.max_tips = max_tips

    def generate(self, payload: dict[str, Any]) -> CoachingReport:
        assert_no_raw_mesh_in_payload(payload)

        shot_id = str(payload.get("shot_id", "unknown_shot"))
        profile_name = str(payload.get("reference_profile_name", "Reference Profile"))
        overall_score = float(payload.get("overall_score", 0.0))
        input_hash = _compute_payload_hash(payload)

        raw_criteria: list[Mapping[str, Any]] = list(payload.get("criteria", []))
        limitations: list[str] = [str(item) for item in payload.get("limitations", [])]

        available: list[Mapping[str, Any]] = []
        low_conf_names: list[str] = []
        unavailable_names: list[str] = []

        for item in raw_criteria:
            band = str(item.get("band", "unavailable"))
            val = item.get("player_value")
            name = str(item.get("display_name", item.get("feature_name", "criterion")))
            if band == "unavailable" or val is None:
                unavailable_names.append(name)
                continue
            conf = float(item.get("confidence", 1.0))
            if conf < 0.6:
                low_conf_names.append(f"{name} (conf {conf:.2f})")
            available.append(item)

        if unavailable_names:
            limitations.append(
                f"Skipped unavailable/occluded metrics: {', '.join(unavailable_names)}."
            )
        if low_conf_names:
            limitations.append(
                f"Low-confidence measurements due to occlusion or quality warnings: {', '.join(low_conf_names)}."
            )

        # Rank lowest-scoring criteria first, breaking ties toward needs_work and higher confidence.
        band_priority = {"needs_work": 0, "acceptable": 1, "optimal": 2}
        ranked = sorted(
            available,
            key=lambda c: (
                band_priority.get(str(c.get("band", "acceptable")), 1),
                float(c.get("score", 0.0)),
                -float(c.get("confidence", 0.0)),
                str(c.get("feature_name", "")),
            ),
        )

        selected = ranked[: self.max_tips]
        tips: list[CoachingTip] = []
        for c in selected:
            feat = str(c["feature_name"])
            display = str(c.get("display_name", feat))
            val = float(c["player_value"])
            target = float(c["reference_target"])
            acc_min = float(c["acceptable_min"])
            acc_max = float(c["acceptable_max"])
            units = str(c.get("units", ""))
            delta = float(c["delta"]) if c.get("delta") is not None else (val - target)
            band = str(c.get("band", "acceptable"))
            conf = float(c.get("confidence", 1.0))
            replay_s = float(c.get("replay_timestamp_s", 0.0))
            unit_suffix = f" {units}" if units else ""

            if val < acc_min:
                direction = "below"
                cue = f"Increase {display.lower()} into the {acc_min:.2f}-{acc_max:.2f}{unit_suffix} window."
            elif val > acc_max:
                direction = "above"
                cue = f"Reduce {display.lower()} back into the {acc_min:.2f}-{acc_max:.2f}{unit_suffix} window."
            else:
                direction = "within"
                cue = f"Maintain {display.lower()} near the {target:.2f}{unit_suffix} target."

            prior_delta = c.get("prior_consistency_delta")
            consistency_note = (
                f" Session shift vs prior baseline: {_format_signed(float(prior_delta), units)}."
                if prior_delta is not None
                else ""
            )

            text = (
                f"Measured {display} = {val:.2f}{unit_suffix} at {replay_s:.2f}s "
                f"({direction} acceptable range {acc_min:.2f}-{acc_max:.2f}{unit_suffix}, "
                f"target {target:.2f}{unit_suffix}, delta {_format_signed(delta, units)}). "
                f"{cue}{consistency_note}"
            )
            title = (
                f"Adjust {display}" if band == "needs_work" else f"Refine {display}"
            )
            tips.append(
                CoachingTip(
                    criterion=feat,
                    title=title,
                    text=text,
                    drill=_DRILLS_BY_CRITERION.get(feat, _DEFAULT_DRILL),
                    replay_timestamp_s=replay_s,
                    confidence=conf,
                    source="rule_grounded",
                )
            )

        if not available:
            summary = (
                f"No valid biomechanical criteria were available to grade against {profile_name}."
            )
        else:
            needs_work_count = sum(1 for c in available if c.get("band") == "needs_work")
            top_focus = ", ".join(tip.criterion for tip in tips[:2])
            summary = (
                f"Overall score {overall_score:.1f}/100 against {profile_name} "
                f"({needs_work_count} criterion/criteria outside acceptable range). "
                f"Primary focus: {top_focus}."
            )

        return CoachingReport(
            shot_id=shot_id,
            summary=summary,
            tips=tuple(tips),
            limitations=tuple(dict.fromkeys(limitations)),
            provider="rule_grounded",
            structured_input_hash=input_hash,
        )


HttpTransport = Callable[[str, dict[str, str], bytes, float], dict[str, Any]]


def _default_http_post(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: float,
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


class HttpLLMCoach:
    """Optional HTTP LLM coaching provider that sends only structured JSON and falls back cleanly."""

    def __init__(
        self,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 10.0,
        transport: HttpTransport | None = None,
        fallback: CoachingProvider | None = None,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = float(timeout_s)
        self._transport = transport or _default_http_post
        self._fallback = fallback or RuleGroundedCoach()

    def _resolve_config(self) -> tuple[str | None, str | None, str | None]:
        url = self.api_url if self.api_url is not None else os.environ.get("COURTSENSE_LLM_API_URL")
        key = self.api_key if self.api_key is not None else os.environ.get("COURTSENSE_LLM_API_KEY")
        model = self.model if self.model is not None else os.environ.get("COURTSENSE_LLM_MODEL")
        return url, key, model

    def generate(self, payload: dict[str, Any]) -> CoachingReport:
        assert_no_raw_mesh_in_payload(payload)

        url, key, model = self._resolve_config()
        if not url or not key or not model:
            return self._fallback.generate(payload)

        input_hash = _compute_payload_hash(payload)
        shot_id = str(payload.get("shot_id", "unknown_shot"))
        request_body = {
            "model": model,
            "structured_findings": payload,
            "response_format": {"type": "json_object"},
        }
        body_bytes = json.dumps(request_body, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }

        try:
            response = self._transport(url, headers, body_bytes, self.timeout_s)
            parsed = self._extract_structured_response(response)
            tips = tuple(
                CoachingTip(
                    criterion=str(t["criterion"]),
                    title=str(t["title"]),
                    text=str(t["text"]),
                    drill=str(t["drill"]),
                    replay_timestamp_s=float(t["replay_timestamp_s"]),
                    confidence=float(t.get("confidence", 1.0)),
                    source=f"http_llm:{model}",
                )
                for t in parsed["tips"]
            )
            return CoachingReport(
                shot_id=shot_id,
                summary=str(parsed["summary"]),
                tips=tips,
                limitations=tuple(str(x) for x in parsed.get("limitations", payload.get("limitations", []))),
                provider=f"http_llm:{model}",
                structured_input_hash=input_hash,
            )
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return self._fallback.generate(payload)

    @staticmethod
    def _extract_structured_response(response: Mapping[str, Any]) -> Mapping[str, Any]:
        if "summary" in response and "tips" in response:
            return response
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, str):
                parsed = json.loads(content)
                if isinstance(parsed, Mapping) and "summary" in parsed and "tips" in parsed:
                    return parsed
        raise ValueError("LLM response missing required 'summary' and 'tips' fields")
