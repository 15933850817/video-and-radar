"""Natural Language Command Parser -> Structured Robot Navigation Intent.

Supports:
  1. Deterministic offline bilingual (Chinese + English) parser for zero-latency local execution.
  2. Optional OpenAI-compatible LLM API backend (Qwen / DeepSeek / GPT / vLLM) when
     `OPENAI_API_KEY` is provided, with strict JSON schema validation and automatic fallback.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class NavigationIntent:
    """Structured navigation command consumed by the BEV planner & robot controller."""

    raw_command: str
    goal_x: float = 10.0  # forward target (meters)
    goal_y: float = 0.0  # lateral target (meters, +left, -right)
    max_speed: float = 1.1  # m/s
    lateral_bias: str = "center"  # 'left', 'right', 'center'
    avoid_wet: bool = True
    avoid_gravel: bool = False
    avoid_pothole: bool = True
    robot_type: str = "quadruped"  # 'car' or 'quadruped'
    stop_immediately: bool = False
    parser_source: str = "rule_bilingual"

    def to_dict(self) -> dict:
        return asdict(self)


def _extract_number_after(text: str, patterns: list[str]) -> Optional[float]:
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def parse_nl_command_offline(command: str, default_robot: str = "quadruped") -> NavigationIntent:
    """Parse Chinese or English natural-language navigation commands deterministically."""
    text = command.strip()
    low = text.lower()

    # Emergency / explicit stop
    if any(k in low for k in ["停止", "急停", "停下", "别动", "stop", "halt", "freeze"]):
        return NavigationIntent(
            raw_command=command,
            goal_x=0.0,
            goal_y=0.0,
            max_speed=0.0,
            stop_immediately=True,
            robot_type=default_robot,
        )

    # Robot platform selection
    robot_type = default_robot
    if any(k in low for k in ["麦轮", "麦克纳姆", "mecanum"]):
        robot_type = "mecanum"
    elif any(k in low for k in ["机器狗", "四足", "go2", "quadruped", "dog"]):
        robot_type = "quadruped"
    elif any(k in low for k in ["小车", "无人车", "轮式", "car", "rover", "ugv"]):
        robot_type = "car"

    # Forward distance extraction (e.g., "前进12米", "往前走8.5m", "forward 10m")
    goal_x = _extract_number_after(
        low,
        [
            r"(?:前进|往前走?|向前走?|前方|直行|走)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:米|m)?",
            r"(?:forward|ahead|advance|go)\s*(?:by\s*)?([0-9]+(?:\.[0-9]+)?)\s*(?:m|meters?)?",
            r"x\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        ],
    )
    if goal_x is None:
        goal_x = 11.5
    goal_x = float(max(1.5, min(14.5, goal_x)))

    # Lateral offset extraction (e.g., "左偏2米", "向右偏1.5m", "left 2m")
    left_dist = _extract_number_after(
        low,
        [
            r"(?:左偏|向左偏?|往左偏?)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:米|m)?",
            r"(?:left)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meters?)?",
        ],
    )
    right_dist = _extract_number_after(
        low,
        [
            r"(?:右偏|向右偏?|往右偏?)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:米|m)?",
            r"(?:right)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|meters?)?",
        ],
    )

    lateral_bias = "center"
    goal_y = 0.0
    if left_dist is not None:
        goal_y = min(5.5, left_dist)
        lateral_bias = "left"
    elif right_dist is not None:
        goal_y = -min(5.5, right_dist)
        lateral_bias = "right"
    elif any(k in low for k in ["贴着左", "靠左", "贴左", "左边", "左侧", "stay left", "keep left"]):
        lateral_bias = "left"
        goal_y = 2.2
    elif any(k in low for k in ["贴着右", "靠右", "贴右", "右边", "右侧", "stay right", "keep right"]):
        lateral_bias = "right"
        goal_y = -2.2

    # Speed preference
    max_speed = 1.15
    if any(k in low for k in ["慢速", "慢慢", "缓慢", "小心", "谨慎", "安全", "slow", "careful", "cautious"]):
        max_speed = 0.65
    elif any(k in low for k in ["快速", "快点", "全速", "加速", "fast", "quick"]):
        max_speed = 1.45

    # Surface avoidance preferences
    avoid_wet = True
    if any(k in low for k in ["涉水", "踩水", "忽略积水", "ignore water"]):
        avoid_wet = False
    avoid_gravel = any(k in low for k in ["避开碎石", "绕开碎石", "不要走碎石", "avoid gravel"])
    avoid_pothole = not any(k in low for k in ["忽略坑洼", "ignore pothole"])

    return NavigationIntent(
        raw_command=command,
        goal_x=goal_x,
        goal_y=goal_y,
        max_speed=max_speed,
        lateral_bias=lateral_bias,
        avoid_wet=avoid_wet,
        avoid_gravel=avoid_gravel,
        avoid_pothole=avoid_pothole,
        robot_type=robot_type,
        stop_immediately=False,
        parser_source="rule_bilingual",
    )


class NaturalLanguageCommandParser:
    """High-level NL command parser with optional LLM API and deterministic offline fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
        default_robot: str = "quadruped",
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("OPENAI_MODEL", model)
        self.default_robot = default_robot

    def parse(self, command: str, use_llm_if_available: bool = True) -> NavigationIntent:
        if use_llm_if_available and self.api_key:
            try:
                return self._parse_via_llm(command)
            except Exception:
                # Never fail navigation if cloud LLM times out; seamlessly fall back offline
                pass
        return parse_nl_command_offline(command, default_robot=self.default_robot)

    def _parse_via_llm(self, command: str) -> NavigationIntent:
        system_prompt = (
            "You translate human navigation instructions for a 4D-radar+vision robot into strict JSON. "
            "Return ONLY a JSON object with keys: goal_x (float in [1.5,14.5]), goal_y (float in [-5.5,5.5], +left/-right), "
            "max_speed (float in [0.0,1.5]), lateral_bias ('left'|'right'|'center'), "
            "avoid_wet (bool), avoid_gravel (bool), avoid_pothole (bool), "
            "robot_type ('car'|'mecanum'|'quadruped'), stop_immediately (bool)."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": command},
                ],
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        data = json.loads(content)

        lat_bias = str(data.get("lateral_bias", "center")).lower()
        if lat_bias not in ("left", "right", "center"):
            lat_bias = "center"
        r_type = str(data.get("robot_type", self.default_robot)).lower()
        if r_type not in ("car", "mecanum", "quadruped"):
            r_type = self.default_robot

        return NavigationIntent(
            raw_command=command,
            goal_x=float(max(0.0, min(14.5, data.get("goal_x", 10.0)))),
            goal_y=float(max(-5.5, min(5.5, data.get("goal_y", 0.0)))),
            max_speed=float(max(0.0, min(1.5, data.get("max_speed", 1.1)))),
            lateral_bias=lat_bias,
            avoid_wet=bool(data.get("avoid_wet", True)),
            avoid_gravel=bool(data.get("avoid_gravel", False)),
            avoid_pothole=bool(data.get("avoid_pothole", True)),
            robot_type=r_type,
            stop_immediately=bool(data.get("stop_immediately", False)),
            parser_source=f"llm:{self.model}",
        )
