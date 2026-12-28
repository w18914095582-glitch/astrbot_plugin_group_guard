"""群聊防护状态管理：双层冷却/限流、每日总次数熔断、拦截统计与持久化。"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

BLOCK_REASONS: tuple[str, ...] = (
    "paused",
    "non_text",
    "too_long",
    "jailbreak",
    "ai_review",
    "ai_review_error",
    "user_cooldown",
    "group_rpm",
    "daily_circuit",
)


class GuardState:
    """管理防护插件的运行时状态、滑动窗口限流和按天持久化统计。"""

    def __init__(self, state_path: Path) -> None:
        self._state_path = state_path
        self.day: str = self._today()
        self.llm_paused: bool = False
        self.daily_calls: int = 0
        self.admin_bypass_calls: int = 0
        self.daily_blocked_total: int = 0
        self.blocked_by_reason: dict[str, int] = {r: 0 for r in BLOCK_REASONS}
        self.group_daily_calls: dict[str, int] = {}

        # 运行时内存限流窗口（无需持久化）
        self._user_last_call: dict[str, float] = {}
        self._group_timestamps: dict[str, deque[float]] = {}

        self.load()

    @staticmethod
    def _today(now_dt: datetime | None = None) -> str:
        return (now_dt or datetime.now()).strftime("%Y-%m-%d")

    def roll_day_if_needed(self, now_dt: datetime | None = None) -> bool:
        """若跨过 0 点进入新的一天，自动重置今日调用与拦截统计（不重置手动暂停开关）。

        Returns:
            是否发生了跨日重置。
        """
        today = self._today(now_dt)
        if today == self.day:
            return False

        self.day = today
        self.daily_calls = 0
        self.admin_bypass_calls = 0
        self.daily_blocked_total = 0
        self.blocked_by_reason = {r: 0 for r in BLOCK_REASONS}
        self.group_daily_calls.clear()
        self.save()
        return True

    def reset_today(self) -> None:
        """手动清空今日统计与内存冷却窗口（不改变手动暂停开关）。"""
        self.day = self._today()
        self.daily_calls = 0
        self.admin_bypass_calls = 0
        self.daily_blocked_total = 0
        self.blocked_by_reason = {r: 0 for r in BLOCK_REASONS}
        self.group_daily_calls.clear()
        self._user_last_call.clear()
        self._group_timestamps.clear()
        self.save()

    def set_paused(self, paused: bool) -> None:
        """手动开启或暂停 LLM 响应。"""
        self.llm_paused = bool(paused)
        self.save()

    def check_user_cooldown(
        self,
        user_id: str,
        cooldown_seconds: int,
        now: float | None = None,
    ) -> int:
        """检查用户是否处于冷却中。

        Returns:
            剩余冷却秒数（向上取整）；0 表示未在冷却中。
        """
        if cooldown_seconds <= 0 or not user_id:
            return 0
        ts = time.time() if now is None else now
        last = self._user_last_call.get(user_id)
        if last is None:
            return 0
        remaining = (last + cooldown_seconds) - ts
        return math.ceil(remaining) if remaining > 0 else 0

    def check_group_rpm(
        self,
        group_id: str,
        rpm_limit: int,
        now: float | None = None,
        window_seconds: float = 60.0,
    ) -> tuple[bool, int]:
        """检查群聊最近 60 秒内的调用次数是否超限。

        Returns:
            ``(is_limited, retry_after_seconds)``。
        """
        if rpm_limit <= 0 or not group_id:
            return False, 0
        ts = time.time() if now is None else now
        dq = self._group_timestamps.get(group_id)
        if not dq:
            return False, 0

        cutoff = ts - window_seconds
        while dq and dq[0] <= cutoff:
            dq.popleft()

        if len(dq) >= rpm_limit:
            retry_after = max(1, math.ceil((dq[0] + window_seconds) - ts))
            return True, retry_after
        return False, 0

    def record_allowed_call(
        self,
        user_id: str,
        group_id: str,
        *,
        is_bypass: bool = False,
        now: float | None = None,
    ) -> None:
        """记录一次放行并发送给 LLM 的调用。"""
        self.roll_day_if_needed()
        ts = time.time() if now is None else now

        if is_bypass:
            self.admin_bypass_calls += 1
        else:
            self.daily_calls += 1
            if user_id:
                self._user_last_call[user_id] = ts
            if group_id:
                dq = self._group_timestamps.setdefault(group_id, deque())
                dq.append(ts)
                self.group_daily_calls[group_id] = (
                    self.group_daily_calls.get(group_id, 0) + 1
                )

        self._prune_memory(ts)
        self.save()

    def record_block(self, reason: str) -> None:
        """记录一次本地拦截。"""
        self.roll_day_if_needed()
        self.daily_blocked_total += 1
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1
        self.save()

    def _prune_memory(self, now: float) -> None:
        """定期清理过期的内存时间戳，防止长期运行内存增长。"""
        if len(self._user_last_call) > 2000:
            cutoff = now - 3600
            self._user_last_call = {
                uid: ts for uid, ts in self._user_last_call.items() if ts > cutoff
            }
        cutoff_group = now - 60.0
        empty_groups: list[str] = []
        for gid, dq in self._group_timestamps.items():
            while dq and dq[0] <= cutoff_group:
                dq.popleft()
            if not dq:
                empty_groups.append(gid)
        for gid in empty_groups:
            del self._group_timestamps[gid]

    def load(self) -> None:
        """从磁盘恢复状态；若已跨天则仅保留手动暂停开关。"""
        try:
            raw = self._state_path.read_text(encoding="utf-8")
            payload: dict[str, Any] = json.loads(raw)
        except (OSError, ValueError):
            return

        self.llm_paused = bool(payload.get("llm_paused", False))
        if payload.get("day") != self._today():
            self.day = self._today()
            self.save()
            return

        self.day = str(payload.get("day", self._today()))
        self.daily_calls = int(payload.get("daily_calls", 0) or 0)
        self.admin_bypass_calls = int(payload.get("admin_bypass_calls", 0) or 0)
        self.daily_blocked_total = int(payload.get("daily_blocked_total", 0) or 0)
        saved_reasons = payload.get("blocked_by_reason") or {}
        self.blocked_by_reason = {
            r: int(saved_reasons.get(r, 0) or 0) for r in BLOCK_REASONS
        }
        self.group_daily_calls = {
            str(k): int(v) for k, v in (payload.get("group_daily_calls") or {}).items()
        }

    def save(self) -> None:
        """将当前状态写入磁盘（临时文件原子替换）。"""
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "day": self.day,
            "llm_paused": self.llm_paused,
            "daily_calls": self.daily_calls,
            "admin_bypass_calls": self.admin_bypass_calls,
            "daily_blocked_total": self.daily_blocked_total,
            "blocked_by_reason": self.blocked_by_reason,
            "group_daily_calls": self.group_daily_calls,
        }
        tmp_path = self._state_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self._state_path)
        except OSError:
            pass
