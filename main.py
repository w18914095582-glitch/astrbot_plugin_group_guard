"""AstrBot 群聊防护与保号守卫插件。

在请求发送给 LLM 之前（``on_llm_request`` 钩子）执行本地校验：
1. 纯文字限制：拦截图片、语音、视频、文件、转发、卡片等非纯文本消息。
2. 长度与越狱拦截：拦截超长文本（默认 >150 字）以及常见提示词注入/越狱/违规词。
3. 双层冷却与限流：单用户冷却（默认 15 秒）+ 单群每分钟最大调用次数（默认 10 次）。
4. 每日总次数熔断：记录当天总调用次数，达上限自动暂停调用 API，次日 0 点自动重置。
5. 白名单与管理员指令：支持配置管理员 ID、查看今日统计、手动开启或暂停 LLM 响应。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import Plain
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools, register

from .rules import (
    build_ai_review_prompts,
    check_jailbreak_and_violation,
    check_text_only,
    extract_plain_text,
    parse_ai_review_verdict,
    sanitize_provider_request_context,
)
from .state import GuardState

PLUGIN_NAME = "astrbot_plugin_group_guard"


@register(
    PLUGIN_NAME,
    "shion",
    "群聊防护与保号守卫：纯文字限制、字数/越狱拦截、用户与群双层限流、每日总次数熔断与管理员指令。",
    "1.0.0",
)
class GroupGuardPlugin(Star):
    """在请求发送给 LLM 之前执行群聊防护与保号拦截。"""

    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | None = None,
    ) -> None:
        super().__init__(context, config)
        self.config: dict[str, Any] = dict(config or {})
        self._lock = asyncio.Lock()
        self._state = GuardState(self._resolve_state_path())

    async def terminate(self) -> None:
        self._state.save()

    # ── LLM 请求前置拦截钩子 ────────────────────────────────────

    @filter.on_llm_request(priority=100)
    async def on_llm_request(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
    ) -> None:
        """在调用 LLM API 之前依次执行所有保号与风控拦截逻辑。"""
        if not bool(self._get("guard.enabled", True)):
            return

        group_id = str(event.get_group_id() or "")
        platform = str(event.get_platform_name() or "")
        sender_id = str(event.get_sender_id() or "")

        # 作用域判断：默认仅群聊生效
        if bool(self._get("guard.group_only", True)) and not group_id:
            return

        group_keys = self._group_keys(platform, group_id)
        monitored_groups = self._str_set(self._get("guard.monitored_groups", []))
        if monitored_groups and not (group_keys & monitored_groups):
            return

        whitelist_groups = self._str_set(self._get("guard.whitelist_groups", []))
        if group_id and (group_keys & whitelist_groups):
            return

        async with self._lock:
            if self._state.roll_day_if_needed():
                logger.info(
                    f"[group_guard] 已跨入新的一天 ({self._state.day})，每日调用与熔断计数已自动重置。"
                )

            # 1. 管理员手动暂停开关（最高优先级，确保 /guard off 立即生效）
            if self._state.llm_paused:
                self._state.record_block("paused")
                await self._reject(event, "paused")
                return

            # 2. 白名单用户 / 管理员豁免
            if self._is_whitelisted_or_bypass(event, sender_id):
                self._sanitize_context_if_enabled(req, group_id)
                self._state.record_allowed_call(sender_id, group_id, is_bypass=True)
                return

            # 3. 每日总次数熔断
            daily_limit = int(self._get("rate_limit.daily_global_limit", 500) or 0)
            if daily_limit > 0 and self._state.daily_calls >= daily_limit:
                self._state.record_block("daily_circuit")
                logger.warning(
                    f"[group_guard] 触发每日总次数熔断 ({self._state.daily_calls}/{daily_limit})，"
                    f"已拒绝群 {group_id or 'private'} 用户 {sender_id} 的请求。"
                )
                await self._reject(event, "daily_circuit", limit=daily_limit)
                return

            # 4. 纯文字限制（拦截图片、语音、视频、文件、转发、卡片等）
            components = getattr(getattr(event, "message_obj", None), "message", None)
            image_urls = getattr(req, "image_urls", None)
            if bool(self._get("content.text_only", True)):
                is_pure_text, bad_type = check_text_only(
                    components,
                    image_urls,
                    allow_face=bool(self._get("content.allow_face", False)),
                    allow_reply_text=bool(self._get("content.allow_reply_text", True)),
                )
                if not is_pure_text:
                    self._state.record_block("non_text")
                    logger.info(
                        f"[group_guard] 拦截非纯文本消息 ({bad_type}) | 群={group_id} 用户={sender_id}"
                    )
                    await self._reject(
                        event,
                        "non_text",
                        silent=bool(self._get("content.silent_non_text", False)),
                    )
                    return

            plain_text = extract_plain_text(
                components,
                fallback_text=str(
                    event.get_message_str() or getattr(req, "prompt", "") or ""
                ),
            )

            # 5. 文本长度限制（默认 > 150 字拒答）
            max_length = int(self._get("content.max_length", 150) or 0)
            if max_length > 0 and len(plain_text) > max_length:
                self._state.record_block("too_long")
                logger.info(
                    f"[group_guard] 拦截超长消息 ({len(plain_text)}/{max_length}字) | 群={group_id} 用户={sender_id}"
                )
                await self._reject(
                    event,
                    "too_long",
                    length=len(plain_text),
                    max_length=max_length,
                )
                return

            # 6. 提示词注入 / 越狱 / 违规关键词本地拦截
            if bool(self._get("content.enable_jailbreak_filter", True)):
                matched = check_jailbreak_and_violation(
                    plain_text,
                    extra_keywords=self._get("content.extra_blocked_keywords", []) or [],
                    extra_regexes=self._get("content.extra_blocked_regexes", []) or [],
                )
                if matched:
                    self._state.record_block("jailbreak")
                    logger.warning(
                        f"[group_guard] 拦截可疑越狱/违规请求 ({matched}) | 群={group_id} 用户={sender_id}"
                    )
                    await self._reject(event, "jailbreak")
                    return

            # 7. 双层冷却与限流：单用户冷却 + 单群每分钟最大调用次数
            silent_rl = bool(self._get("rate_limit.silent_rate_limit", False))

            user_cd = int(self._get("rate_limit.user_cooldown_seconds", 15) or 0)
            remaining = self._state.check_user_cooldown(sender_id, user_cd)
            if remaining > 0:
                self._state.record_block("user_cooldown")
                logger.info(
                    f"[group_guard] 拦截个人冷却中请求 (剩{remaining}s) | 群={group_id} 用户={sender_id}"
                )
                await self._reject(
                    event,
                    "user_cooldown",
                    silent=silent_rl,
                    remaining=remaining,
                )
                return

            group_rpm = int(self._get("rate_limit.group_rpm_limit", 10) or 0)
            if group_id and group_rpm > 0:
                limited, retry_after = self._state.check_group_rpm(group_id, group_rpm)
                if limited:
                    self._state.record_block("group_rpm")
                    logger.info(
                        f"[group_guard] 拦截群每分钟限流 ({group_rpm}/min, 剩{retry_after}s) | 群={group_id} 用户={sender_id}"
                    )
                    await self._reject(
                        event,
                        "group_rpm",
                        silent=silent_rl,
                        limit=group_rpm,
                        retry_after=retry_after,
                    )
                    return

            # 全部本地校验通过；若未开启 AI 前置审核，直接记账放行
            ai_review_enabled = bool(self._get("ai_review.enabled", True))
            review_provider_id = str(
                self._get("ai_review.provider_id", "deepseek/deepseek-flash") or ""
            ).strip()
            if not (ai_review_enabled and review_provider_id and plain_text):
                self._sanitize_context_if_enabled(req, group_id)
                self._state.record_allowed_call(sender_id, group_id, is_bypass=False)
                return

        # 8. AI 前置审核（在锁外异步调用 DeepSeek，不阻塞其他群聊请求）
        verdict, reason = await self._run_ai_review(
            plain_text,
            review_provider_id,
            group_id=group_id,
            sender_id=sender_id,
        )

        async with self._lock:
            if verdict == "block":
                self._state.record_block("ai_review")
                logger.warning(
                    f"[group_guard] DeepSeek 前置审核拦截 ({reason}) | 群={group_id} 用户={sender_id}"
                )
                await self._reject(event, "ai_review_blocked")
                return

            if verdict == "error":
                if not bool(self._get("ai_review.fail_open", False)):
                    self._state.record_block("ai_review_error")
                    logger.warning(
                        f"[group_guard] DeepSeek 审核异常且 fail_open=False，已拦截 ({reason}) | 群={group_id} 用户={sender_id}"
                    )
                    await self._reject(event, "ai_review_error")
                    return
                logger.warning(
                    f"[group_guard] DeepSeek 审核异常但 fail_open=True，放行本次请求 ({reason})"
                )

            # 审核通过后二次确认每日熔断与限流（防止并发穿透）并记账放行
            self._state.roll_day_if_needed()
            if self._state.llm_paused:
                self._state.record_block("paused")
                await self._reject(event, "paused")
                return

            daily_limit = int(self._get("rate_limit.daily_global_limit", 500) or 0)
            if daily_limit > 0 and self._state.daily_calls >= daily_limit:
                self._state.record_block("daily_circuit")
                await self._reject(event, "daily_circuit", limit=daily_limit)
                return

            self._sanitize_context_if_enabled(req, group_id)
            self._state.record_allowed_call(sender_id, group_id, is_bypass=False)

    def _sanitize_context_if_enabled(self, req: ProviderRequest, group_id: str) -> None:
        """发给主 LLM 前清洗群聊注入上下文中的敏感旁白行，防止连带触发 SAFETY。"""
        if not bool(self._get("content.sanitize_group_context", True)):
            return
        removed = sanitize_provider_request_context(
            req,
            extra_keywords=self._get("content.extra_blocked_keywords", []) or [],
            extra_regexes=self._get("content.extra_blocked_regexes", []) or [],
        )
        if removed > 0:
            logger.info(
                f"[group_guard] 已自动清洗群聊上下文中的 {removed} 条敏感旁白行 | 群={group_id}"
            )

    async def _run_ai_review(
        self,
        plain_text: str,
        provider_id: str,
        *,
        group_id: str,
        sender_id: str,
    ) -> tuple[str, str]:
        """调用指定审核模型（如 DeepSeek）前置检查文本是否擦边/越狱/违规。"""
        if self.context is None or not hasattr(self.context, "llm_generate"):
            return "error", "context_unavailable"

        timeout_sec = max(1, int(self._get("ai_review.timeout_seconds", 8) or 8))
        custom_criteria = str(self._get("ai_review.custom_criteria", "") or "")
        system_prompt, user_prompt = build_ai_review_prompts(
            plain_text,
            custom_criteria=custom_criteria,
        )

        try:
            resp = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                ),
                timeout=timeout_sec,
            )
            raw = str(getattr(resp, "completion_text", "") or "")
            verdict, reason = parse_ai_review_verdict(raw)
            if verdict == "unknown":
                logger.warning(
                    f"[group_guard] DeepSeek 审核返回非预期格式 ({reason}) | 群={group_id} 用户={sender_id}"
                )
                return "error", f"unexpected_output:{reason}"
            return verdict, reason
        except asyncio.TimeoutError:
            return "error", f"timeout({timeout_sec}s)"
        except Exception as exc:
            return "error", f"{type(exc).__name__}: {exc}"

    # ── 管理员指令组 (/guard ...) ──────────────────────────────

    @filter.command_group("guard")
    def guard(self):
        """群聊防护与保号管理指令。"""

    @guard.command("status")
    async def cmd_status(self, event: AstrMessageEvent):
        """查看今日调用/拦截统计与运行状态。"""
        if not self._is_admin(event, str(event.get_sender_id() or "")):
            yield event.plain_result("🚫 仅管理员可使用此指令。")
            return

        self._state.roll_day_if_needed()
        daily_limit = int(self._get("rate_limit.daily_global_limit", 500) or 0)
        limit_str = f"{daily_limit}" if daily_limit > 0 else "不限"
        circuit_tripped = daily_limit > 0 and self._state.daily_calls >= daily_limit

        if self._state.llm_paused:
            status_text = "⏸️ 已手动暂停"
        elif circuit_tripped:
            status_text = "🔌 已触发每日熔断（次日 0 点自动恢复）"
        else:
            status_text = "🟢 正常运行中"

        reasons = self._state.blocked_by_reason
        top_groups = sorted(
            self._state.group_daily_calls.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
        top_groups_text = (
            "\n".join(f"  - 群 {gid}: {cnt} 次" for gid, cnt in top_groups)
            if top_groups
            else "  - 暂无记录"
        )

        report = (
            f"🛡️ 群聊保号守卫统计 ({self._state.day})\n"
            f"当前状态：{status_text}\n"
            f"今日放行调用：{self._state.daily_calls} / {limit_str} 次"
            f"（白名单/管理员豁免：{self._state.admin_bypass_calls} 次）\n"
            f"今日累计拦截：{self._state.daily_blocked_total} 次\n"
            f"  - 非纯文本拦截：{reasons.get('non_text', 0)} 次\n"
            f"  - 超长文本拦截：{reasons.get('too_long', 0)} 次\n"
            f"  - 越狱/违规拦截：{reasons.get('jailbreak', 0)} 次\n"
            f"  - DeepSeek 审核拦截：{reasons.get('ai_review', 0)} 次"
            f"（异常拦截：{reasons.get('ai_review_error', 0)} 次）\n"
            f"  - 个人冷却拦截：{reasons.get('user_cooldown', 0)} 次\n"
            f"  - 群每分钟限流：{reasons.get('group_rpm', 0)} 次\n"
            f"  - 每日熔断拦截：{reasons.get('daily_circuit', 0)} 次\n"
            f"  - 手动暂停拦截：{reasons.get('paused', 0)} 次\n"
            f"今日活跃群 Top5：\n{top_groups_text}"
        )
        yield event.plain_result(report)

    @guard.command("stats")
    async def cmd_stats(self, event: AstrMessageEvent):
        """查看今日统计（status 别名）。"""
        async for result in self.cmd_status(event):
            yield result

    @guard.command("on")
    async def cmd_on(self, event: AstrMessageEvent):
        """手动开启 LLM 响应。"""
        if not self._is_admin(event, str(event.get_sender_id() or "")):
            yield event.plain_result("🚫 仅管理员可使用此指令。")
            return

        self._state.set_paused(False)
        logger.info(
            f"[group_guard] 管理员 {event.get_sender_id()} 已手动开启 LLM 响应。"
        )
        yield event.plain_result("🟢 已开启群聊 LLM 响应。")

    @guard.command("off")
    async def cmd_off(self, event: AstrMessageEvent):
        """手动暂停 LLM 响应。"""
        if not self._is_admin(event, str(event.get_sender_id() or "")):
            yield event.plain_result("🚫 仅管理员可使用此指令。")
            return

        self._state.set_paused(True)
        logger.warning(
            f"[group_guard] 管理员 {event.get_sender_id()} 已手动暂停 LLM 响应。"
        )
        yield event.plain_result("⏸️ 已暂停群聊 LLM 响应，期间不再调用 API。")

    @guard.command("reset")
    async def cmd_reset(self, event: AstrMessageEvent):
        """手动重置今日调用计数与熔断状态。"""
        if not self._is_admin(event, str(event.get_sender_id() or "")):
            yield event.plain_result("🚫 仅管理员可使用此指令。")
            return

        self._state.reset_today()
        logger.info(
            f"[group_guard] 管理员 {event.get_sender_id()} 已手动重置今日统计与熔断状态。"
        )
        yield event.plain_result("🔄 已重置今日调用统计、冷却记录与熔断状态。")

    @guard.command("help")
    async def cmd_help(self, event: AstrMessageEvent):
        """查看群聊防护指令帮助。"""
        if not self._is_admin(event, str(event.get_sender_id() or "")):
            yield event.plain_result("🚫 仅管理员可使用此指令。")
            return

        yield event.plain_result(
            "🛡️ 群聊保号守卫管理指令：\n"
            "/guard status - 查看今日调用/拦截统计与熔断状态\n"
            "/guard on     - 手动开启 LLM 响应\n"
            "/guard off    - 手动暂停 LLM 响应（紧急保号开关）\n"
            "/guard reset  - 手动重置今日计数与熔断状态"
        )

    # ── 内部工具方法 ────────────────────────────────────────────

    async def _reject(
        self,
        event: AstrMessageEvent,
        message_key: str,
        *,
        silent: bool = False,
        **kwargs: Any,
    ) -> None:
        """拦截 LLM 请求，并按配置决定是否发送提示语。"""
        event.stop_event()
        if silent:
            return
        if bool(self._get("guard.silent_when_not_mentioned", True)) and not self._is_explicitly_addressed(event):
            return

        template = str(self._get(f"message.{message_key}", "") or "")
        if not template:
            return
        try:
            text = template.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            text = template
        await event.send(MessageChain([Plain(text)]))

    @staticmethod
    def _is_explicitly_addressed(event: AstrMessageEvent) -> bool:
        """判断消息是否为私聊，或在群聊中主动 @机器人 / 引用回复机器人。"""
        group_id = str(event.get_group_id() or "")
        if not group_id:
            return True

        self_id = str(getattr(event, "get_self_id", lambda: "")() or "")
        components = getattr(getattr(event, "message_obj", None), "message", None) or []
        for comp in components:
            comp_type = getattr(comp, "type", None)
            type_name = getattr(comp_type, "value", None) or (
                comp_type if isinstance(comp_type, str) else comp.__class__.__name__
            )
            if type_name == "At" and self_id and str(getattr(comp, "qq", "")) == self_id:
                return True
            if (
                type_name == "Reply"
                and self_id
                and str(getattr(comp, "sender_id", "")) == self_id
            ):
                return True
        return False

    def _get(self, path: str, default: Any = None) -> Any:
        current: Any = self.config
        for key in path.split("."):
            if not isinstance(current, dict) or key not in current:
                return default
            current = current[key]
        return default if current is None else current

    @staticmethod
    def _str_set(items: Any) -> set[str]:
        if not items:
            return set()
        return {str(item).strip() for item in items if str(item).strip()}

    @staticmethod
    def _group_keys(platform: str, group_id: str) -> set[str]:
        if not group_id:
            return set()
        keys = {group_id}
        if platform:
            keys.add(f"{platform}:{group_id}")
            keys.add(f"{platform}:GroupMessage:{group_id}")
        return keys

    def _is_admin(self, event: AstrMessageEvent, sender_id: str) -> bool:
        if bool(getattr(event, "is_admin", lambda: False)()):
            return True
        admins = self._str_set(self._get("guard.admin_users", []))
        return bool(sender_id) and sender_id in admins

    def _is_whitelisted_or_bypass(
        self,
        event: AstrMessageEvent,
        sender_id: str,
    ) -> bool:
        whitelist_users = self._str_set(self._get("guard.whitelist_users", []))
        if sender_id and sender_id in whitelist_users:
            return True
        if bool(self._get("guard.admin_bypass", True)) and self._is_admin(
            event, sender_id
        ):
            return True
        return False

    def _resolve_state_path(self) -> Path:
        try:
            base = Path(StarTools.get_data_dir(PLUGIN_NAME))
        except Exception:
            base = Path(__file__).resolve().parents[2] / "plugin_data" / PLUGIN_NAME
        base.mkdir(parents=True, exist_ok=True)
        return base / "usage_state.json"
