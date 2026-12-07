"""MobileGym browser-simulator driver.

MobileGym has no HTTP control API: the nginx gateway on :4180 serves the
static simulator SPA and ``/api/gw/*`` is only a CORS proxy. Every device verb
is therefore executed in-process against ``bench_env.env.mobile_gym.MobileGymEnv``,
which drives the page through Playwright ``page.evaluate()`` of the
``window.__SIM__`` / ``__SIM_INPUT__`` globals.

``bench_env`` lives outside this repository (in ``mobilegym/``) and is imported
lazily so that importing this module never requires Playwright or a PYTHONPATH.
The benchmark runner owns the env lifecycle (``start``/``wait_ready``/``close``)
and injects it here.

Coordinates: the driver receives absolute screenshot pixels (1080x2400 at
device_scale_factor=3), which is exactly the ``physical`` coordinate space
``MobileGymEnv`` expects. Do not rescale here -- mobilerun's ``UIState`` already
converted the agent's 0-1000 grid into native pixels.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from mobilerun_core_local.driver.base import DeviceDriver, unsupported

from mobilerun.tools.driver.mobile_gym_dom import build_dom_tree

logger = logging.getLogger("mobilerun")

# ``device.control_backend`` value selecting this driver; the simulator URL
# travels in ``device.serial`` (mirrors android-world / mobile-world).
MOBILE_GYM_CONNECTION = "mobile-gym"
MOBILE_GYM_DEFAULT_URL = "https://localhost:4180"

#: Capture format for the native frame. PNG is the default now that the
#: planner consumes the frame *unchanged*: JPEG q80 artifacts land directly on
#: the small text it has to read (prices, percentages, timestamps). The frame
#: is already at the simulator's physical resolution (360x800 CSS x DPR 3 =
#: 1080x2400); compression is the only remaining loss. PNG is ~3x the bytes of
#: q80 (445 KB vs 137 KB on a real frame), which is negligible over localhost.
#: The executor still downsamples and re-encodes within its own limits, so it
#: benefits only through a cleaner source.
MOBILEGYM_SCREENSHOT_FORMAT = os.environ.get(
    "MOBILEGYM_SCREENSHOT_FORMAT", "png"
).strip().lower()
MOBILEGYM_SCREENSHOT_QUALITY = int(
    os.environ.get("MOBILEGYM_SCREENSHOT_QUALITY", "95")
)

# Task catalogue defaults shared by the runbench runner and the env backend.
MOBILE_GYM_DEFAULT_MAX_STEPS = 30
#: MobileGym's official step budgets (``bench_env.config.DIFFICULTY_MAX_STEPS``).
#: A task's explicit ``max_steps`` wins; otherwise the budget follows difficulty.
MOBILE_GYM_DIFFICULTY_MAX_STEPS = {
    "L1": 15,
    "L2": 30,
    "L3": 45,
    "L4": 60,
}
MOBILE_GYM_TASK_MAX_STEPS_ALLOWED = frozenset(
    MOBILE_GYM_DIFFICULTY_MAX_STEPS.values()
)
#: Grounded answer-sheet tasks get extra steps to open the sheet and submit.
MOBILE_GYM_ANSWER_SHEET_BONUS = 15
MOBILE_GYM_DIFFICULTY_MAP = {
    "L1": "easy",
    "L2": "medium",
    "L3": "hard",
    "L4": "hard",
}

_BENCH_ENV_HINT = (
    "MobileGym support requires the 'bench_env' package from the mobilegym "
    "repository on PYTHONPATH (e.g. export PYTHONPATH=/path/to/mobilegym), "
    "plus Playwright: install the 'mobilegym' extra and run "
    "`playwright install chromium`."
)


def load_bench_env() -> SimpleNamespace:
    """Import the optional ``bench_env`` API with an actionable error."""
    try:
        import bench_env  # noqa: F401
        from bench_env.config import DIFFICULTY_MAX_STEPS, TASK_MAX_STEPS_ALLOWED
        from bench_env.env.mobile_gym import MobileGymEnv
        from bench_env.runner.base import Controller, Evaluator, ExecutionResult
        from bench_env.splits import base_task_id, resolve_split
        from bench_env.task.registry import TaskRegistry
    except ImportError as exc:
        raise ImportError(_BENCH_ENV_HINT) from exc
    return SimpleNamespace(
        MobileGymEnv=MobileGymEnv,
        Controller=Controller,
        Evaluator=Evaluator,
        ExecutionResult=ExecutionResult,
        base_task_id=base_task_id,
        resolve_split=resolve_split,
        TaskRegistry=TaskRegistry,
        DIFFICULTY_MAX_STEPS=DIFFICULTY_MAX_STEPS,
        TASK_MAX_STEPS_ALLOWED=TASK_MAX_STEPS_ALLOWED,
    )


def max_steps_for_task(task: Any, *, be: Any = None) -> int:
    """The official MobileGym step budget for one task.

    Mirrors ``bench_env.config.RunnerConfig.get_max_steps``: an explicit
    ``task.max_steps`` wins; otherwise the budget follows ``task.difficulty``
    (L1=15, L2=30, L3=45, L4=60) and grounded answer-sheet tasks get +15.
    """
    difficulty_map = getattr(
        be, "DIFFICULTY_MAX_STEPS", MOBILE_GYM_DIFFICULTY_MAX_STEPS
    )
    allowed = getattr(
        be, "TASK_MAX_STEPS_ALLOWED", MOBILE_GYM_TASK_MAX_STEPS_ALLOWED
    )
    explicit = getattr(task, "max_steps", None)
    if explicit is not None:
        if (
            not isinstance(explicit, int)
            or isinstance(explicit, bool)
            or explicit not in allowed
        ):
            task_id = getattr(task, "id", None) or task.__class__.__name__
            raise ValueError(
                f"{task_id}.max_steps must be one of "
                f"{sorted(allowed)}; got {explicit!r}"
            )
        steps = int(explicit)
    else:
        difficulty = getattr(task, "difficulty", None)
        steps = int(difficulty_map.get(difficulty, MOBILE_GYM_DEFAULT_MAX_STEPS))
    # The official ``get_max_steps`` applies the grounded answer-sheet bonus
    # on top of an explicit task budget as well.
    if getattr(task, "answer_fields", None):
        steps += MOBILE_GYM_ANSWER_SHEET_BONUS
    return steps


async def wait_for_sim(page: Any, timeout: float = 60.0) -> None:
    """Poll ``window.__SIM__.getState`` until the simulator is initialized."""
    deadline = time.monotonic() + max(1.0, timeout)
    while True:
        try:
            ready = await page.evaluate(
                "() => Boolean(window.__SIM__ && "
                "typeof window.__SIM__.getState === 'function' && "
                "window.__SIM__.getState())"
            )
            if ready:
                return
        except Exception:  # noqa: BLE001 - page still loading
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"MobileGym simulator did not become ready within {timeout:.0f}s"
            )
        await asyncio.sleep(0.5)


def discover_tasks(
    be: SimpleNamespace,
    *,
    split_ids: Optional[set] = None,
    registry: Any = None,
) -> Tuple[List[Any], Dict[str, Dict[str, Any]]]:
    """Discover tasks, apply an optional split, and build runner metadata.

    The returned task instances are for metadata only; callers that prepare
    episodes must create a fresh instance (``TaskRegistry.create_task``) so
    ``Controller.setup``'s mutations (e.g. the grounded answer-sheet hint on
    ``task.task_name``) do not accumulate.
    """
    registry = registry or be.TaskRegistry()
    discovered = registry.discover_all()
    if split_ids is not None:
        discovered = [t for t in discovered if be.base_task_id(t.id) in split_ids]

    metadata: Dict[str, Dict[str, Any]] = {
        task.id: {
            "difficulty": MOBILE_GYM_DIFFICULTY_MAP.get(
                str(getattr(task, "difficulty", "")), ""
            ),
            "max_steps": max_steps_for_task(task, be=be),
            "apps": ",".join(getattr(task, "apps", []) or []),
        }
        for task in discovered
    }
    return discovered, metadata


def resolve_app_identifier(env: Any, name: str) -> str:
    """Map a MobileGym app label (Chinese/English) to its app id.

    ``harness.actions._resolve_package`` only knows installed package ids; it
    does not know ``APP_NAME_MAP`` labels such as ``微信``. Translating before
    the generic action dispatch keeps ``open_app`` working on the harness path.
    """
    app = str(name or "").strip()
    if not app:
        return app
    name_map = getattr(env, "APP_NAME_MAP", {}) or {}
    if app in name_map:
        return str(name_map[app])
    lowered = {str(k).strip().lower(): str(v) for k, v in name_map.items()}
    return lowered.get(app.lower(), app)

# The simulator only exposes three system buttons. ``press_key_code`` maps the
# matching Android keycodes onto them.
_NAV_BUTTONS = {"back": "BACK", "home": "HOME", "enter": "ENTER"}
_KEYCODE_TO_BUTTON = {"4": "back", "3": "home", "66": "enter"}

# ``long_press`` in the agent toolset is routed through a same-point swipe with
# a 1000 ms duration; anything shorter is a regular swipe.
_LONG_PRESS_MIN_MS = 800


def validate_mobile_gym_url(url: str) -> str:
    """Validate and normalize a MobileGym simulator base URL."""
    normalized = url.rstrip("/")
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            "mobile-gym device must be the simulator URL, "
            "e.g. https://localhost:4180"
        )
    return normalized


class MobileGymBrowserDriver(DeviceDriver):
    """DeviceDriver facade over an in-process ``MobileGymEnv``.

    The simulator is a React DOM app. By default it is vision-only and
    ``get_ui_tree`` returns an empty portal-shaped stub; with
    ``dom_tree=True`` it synthesises a portal-shaped tree from the rendered
    DOM (see :mod:`mobilerun.tools.driver.mobile_gym_dom`).
    """

    platform = "Android"

    supported = {
        "tap",
        "swipe",
        "drag",
        "input_text",
        "press_button",
        "press_key_code",
        "start_app",
        "get_apps",
        "list_packages",
        "screenshot",
        "get_ui_tree",
    }
    supported_buttons = set(_NAV_BUTTONS)

    def __init__(self, env: Any, dom_tree: bool = False) -> None:
        self.env = env
        self.dom_tree = bool(dom_tree)
        self._answer: str = ""
        self._connected = False

    def attach_env(self, env: Any) -> None:
        """Attach a started env when the caller owns its lifecycle."""
        self.env = env
        self._connected = False

    # -- lifecycle ---------------------------------------------------------

    async def connect(self) -> None:
        if self._connected:
            return
        if self.env is None:
            raise ConnectionError("MobileGymBrowserDriver has no env attached")
        self._connected = True
        logger.info("MobileGym browser driver attached to %s", self.env.url)

    async def ensure_connected(self) -> None:
        if not self._connected:
            await self.connect()

    async def close(self) -> None:
        """Detach only; the runner owns the env/browser lifecycle."""
        self._connected = False

    # -- bench_env bridge ---------------------------------------------------

    @staticmethod
    def _make_action(action_type: str, data: Dict[str, Any]) -> Any:
        """Build a ``bench_env`` Action lazily (optional cross-repo import)."""
        from bench_env.env.base import Action, ActionType

        return Action(ActionType(action_type), data)

    async def _step(self, action_type: str, data: Dict[str, Any]) -> None:
        await self.ensure_connected()
        await self.env.step(self._make_action(action_type, data))

    # -- input actions ------------------------------------------------------

    async def tap(self, x: int, y: int) -> None:
        await self._step("CLICK", {"point": [int(x), int(y)]})

    async def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: float = 1000,
    ) -> None:
        p1, p2 = [int(x1), int(y1)], [int(x2), int(y2)]
        if p1 == p2 and duration_ms >= _LONG_PRESS_MIN_MS:
            await self._step("LONG_PRESS", {"point": p1, "duration": int(duration_ms)})
            return
        await self._step(
            "SWIPE",
            {"point1": p1, "point2": p2, "duration": int(duration_ms)},
        )

    async def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: float = 3.0,
    ) -> None:
        await self._step(
            "DRAG",
            {
                "point1": [int(x1), int(y1)],
                "point2": [int(x2), int(y2)],
                "duration": int(duration * 1000),
            },
        )

    async def input_text(
        self,
        text: str,
        clear: bool = False,
        stealth: bool = False,
        wpm: int = 0,
    ) -> bool:
        await self._step("TYPE", {"value": str(text), "clear": bool(clear)})
        return True

    async def press_button(self, button: str) -> None:
        button_lower = str(button or "").strip().lower()
        if button_lower not in self.supported_buttons:
            raise ValueError(
                f"Button '{button}' not supported. "
                f"Supported: {', '.join(sorted(self.supported_buttons))}"
            )
        await self._step(_NAV_BUTTONS[button_lower], {})

    async def press_key_code(self, key_code: int) -> None:
        button = _KEYCODE_TO_BUTTON.get(str(int(key_code)))
        if button is None:
            raise ValueError(
                f"Key code {key_code} is not supported by MobileGym "
                "(only back=4, home=3, enter=66)."
            )
        await self.press_button(button)

    # -- app management -----------------------------------------------------

    async def start_app(self, package: str, activity: Optional[str] = None) -> str:
        identifier = str(package or "").strip()
        # AwakeHandler -> env._open_app() resolves both appIds and the Chinese /
        # English names in APP_NAME_MAP, so pass the identifier through as-is.
        # It resolves silently: an unknown name is skipped without an error,
        # so validate here to avoid reporting success for a no-op launch.
        name_map: Dict[str, str] = getattr(self.env, "APP_NAME_MAP", {}) or {}
        known = {str(k).lower() for k in name_map} | {
            str(v).lower() for v in name_map.values()
        }
        if identifier and identifier.lower() not in known:
            return (
                f"Failed to start '{identifier}': not a known MobileGym app. "
                "Open it from the home screen instead."
            )
        await self._step("AWAKE", {"value": identifier})
        return f"Started {identifier}"

    async def get_apps(self, include_system: bool = True) -> List[Dict[str, str]]:
        name_map: Dict[str, str] = getattr(self.env, "APP_NAME_MAP", {}) or {}
        seen: Dict[str, str] = {}
        for label, app_id in name_map.items():
            seen.setdefault(app_id, label)
        return [
            {"package": app_id, "label": label}
            for app_id, label in sorted(seen.items())
        ]

    async def list_packages(self, include_system: bool = False) -> List[str]:
        return [entry["package"] for entry in await self.get_apps()]

    @unsupported("MobileGym simulator cannot force-stop an app")
    async def stop_app(self, package: str) -> str: ...

    @unsupported("MobileGym simulator cannot install APKs")
    async def install_app(self, path: str, **kwargs: Any) -> str: ...

    # -- state / observation ------------------------------------------------

    async def screenshot(self, hide_overlay: bool = True) -> bytes:
        """Return the simulator's native frame (1080x2400).

        PNG by default, so the planner's passthrough image carries no
        compression artifacts; ``MOBILEGYM_SCREENSHOT_FORMAT=jpeg`` restores
        the old behavior for an A/B.
        """
        await self.ensure_connected()
        if MOBILEGYM_SCREENSHOT_FORMAT in ("jpeg", "jpg"):
            return await self.env.page.screenshot(
                type="jpeg", quality=MOBILEGYM_SCREENSHOT_QUALITY
            )
        return await self.env.page.screenshot(type="png")

    def _portal_stub(self) -> Dict[str, Any]:
        """The vision-only state: no accessibility tree."""
        width, height = 1080, 2400
        get_size = getattr(self.env, "get_device_size", None)
        if get_size is not None:
            try:
                width, height = get_size()
            except Exception as exc:  # noqa: BLE001 - best effort
                logger.debug("get_device_size failed: %s", exc)
        return {
            "a11y_tree": {"children": [], "className": "", "boundsInScreen": {}},
            "device_context": {"screen_bounds": {"width": width, "height": height}},
            "phone_state": {},
        }

    async def get_ui_tree(self) -> Dict[str, Any]:
        """Portal tree from the DOM when opted in, else the empty stub."""
        if not self.dom_tree:
            return self._portal_stub()
        await self.ensure_connected()
        width, height = 1080, 2400
        get_size = getattr(self.env, "get_device_size", None)
        if get_size is not None:
            try:
                width, height = get_size()
            except Exception as exc:  # noqa: BLE001 - best effort
                logger.debug("get_device_size failed: %s", exc)
        try:
            return await build_dom_tree(
                self.env.page,
                physical_size=(int(width), int(height)),
                dpr=float(getattr(self.env, "dpr", 3.0)),
            )
        except Exception as exc:  # noqa: BLE001 - observation must not fail
            logger.warning(
                "MobileGym DOM tree extraction failed; returning an empty tree: %s",
                exc,
            )
            return self._portal_stub()

    async def get_date(self) -> str:
        """The simulator's virtual clock as ``YYYY-MM-DDTHH:MM:SS``.

        MobileGym runs on a synthetic date (the OS state's ``os.time``), so
        the real host clock must not be used for date-sensitive prompts.
        """
        await self.ensure_connected()
        try:
            state = await self.env.get_state()
            os_state = (state or {}).get("os") or {}
            ts = os_state.get("time")
            if isinstance(ts, dict):
                ts = ts.get("timestamp")
            if not isinstance(ts, (int, float)) or ts <= 0:
                raise NotImplementedError("no os.time in MobileGym state")
            from datetime import datetime, timezone

            return datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
        except NotImplementedError:
            raise
        except Exception as exc:  # noqa: BLE001 - caller falls back to ""
            raise NotImplementedError(f"MobileGym get_date failed: {exc}") from exc

    # -- scoring side -------------------------------------------------------

    async def submit_answer(self, text: str) -> None:
        """Store the answer for the grounded judge.

        Not a ``DeviceDriver`` verb -- same scoring-side hook as
        ``MobileWorldHttpDriver.submit_answer``. Grounded mode reads the
        AnswerSheet app state instead, but keeping the text answer lets the
        runner populate ``ExecutionResult.agent_answer`` for text-mode tasks.
        """
        self._answer = str(text)
