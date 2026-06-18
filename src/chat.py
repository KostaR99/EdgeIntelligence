#!/usr/bin/env python3
import argparse
import sys
import threading
from functools import partial
from pathlib import Path
from textwrap import wrap
from typing import TYPE_CHECKING

from prompt_toolkit.application import Application
from prompt_toolkit.application.current import get_app_or_none
from prompt_toolkit.eventloop.utils import call_soon_threadsafe
from prompt_toolkit.filters import has_focus
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Dimension as D
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit, VSplit, VerticalAlign, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.scrollable_pane import ScrollablePane
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Box, TextArea

if TYPE_CHECKING:
    from skills import Skill

QUIT_WORDS = frozenset({"quit", "exit"})
ROUNDED = "╭", "╮", "╰", "╯", "─", "│"
INPUT_BORDER_ROWS = 2  # top + bottom of rounded_frame
STYLE = Style.from_dict(
    {
        "output": "",
        "input-frame": "",
        "input-frame.border": "fg:ansibrightblack",
        "user-border": "fg:#93c572",
        "response-border": "fg:#87cefa",
        "hint": "fg:ansibrightblack",
        "error": "fg:ansired",
    }
)


def rounded_frame(
    body,
    *,
    height: D | None = None,
    title: str = "",
    style: str = "class:input-frame",
):
    tl, tr, bl, br, h, v = ROUNDED
    fill = partial(Window, style="class:input-frame.border")
    label = f" {title} " if title else ""
    top = [fill(width=1, height=1, char=tl)]
    if label:
        top.append(
            Window(
                content=FormattedTextControl(label),
                width=D.exact(len(label)),
                height=D.exact(1),
                style="class:input-frame.border",
            )
        )
    top.extend([fill(char=h), fill(width=1, height=1, char=tr)])
    return HSplit(
        [
            VSplit(top, height=D.exact(1)),
            VSplit([fill(width=1, char=v), body, fill(width=1, char=v)], padding=0),
            VSplit(
                [
                    fill(width=1, height=1, char=bl),
                    fill(char=h),
                    fill(width=1, height=1, char=br),
                ],
                height=D.exact(1),
            ),
        ],
        height=height,
        style=style,
    )


def _prompt_line(text: str = "", *, read_only: bool = False, focus_on_click: bool = False) -> TextArea:
    return TextArea(
        text=text,
        read_only=read_only,
        focusable=not read_only,
        multiline=False,
        wrap_lines=False,
        height=D.exact(1),
        focus_on_click=focus_on_click,
    )


def _output_window(title: str, text, border_style: str) -> Window:
    return Window(
        content=FormattedTextControl(lambda: _box_fragments(title, text, border_style)),
        dont_extend_height=True,
        wrap_lines=False,
        style="class:output",
    )


def _framed_message(title: str, text, border_style: str = "user-border") -> Window:
    return _output_window(title, text, border_style)


def _plain_output(text) -> Window:
    return Window(
        content=FormattedTextControl(lambda: _value(text)),
        dont_extend_height=True,
        wrap_lines=True,
        style="class:output",
    )


def _box_width() -> int:
    app = get_app_or_none()
    return max(8, (app.output.get_size().columns - 1) if app else 80)


def _value(text) -> str:
    return str(text() if callable(text) else text)


def _wrapped_lines(text, width: int) -> list[str]:
    lines = _value(text).splitlines() or [""]
    return [
        part
        for line in lines
        for part in (wrap(line, width=width, replace_whitespace=False) or [""])
    ]


def _box_fragments(title: str, text, border_style: str) -> list[tuple[str, str]]:
    width = _box_width()
    content_width = width - 4
    label = (f" {title} " if title else "")[: width - 2]
    border = f"class:{border_style}"
    top = f"{ROUNDED[0]}{label}{ROUNDED[4] * (width - len(label) - 2)}{ROUNDED[1]}"
    bottom = f"{ROUNDED[2]}{ROUNDED[4] * (width - 2)}{ROUNDED[3]}"
    fragments = [(border, top), ("", "\n")]
    fragments.extend(
        [
            (border, f"{ROUNDED[5]} "),
            ("", " " * content_width),
            (border, f" {ROUNDED[5]}"),
            ("", "\n"),
        ]
    )
    for line in _wrapped_lines(text, content_width):
        fragments.extend(
            [
                (border, f"{ROUNDED[5]} "),
                ("", line.ljust(content_width)),
                (border, f" {ROUNDED[5]}"),
                ("", "\n"),
            ]
        )
    fragments.append((border, bottom))
    return fragments


class FeedScrollPane(ScrollablePane):
    """ScrollablePane with mouse-wheel support (not built into prompt_toolkit)."""

    def __init__(self, content, *, on_scroll, **kwargs):
        super().__init__(content, **kwargs)
        self._on_scroll = on_scroll

    def write_to_screen(
        self,
        screen,
        mouse_handlers,
        write_position,
        parent_style,
        erase_bg,
        z_index,
    ) -> None:
        super().write_to_screen(
            screen,
            mouse_handlers,
            write_position,
            parent_style,
            erase_bg,
            z_index,
        )

        def mouse_handler(event: MouseEvent):
            if event.event_type == MouseEventType.SCROLL_DOWN:
                self._on_scroll(3)
                return None
            if event.event_type == MouseEventType.SCROLL_UP:
                self._on_scroll(-3)
                return None
            return NotImplemented

        mouse_handlers.set_mouse_handler_for_range(
            write_position.xpos,
            write_position.xpos + write_position.width,
            write_position.ypos,
            write_position.ypos + write_position.height,
            mouse_handler,
        )


class ChatUI:
    def __init__(self, skill: "Skill"):
        self.skill = skill
        self._generating = False
        self._reply_parts: list[str] | None = None
        self._pinned_bottom = True

        self.feed = HSplit([], align=VerticalAlign.TOP)
        self.scroll = FeedScrollPane(
            self.feed,
            height=D(weight=1),
            on_scroll=self._scroll_by,
        )

        self.input = _prompt_line(focus_on_click=True)
        self.input.control.key_bindings = self._input_key_bindings()
        self.hint = Window(
            height=D.exact(1),
            dont_extend_height=True,
            content=FormattedTextControl(
                text="  Enter send · PgUp/PgDn scroll · quit / exit stop"
            ),
            style="class:hint",
        )
        self.input_frame = rounded_frame(
            Box(self.input.window, padding_left=1, padding_right=1),
            height=D.exact(1 + INPUT_BORDER_ROWS),
            title="Message",
        )
        self.app = Application(
            layout=Layout(HSplit([self.scroll, self.input_frame, self.hint])),
            key_bindings=self._key_bindings(),
            style=STYLE,
            full_screen=True,
            mouse_support=True,
        )

    def _on_ui(self, fn) -> None:
        loop = self.app.loop
        if loop is None or loop.is_closed():
            fn()
        else:
            call_soon_threadsafe(fn, loop=loop)

    def _scroll_metrics(self) -> tuple[int, int]:
        size = self.app.output.get_size()
        columns = max(1, size.columns - 1)
        if self.scroll.show_scrollbar():
            columns -= 1
        content_height = (
            self.feed.preferred_height(columns, self.scroll.max_available_height).preferred
            or 0
        )
        visible_height = max(1, size.rows - (1 + INPUT_BORDER_ROWS) - 1)
        return content_height, visible_height

    def _max_scroll(self) -> int:
        content_height, visible_height = self._scroll_metrics()
        return max(0, content_height - visible_height)

    def _apply_scroll(self, position: int) -> None:
        max_scroll = self._max_scroll()
        self.scroll.vertical_scroll = max(0, min(max_scroll, position))
        self._pinned_bottom = self.scroll.vertical_scroll >= max_scroll
        self.app.invalidate()

    def _scroll_by(self, delta: int) -> None:
        self._apply_scroll(self.scroll.vertical_scroll + delta)

    def _scroll_end(self) -> None:
        if self._pinned_bottom:
            self._apply_scroll(self._max_scroll())

    def _input_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        focused = has_focus(self.input.buffer)

        @kb.add("enter", eager=True, filter=focused)
        @kb.add("c-m", eager=True, filter=focused)
        def _enter(_event):
            self._handle_submit()

        return kb

    def _focus_input(self) -> None:
        self.app.layout.focus(self.input.window)

    def _key_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("c-c", eager=True)
        def _quit(event):
            event.app.exit()

        @kb.add("pageup", eager=True)
        def _page_up(_event):
            _, visible = self._scroll_metrics()
            self._scroll_by(-visible)

        @kb.add("pagedown", eager=True)
        def _page_down(_event):
            _, visible = self._scroll_metrics()
            self._scroll_by(visible)

        return kb

    def _handle_submit(self) -> None:
        if self._generating:
            return
        text = self.input.buffer.text.strip()
        if not text or text.lower() in QUIT_WORDS:
            self.app.exit()
            return
        if not self.skill.can_process_prompt(text):
            self._reply_parts = None
            self._append_output(
                f"[error]Prompt too long (max {self.skill.max_input_size} tokens)."
            )
            return
        self.input.buffer.reset()
        self._add_user_message(text)
        self._reply_parts = None
        self._generating = True
        threading.Thread(target=self._generate, args=(text,), daemon=True).start()

    def _add_user_message(self, text: str) -> None:
        def go():
            self.feed.children.append(_framed_message("User", text))
            self._scroll_end()
            self.app.invalidate()

        self._on_ui(go)

    def _append_output(self, text: str) -> None:
        def go():
            if self._reply_parts is None:
                self._reply_parts = []
                parts = self._reply_parts
                self.feed.children.append(
                    _framed_message(
                        "Assistant",
                        lambda: "".join(parts),
                        "response-border",
                    )
                )
            self._reply_parts.append(text)
            self._scroll_end()
            self.app.invalidate()

        self._on_ui(go)

    def _generate(self, prompt: str) -> None:
        try:
            for chunk in self.skill.stream(prompt):
                self._append_output(chunk.text)
        except Exception as exc:
            self._append_output(f"[error]{exc}")
        finally:

            def done():
                self._generating = False
                self._focus_input()

            self._on_ui(done)

    def run(self, welcome: str) -> None:
        self.feed.children.append(_plain_output(welcome.rstrip()))
        self._focus_input()
        self.app.run()


def _check_layout() -> None:
    def rendered_line(window: Window, line: int = 0) -> str:
        return "".join(
            fragment[1]
            for fragment in window.content.create_content(80, None).get_line(line)
        )

    h = ROUNDED[4]
    assert f"{ROUNDED[0]}{h * 48}{ROUNDED[1]}" == "╭" + "─" * 48 + "╮"
    feed = HSplit([])
    feed.children.append(_framed_message("User", "hello"))
    feed.children.append(_framed_message("Assistant", "world", "response-border"))
    assert len(feed.children) == 2
    user = _framed_message("User", "hello")
    response = _framed_message("Assistant", "world", "response-border")
    one_line = user.preferred_height(80, 100)
    two_lines = _framed_message("User", "a\nb").preferred_height(80, 100)
    response_line = response.preferred_height(
        80,
        100,
    )
    assert one_line.preferred == one_line.max == 4
    assert two_lines.preferred == two_lines.max == 5
    assert response_line.preferred == response_line.max == 4
    assert rendered_line(user).startswith("╭ User ")
    assert rendered_line(response).startswith("╭ Assistant ")
    ui = ChatUI(type("DummyModel", (), {})())
    assert ui.feed.align is VerticalAlign.TOP
    ui.feed.children.append(_framed_message("User", "hello"))
    ui._scroll_end()
    assert ui.scroll.vertical_scroll < 1000
    ui._append_output("first")
    first = ui.feed.children[-1]
    ui._reply_parts = None
    ui._append_output("second")
    second = ui.feed.children[-1]
    assert "first" in rendered_line(first, 2)
    assert "second" in rendered_line(second, 2)


def _check_skills() -> None:
    text = (Path(__file__).parent / "skills.py").read_text()
    assert "class ProofreadSkill(Skill):" in text
    assert "def __init__(self, model: MLXModel, system_prompt:" in text
    assert '"proofread": ProofreadSkill' in text


def main() -> None:
    from model import MLXModel
    from skills import SKILLS, Skill

    parser = argparse.ArgumentParser(
        description="Chat with a local MLX model. Each message is stateless (no history)."
    )
    parser.add_argument(
        "--model-path",
        default=".models/mlx-community--Qwen2.5-0.5B-Instruct-4bit",
        help="Path to a downloaded MLX model directory",
    )
    parser.add_argument("--skill", choices=sorted(SKILLS), help="Skill to run")
    parser.add_argument("--system", default="", help="System prompt (plain chat only, ignored with --skill)")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.is_dir():
        sys.exit(f"Model not found: {model_path}")

    print(f"Loading {model_path}...", flush=True)
    model = MLXModel(str(model_path))
    if args.skill:
        skill = SKILLS[args.skill](model)
        welcome = f"Ready ({args.skill}). Each message is independent — no chat history is kept.\n"
    else:
        skill = Skill(model, system_prompt=args.system)
        welcome = "Ready. Each message is independent — no chat history is kept.\n"
    ChatUI(skill).run(welcome)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check-layout":
        _check_layout()
    elif len(sys.argv) > 1 and sys.argv[1] == "--check-skills":
        _check_skills()
    else:
        main()
