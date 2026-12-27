"""Rich UI utilities for progress tracking and logging."""

from __future__ import annotations

import functools
import logging
import os
import re
import time
from typing import Callable, TypeVar

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TextColumn,
)
from rich.text import Text

# Global console for consistent output
console = Console()

# Configure Rich Logger
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False, console=console)],
)
logger = logging.getLogger("trop_nwm")
logger.setLevel(logging.INFO)

# Suppress noisy third-party debug logs
for lib in ["eccodes", "cfgrib", "matplotlib", "PIL"]:
    logging.getLogger(lib).setLevel(logging.WARNING)


F = TypeVar("F", bound=Callable)


# ============================================================================
# Progress Mode Configuration
# ============================================================================
class ProgressMode:
    """Configuration for progress display mode.
    
    Modes:
        - 'rich': Use rich Progress with spinners and bars (default, prettier but may conflict)
        - 'simple': Use logger.info for progress (compatible with other frameworks)
    
    Set via environment variable or code:
        export TROP_NWM_PROGRESS_MODE=simple
        # or in Python:
        from trop_nwm.log_utils import set_progress_mode
        set_progress_mode('simple')
    """
    _mode = os.getenv("TROP_NWM_PROGRESS_MODE", "rich").lower()

    @classmethod
    def get(cls) -> str:
        """Get current progress mode."""
        return cls._mode

    @classmethod
    def set(cls, mode: str) -> None:
        """Set progress mode ('rich' or 'simple')."""
        if mode not in ("rich", "simple"):
            raise ValueError(f"Invalid mode: {mode}. Must be 'rich' or 'simple'")
        cls._mode = mode

    @classmethod
    def is_rich(cls) -> bool:
        """Check if using rich progress mode."""
        return cls._mode == "rich"


def set_progress_mode(mode: str) -> None:
    """Set progress display mode.

    Parameters
    ----------
    mode : str
        ``'rich'`` for fancy progress bars, ``'simple'`` for logger.info output.
    """
    ProgressMode.set(mode)


class SimpleTimeElapsedColumn(ProgressColumn):
    """Renders time elapsed as [x.x s]."""

    def render(self, task) -> Text:
        elapsed = task.elapsed
        if elapsed is None:
            return Text("-", style="bold gold1")
        return Text(f"[{elapsed:.1f} s]", style="bold gold1")


def track_step(description: str) -> Callable[[F], F]:
    """Decorator to display progress during method execution.
    
    Uses rich Progress in 'rich' mode, only completion message in 'simple' mode.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            desc_markup = description
            ordinal = ""
            rest = description
            match = re.match(r"^(\d+/\d+)(.*)", description)
            if match:
                ordinal, rest = match.groups()
                desc_markup = f"[bold gold1]{ordinal}[/]{rest}"

            if ProgressMode.is_rich():
                # Rich mode: use Progress with spinner
                progress = Progress(
                    SpinnerColumn(style="bold gold1"),
                    TextColumn("[progress.description]{task.description}"),
                    SimpleTimeElapsedColumn(),
                    transient=True,
                )
                progress.add_task(desc_markup, total=None)
                with progress:
                    result = func(*args, **kwargs)
            else:
                # Simple mode: no spinner, just execute
                result = func(*args, **kwargs)
            
            # Both modes: show completion message
            elapsed = time.perf_counter() - t0
            if ordinal:
                console.print(
                    f"[bold blue]* {ordinal}[/]{rest} [bold blue][{elapsed:.1f} s][/]"
                )
            else:
                console.print(
                    f"[bold blue]*[/] {description} [bold blue][{elapsed:.1f} s][/]"
                )

            return result

        return wrapper  # type: ignore

    return decorator
