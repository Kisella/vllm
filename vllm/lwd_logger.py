# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight logger independent of the global VLLM_LOGGING_LEVEL.

Provides `lwd_logger`, a drop-in replacement for `vllm.logger.logger` whose
level is controlled by VLLM_LWD_LOG_LEVEL instead of VLLM_LOGGING_LEVEL. It
uses the same line layout as the vLLM logger.

`lwd_file_logger` selects individual records for the file log: a call site that
uses it gets the record in the file, while `lwd_logger` keeps only its WARNING
records there. Its console follows VLLM_LWD_LOG_LEVEL like `lwd_logger`; the
file keeps these records whatever the console shows.
"""

import logging
import sys

from vllm import envs
from vllm.logging_utils import ColoredFormatter, NewLineFormatter

_FORMAT = (
    f"{envs.VLLM_LOGGING_PREFIX}(%(vllm_process_name)s pid=%(process)d) "
    "%(levelname)s %(asctime)s "
    "[%(fileinfo)s:%(lineno)d] %(message)s"
)
_DATE_FORMAT = "%m-%d %H:%M:%S"

_FILE_LOGGER_FILE_LEVEL = logging.DEBUG
"""Level `lwd_file_logger` records keep in the file, whatever the console shows."""

_LWD_LOG_LEVELS = {
    "DISABLE": logging.CRITICAL + 1,
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

_console_handlers: dict[str, logging.Handler] = {}
"""Console handler of each lwd logger, kept so a later dictConfig that clears
the logger's handlers cannot take the console away for good."""


def _use_color() -> bool:
    if envs.NO_COLOR or envs.VLLM_LOGGING_COLOR == "0":
        return False
    if envs.VLLM_LOGGING_COLOR == "1":
        return True
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    return False


def _env_level() -> int:
    """Level VLLM_LWD_LOG_LEVEL selects; disable means nothing is printed."""
    return _LWD_LOG_LEVELS.get(envs.VLLM_LWD_LOG_LEVEL, logging.CRITICAL + 1)


class _LwdProcessNameFilter(logging.Filter):
    """Fill the process name on records made before configure_logging."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.__dict__.setdefault("vllm_process_name", record.processName)
        return True


def init_lwd_logger(
    name: str,
    level: int | None = None,
    console_level: int | None = None,
) -> logging.Logger:
    """Return a logger named `name`.

    Similar to `vllm.logger.init_logger`, callers pass their module name (e.g.
    `__name__`) to obtain a logger. By default both the logger and its handler
    use VLLM_LWD_LOG_LEVEL, which is independent of VLLM_LOGGING_LEVEL. Set
    VLLM_LWD_LOG_LEVEL to one of disable/debug/info/warning/error/critical
    (default: disable, which prints nothing).

    Args:
        name: Logger name.
        level: Explicit level of the logger itself, which decides what every
            handler below it gets to see, such as `lwd_file_logger`. Defaults to
            VLLM_LWD_LOG_LEVEL.
        console_level: Level of the console handler, for a logger whose console
            is gated separately from its other handlers. Defaults to `level`.

    """
    lwd_logger = logging.getLogger(name)
    if lwd_logger.handlers:
        return lwd_logger

    if level is None:
        level = _env_level()
    lwd_logger.setLevel(level)
    lwd_logger.propagate = False

    stream = (
        sys.stdout if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout" else sys.stderr
    )
    handler = logging.StreamHandler(stream)
    handler.setLevel(level if console_level is None else console_level)
    handler.addFilter(_LwdProcessNameFilter())
    formatter_cls = ColoredFormatter if _use_color() else NewLineFormatter
    handler.setFormatter(formatter_cls(fmt=_FORMAT, datefmt=_DATE_FORMAT))

    lwd_logger.addHandler(handler)
    _console_handlers[name] = handler

    return lwd_logger


def _restore_console_handler(logger: logging.Logger) -> None:
    """Put back the console handler `init_lwd_logger` gave this logger."""
    console = _console_handlers.get(logger.name)
    if console is not None and console not in logger.handlers:
        logger.addHandler(console)


def attach_lwd_log_file_handlers(
    lwd_handler: logging.Handler,
    vllm_handler: logging.Handler,
    file_logger_handler: logging.Handler,
) -> None:
    """Attach the file handlers that `vllm.lwd_log_file` built for this process.

    The console handler keeps VLLM_LWD_LOG_LEVEL, while the file handlers carry
    their own levels. A logger drops a record before reaching its handlers, so
    the lwd logger has to accept whatever the lowest of them accepts; otherwise
    a disabled console would silence the file too.

    `configure_logging` may have run a dictConfig after this module was
    imported. For a logger it does not name, dictConfig resets the level to
    NOTSET, removes every handler and turns propagation back on. A NOTSET
    level falls through to `vllm` (VLLM_LOGGING_LEVEL), which must not gate
    the lwd records, so the levels here come from the levels the handlers were
    built with, never from the logger's current level, and the console handler
    is put back.

    `lwd_file_logger` never propagates, so the handler attached to it is the
    only one that sees those records: they are not duplicated on the console or
    in the file through `vllm.lwd`.
    """
    lwd_logger = logging.getLogger("vllm.lwd")
    _restore_console_handler(lwd_logger)
    lwd_logger.addHandler(lwd_handler)
    lwd_logger.setLevel(min(_console_level, lwd_handler.level))
    lwd_logger.propagate = False

    file_logger = logging.getLogger("vllm.lwd.file")
    _restore_console_handler(file_logger)
    file_logger.addHandler(file_logger_handler)
    file_logger.setLevel(_FILE_LOGGER_FILE_LEVEL)
    file_logger.propagate = False

    vllm_logger = logging.getLogger("vllm")
    vllm_logger.addHandler(vllm_handler)
    vllm_level = vllm_logger.level or vllm_logger.getEffectiveLevel()
    vllm_logger.setLevel(min(vllm_level, vllm_handler.level))


_console_level = _env_level()
lwd_logger = init_lwd_logger("vllm.lwd")
lwd_file_logger = init_lwd_logger(
    "vllm.lwd.file",
    # The logger accepts every level so the file can keep all its records; the
    # console handler alone is gated by VLLM_LWD_LOG_LEVEL.
    _FILE_LOGGER_FILE_LEVEL,
    console_level=_console_level,
)
