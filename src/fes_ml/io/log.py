"""
Logging for the fes-ml package.

Importing fes-ml does not configure logging: the ``fes_ml`` logger only has a ``NullHandler``,
so applications decide where messages go. Scripts can call :func:`config_logger` to print
fes-ml's messages to stdout.
"""

import logging
import logging.config
import os

from .. import __version__

logger = logging.getLogger(__name__)
logging.getLogger("fes_ml").addHandler(logging.NullHandler())


def log_banner() -> None:
    """Print a banner with the fes-ml logo."""
    banner = r"""
╔══════════════════════════════════════════════════════╗
║                                                      ║
║   ███████ ███████ ███████       ███    ███ ██        ║
║   ██      ██      ██            ████  ████ ██        ║
║   █████   █████   ███████ █████ ██ ████ ██ ██        ║
║   ██      ██           ██       ██  ██  ██ ██        ║
║   ██      ███████ ███████       ██      ██ ███████   ║
║                                                      ║
║   version: {}                                     ║
║                                                      ║
╚══════════════════════════════════════════════════════╝
""".format(__version__)

    lines = banner.split("\n")

    for line in lines[1:-1]:
        logger.info(line)


class BlockFilter(logging.Filter):
    """Filter to block loggers not starting with fes_ml."""

    def filter(self, record: logging.LogRecord) -> bool:
        """
        Filter loggers not starting with fes_ml.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to check.

        Returns
        -------
        bool
            True if the record comes from a ``fes_ml`` logger, so it is kept.
        """
        return record.name.startswith("fes_ml")


def config_logger(banner: bool = True) -> None:
    """
    Print log messages to stdout.

    fes-ml's messages are shown from the level in ``FES_ML_LOG_LEVEL`` (default DEBUG: all of
    them). Messages from other packages are shown from INFO, or from ``FES_ML_LOG_LEVEL`` if it is
    higher, unless ``FES_ML_FILTER_LOGGERS=1`` hides them.

    Parameters
    ----------
    banner : bool, optional, default=True
        Log the fes-ml banner with the version.
    """
    log_level = os.environ.get("FES_ML_LOG_LEVEL", default="DEBUG").upper()
    fes_ml_level = logging.getLevelName(log_level)
    if not isinstance(fes_ml_level, int):
        raise ValueError(f"FES_ML_LOG_LEVEL={log_level} is not a log level: use DEBUG, INFO, WARNING or ERROR.")
    other_level = max(fes_ml_level, logging.INFO)  # the DEBUG messages of other packages are too many
    silence_loggers = int(os.environ.get("FES_ML_FILTER_LOGGERS", default=0))

    fmt = "%(asctime)s %(levelname)-8s %(name)-50s %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    LOGGING = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"default": {"format": fmt, "datefmt": datefmt}},
        "handlers": {
            "stdout": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            }
        },
        "loggers": {
            "": {"handlers": ["stdout"], "level": other_level},
            "fes_ml": {"level": fes_ml_level},
        },
    }

    logging.config.dictConfig(LOGGING)

    try:
        import coloredlogs

        coloredlogs.install(level=fes_ml_level, fmt=fmt, datefmt=datefmt)  # the level of its handler
        logging.getLogger().setLevel(other_level)
    except ImportError:
        pass

    if silence_loggers:
        for handler in logging.getLogger().handlers:
            handler.addFilter(BlockFilter())

    if banner:
        log_banner()
