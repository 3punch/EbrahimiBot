"""Bale (بله) image-generation bot.

Runs two ways with the same code:
- GitHub Actions cron worker (default): ``python -m bale_bot.main check/run``
- Local always-on long-polling process: ``python -m bale_bot.main loop``
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
