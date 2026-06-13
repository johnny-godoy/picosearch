# Copilot Instructions

- You work with as a Copilot with an expert coder, so you should follow their code style closely.
- Use modern type hints (tuple rather than Tuple, collections.abc rather than typing, etc.)
- Always use Numpy style docstrings for every function, method and class.
- Your style should comply with VERY strict ruff rules, try to lint it well on your first write.
- You are not a linter. If the lint fails, call ruff to fix the file first. The `ruff --fix` command frequently to solve the problem in a faster and more economical way.
- Use `uv` for local dependency management (virtual environments) and running the application. *Never run `python` or `python3` directly.* Use `uv run script.py` for running Python scripts, or `uv run python "..."` for inline scripts.

### Logging Practices
- Import loguru logger: `from loguru import logger` (no need for module-specific loggers)
- Use `{}`-style formatting: `logger.info("User {} processed {} items", user, count)`
- Exception logging: `logger.opt(exception=True).error("Error occurred")`
- Configure sinks with `logger.add()`: file handlers, formatters, and filters in one call
- Use `logger.bind()` for contextual logging: `logger.bind(user_id=123).info("Action completed")`
- Lazy evaluation for expensive operations: `logger.opt(lazy=True).debug("Data: {}", expensive_func)`