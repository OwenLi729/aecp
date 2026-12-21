# Code style

- Keep code concise and readable. Avoid redundant logic and unnecessary abstractions.
- Skip file headers and module docstrings. Use clear names and structure to convey purpose.
- Comment only when the reasoning or a constraint would be hard to infer from the code.
- Keep imports minimal. Remove unused imports and prefer existing dependencies.
- All Python code must pass `.venv/bin/ruff check .`. Run it and `.venv/bin/python -m pytest -q` before finishing changes.
