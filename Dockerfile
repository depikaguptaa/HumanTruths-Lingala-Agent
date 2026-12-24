FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir uv==0.11.2
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY scripts/caller_simulator.py ./scripts/caller_simulator.py
COPY README.md ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH="/app/src"
EXPOSE 7860
CMD ["python", "-m", "humantruths_agent.bot", "--host", "0.0.0.0", "--transport", "webrtc", "--allowed-origins", "http://localhost:7860", "http://127.0.0.1:7860"]
