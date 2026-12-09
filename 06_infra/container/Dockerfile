FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS deps
COPY wheels/ /wheels/
COPY requirements.lock /requirements.lock
RUN python -m venv /opt/runtime && /opt/runtime/bin/pip --disable-pip-version-check install --no-index --no-cache-dir --only-binary=:all: --require-hashes --find-links=/wheels -r /requirements.lock && /opt/runtime/bin/pip check

FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=deps /opt/runtime /opt/runtime
ENV PATH="/opt/runtime/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY lib/ lib/
COPY scripts/ scripts/
ENTRYPOINT ["python", "/app/scripts/10_prepare_ecofill_predictors.py"]
