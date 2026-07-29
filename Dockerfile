FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY benchmarks/ ./benchmarks/
COPY examples/ ./examples/
COPY README.md ./

RUN pip install --no-cache-dir -e .

ENTRYPOINT ["evalforge"]
CMD ["--help"]
