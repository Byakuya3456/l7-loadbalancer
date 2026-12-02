# Stage 1: Build the Go binary with CGO enabled for ONNX Runtime
FROM golang:1.26-bookworm AS builder
WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=1 GOOS=linux go build -o l7-lb .

# Stage 2: Minimal production runtime
FROM debian:bookworm-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates wget && \
    rm -rf /var/lib/apt/lists/*

# Install ONNX Runtime v1.20.0 shared library
ARG ORT_VERSION=1.20.0
RUN wget -q https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz && \
    tar xzf onnxruntime-linux-x64-${ORT_VERSION}.tgz && \
    cp onnxruntime-linux-x64-${ORT_VERSION}/lib/libonnxruntime.so* /usr/lib/ && \
    rm -rf onnxruntime-linux-x64-${ORT_VERSION}* && \
    ldconfig

# Run as non-root user
RUN useradd -r -u 10001 -s /sbin/nologin l7lb
COPY --from=builder /app/l7-lb /app/l7-lb
COPY models/ /app/models/
COPY laya-typed-decisions/tokenizer/ /app/laya-typed-decisions/tokenizer/
COPY deployments/docker/config.example.yaml /app/config.yaml
RUN chown -R l7lb:l7lb /app

USER l7lb
EXPOSE 8080 9090

CMD ["./l7-lb", "-config", "/app/config.yaml", "-ort-lib", "/usr/lib/libonnxruntime.so"]
