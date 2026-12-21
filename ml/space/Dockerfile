FROM ghcr.io/ggml-org/llama.cpp:server

# Hugging Face Spaces expone tráfico HTTP por el puerto 7860
EXPOSE 7860

# Sirve alexanderlopez768/vekthor-1-3b-Q4_K_M-GGUF con API OpenAI-compatible (/v1/chat/completions)
# Configura el secreto VEKTHOR_API_KEY en Settings -> Variables and secrets del Space
ENTRYPOINT ["/bin/sh", "-c"]
CMD ["exec /app/llama-server --host 0.0.0.0 --port 7860 -hf alexanderlopez768/vekthor-1-3b-Q4_K_M-GGUF:Q4_K_M --ctx-size 4096 --alias vekthor-1 ${VEKTHOR_API_KEY:+--api-key $VEKTHOR_API_KEY}"]
