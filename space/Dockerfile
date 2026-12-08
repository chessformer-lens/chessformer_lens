FROM python:3.12-slim

# Hugging Face runs the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user

# CPU torch first, or maia3's bare "torch" requirement pulls the CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir https://github.com/CSSLab/maia3/archive/1e13597c42d4858b7cfd7cfdae01e297263364b2.zip

# weights go into the image, at the default revision so the offline lookup finds refs/main
RUN maia3-cache --model maia3-5m

# a commit sha here makes a rebuild exact
ARG REF=main
# --no-deps skips pywebview, matplotlib and ipython, which --web never imports
RUN pip install --no-cache-dir --no-deps https://github.com/chessformer-lens/chessformer_lens/archive/${REF}.zip

ENV HF_HUB_OFFLINE=1 \
    CHESSFORMER_NO_DOWNLOAD=1 \
    CHESSFORMER_MAX_SCAN=1000
EXPOSE 7860
CMD ["chessformer_lens", "maia3-5m", "--web", "--host", "0.0.0.0", "--port", "7860", "--no-browser"]
