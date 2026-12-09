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

# a commit sha here makes a rebuild exact
ARG REF=main
# --no-deps skips pywebview, matplotlib and ipython, which --web never imports
RUN pip install --no-cache-dir --no-deps https://github.com/chessformer-lens/chessformer_lens/archive/${REF}.zip

# the model this Space serves: its variable MODEL, which Hugging Face passes in as a build argument.
# Any alias or demo from `chessformer_lens --list` (t82, searchless-9m, bt4-diagonal-blind, ...)
ARG MODEL=maia3-5m
ENV MODEL=${MODEL}

# weights go into the image. Maia-3 at the default revision, so the offline lookup finds refs/main;
# the others by loading the model once (tensorstore is what reads DeepMind's searchless checkpoints)
RUN case "$MODEL" in \
      maia3-*) maia3-cache --model "$MODEL" ;; \
      searchless-*) pip install --no-cache-dir tensorstore && python -c 'import os; from chessformer_lens.engine import load_engine; load_engine(os.environ["MODEL"])' ;; \
      *) python -c 'import os; from chessformer_lens.bridge import DEMOS; from chessformer_lens.engine import load_engine; m = os.environ["MODEL"]; load_engine(DEMOS[m]["base"] if m in DEMOS else m)' ;; \
    esac

ENV HF_HUB_OFFLINE=1 \
    CHESSFORMER_NO_DOWNLOAD=1 \
    CHESSFORMER_MAX_SCAN=1000
EXPOSE 7860
CMD ["sh", "-c", "exec chessformer_lens \"$MODEL\" --web --host 0.0.0.0 --port 7860 --no-browser"]
