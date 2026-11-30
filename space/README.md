---
title: chessformer_lens
emoji: ♟️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
header: mini
short_description: Look inside a chess transformer as it picks a move
models:
  - UofTCSSLab/Maia3-5M
---

# chessformer_lens

The chessformer_lens app, running Maia-3 5M on a CPU. Play moves on the board and see the model's attention, its move choice at each depth, and what changes when a head or neuron is ablated.

The library, the larger models (Leela BT4, DeepMind's searchless nets) and the install steps are on GitHub: https://github.com/chessformer-lens/chessformer_lens

Paper: [Increasing Skill Level Recruits Deeper Attention Layers in a Frozen Chess Transformer](https://arxiv.org/abs/2609.23917)
