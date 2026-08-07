# Third-party notices

`src/minimax_h3_mlx/` is derived from `PipeNetwork/minimax-h3-mlx` at commit
`fcd9e9b79a1d6018d91ac477c0968de1fa067e49`, licensed under Apache License 2.0.
The full license text is included as `PIPE_NETWORK_LICENSE`.

Upstream project: https://github.com/PipeNetwork/minimax-h3-mlx

The optional MiniMax H3 model files are downloaded separately from
`ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit` at revision
`9c9273578ed5c2daf0b9a42eace823a6a49050ba`. Those weights remain subject to
the MiniMax H3 Community License Agreement. Its full text and required notice
are included as `MINIMAX_H3_LICENSE` and `MINIMAX_H3_NOTICE`; the conversion's
upstream modification record is included as `MINIMAX_H3_QUANT_MODIFICATIONS.md`.

H3 Stream Mac changes the PipeNetwork implementation by adding selective
single-layer loading, streamed text/DiT execution, Query-chunked attention,
checkpoint/resume, stage-isolated decoder loading, and a guarded CLI.
