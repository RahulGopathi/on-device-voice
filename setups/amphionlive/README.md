# AmphionLive on iPhone

[AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) 1.7B, a full-duplex voice model, running entirely on an
iPhone. It listens while it talks and stops when you cut in. No server; works in airplane mode.

<a href="media/amphionlive-iphone-airplane.mp4"><img src="media/amphionlive-iphone-airplane.jpg" width="300" alt="AmphionLive talking on an iPhone Air in airplane mode"></a>

▶ [Watch the video](media/amphionlive-iphone-airplane.mp4) (63 s, sound on)

## Run it

```bash
./run.sh amphionlive
```

Needs an iPhone with 12 GB of RAM (tested on the iPhone Air) and the tools in the [main README](../../README.md).
The first run downloads 4.5 GB. Use headphones to avoid echo.

## What runs on the phone

| Stage | Model | Precision |
|---|---|---|
| Ear | Nemotron-3.5-ASR-Streaming 0.6B | 8-bit |
| Brain | AmphionLive-1.0 1.7B (Qwen3-1.7B + duplex heads) | 8-bit ([Hugging Face](https://huggingface.co/RahulGopathi09/AmphionLive-1.0-1.7B-MLX-8bit)) |
| Voice | [Qwen3-TTS 12Hz 0.6B CustomVoice](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit) | 4-bit |

All three are ported to Swift / MLX and match AmphionTeam's Python reference.

## Limits

- Uses 5.0–5.3 GB of memory.
- Heat: after ~40 s of speech the phone throttles and the voice stutters.
- Stopping takes 1.5–2.4 s after you cut in.

## Credits and license

Model credit goes to AmphionTeam ([AmphionLive](https://github.com/AmphionTeam/AmphionLive), [arXiv:2612.13684](https://arxiv.org/abs/2612.13684)).
This port is Apache 2.0 (see [`NOTICE`](NOTICE)). The ear is NVIDIA's [nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
under [OpenMDW-1.1](https://openmdw.ai/license/1-1/); the other models are Apache 2.0.
