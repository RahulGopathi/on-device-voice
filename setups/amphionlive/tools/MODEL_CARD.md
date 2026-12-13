---
license: apache-2.0
language:
- en
library_name: mlx
base_model: AmphionLive/AmphionLive-1.0-1.7B
base_model_relation: quantized
tags:
- mlx
- 8-bit
- full-duplex
- speech-to-speech
- on-device
- ios
---
<!-- DRAFT. Not uploaded. TODO: repo ids and the GitHub link. -->

# AmphionLive-1.0-1.7B-MLX-8bit

[AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) 1.7B as an 8-bit MLX bundle that runs on an iPhone.
It holds the ear (speech encoder), the brain (Thinker) and the duplex heads; the voice is
[Qwen3-TTS 0.6B 4-bit](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit).
All model credit goes to AmphionTeam.

## Run it on an iPhone

```bash
git clone TODO-github-link && cd on-device-voice
./run.sh amphionlive
```

Tested on an iPhone Air (12 GB): 5.0–5.3 GB of memory with the voice.

## Files

| File | Precision |
|---|---|
| `thinker_mlx/` (Qwen3-1.7B, AmphionLive fine-tune) | 8-bit, group 64 |
| `encoder/ear_q8.safetensors` (Nemotron-3.5-ASR-Streaming 0.6B) | 8-bit, group 64 |
| `duplex_heads.safetensors` | unquantized |
| configs, prompts, licenses | copied from AmphionTeam's 4-bit bundle |

The Thinker is re-quantized from [AmphionLive-1.0-1.7B](https://huggingface.co/AmphionLive/AmphionLive-1.0-1.7B) with
AmphionTeam's own converter; 8-bit because their 4-bit drifted on the same inputs. [`make_8bit_bundle.sh`](TODO-github-link/blob/main/setups/amphionlive/tools/make_8bit_bundle.sh)
rebuilds this bundle exactly.

## License

Apache 2.0, except the speech encoder: NVIDIA [nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
stays under [OpenMDW-1.1](https://openmdw.ai/license/1-1/) (`LICENSE-ENCODER.txt`). Notices for Qwen3 and the MiMo
chat template are included.

## Citation

```bibtex
@misc{li2026amphionliveopensourcefullduplexvoice,
  title = {AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent},
  author = {Jiaqi Li and Yutong Bian and Yanglin Zhang and Zihao Wang and Wancheng Niu
            and Luoyuan Zhang and Junjie Ma and Yingda Shen and Yuxiang Wang and Zhizheng Wu},
  year = {2026},
  eprint = {2612.13684},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2612.13684}
}
```
