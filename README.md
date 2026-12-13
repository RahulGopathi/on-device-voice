# on-device-voice

Voice models running entirely on an iPhone: speech in, speech out, no server. Each setup is one model stack ported to
the phone, and each one installs with a single command.

<a href="setups/amphionlive/media/amphionlive-iphone-airplane.mp4"><img src="setups/amphionlive/media/amphionlive-iphone-airplane.jpg" width="300" alt="AmphionLive talking on an iPhone Air in airplane mode"></a>

▶ [Watch AmphionLive on an iPhone Air in airplane mode](setups/amphionlive/media/amphionlive-iphone-airplane.mp4) (63 s, sound on)

| Setup | What it is | Tested on | State |
|---|---|---|---|
| [`amphionlive`](setups/amphionlive/) | [AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) 1.7B, a full-duplex voice model: it listens while it talks, keeps going through "mm-hmm", stops when you cut in | iPhone Air (12 GB) | works in short conversations on a cool phone |

## Run a setup

You need:
- a Mac with Xcode 26, [XcodeGen](https://github.com/yonaskolb/XcodeGen) (`brew install xcodegen`) and the Hugging Face CLI (`pip install -U huggingface_hub`);
- an iPhone with enough memory for the setup, Developer Mode on, connected by cable and unlocked;
- Xcode signed in with your Apple ID (Xcode › Settings › Accounts), so it can sign the app.

```bash
./run.sh amphionlive
```

It downloads the models (once), builds and installs the app, copies the models to the phone and opens the app.
It finds your team from your Apple Development certificate and the iPhone from the paired devices; set `TEAM=` or
`DEVICE=<id from xcrun devicectl list devices>` to choose.
Each setup's README has its numbers, what is a stand-in and its limits.

## License

Apache 2.0 (`LICENSE`). Each setup lists the licenses of the models it runs; this repo contains no model weights.
