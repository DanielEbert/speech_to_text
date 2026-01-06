# Speech to Text

Press triple `Ctrl` to start/stop the recording.

When the recording stops, the transcribed text is pasted at the current cursor location.

Currently only supports macOS.

### Install

```
pip install lightning-whisper-mlx sounddevice soundfile pynput numpy
```

### Run

```
python main.py
```

### Implementation Details

- Live transcoding during recording.
