#!/usr/bin/env python3
"""Speech-to-Text using Lightning Whisper MLX - Optimized for Apple Silicon."""

import os
import sys
import time
import queue
import threading
import tempfile
import signal
from collections import deque
from dataclasses import dataclass
import subprocess

import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard
from lightning_whisper_mlx import LightningWhisperMLX


@dataclass
class Config:
    model_size: str = "distil-large-v3"
    quantize: str | None = "4bit"
    sample_rate: int = 16000
    channels: int = 1
    triple_click_window: float = 0.5
    streaming_chunk_seconds: float = 2.0
    min_audio_length: float = 0.5
    language: str | None = "en"


class TripleCtrlDetector:
    """Detects triple Ctrl key presses."""
    
    def __init__(self, time_window: float, callback):
        self.time_window = time_window
        self.callback = callback
        self.press_times = deque(maxlen=3)
        self._last_trigger = 0
        
    def on_press(self, key):
        if key not in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
            return
            
        now = time.time()
        if now - self._last_trigger < 0.3:
            return
            
        self.press_times.append(now)
        if len(self.press_times) == 3 and self.press_times[-1] - self.press_times[0] <= self.time_window:
            self._last_trigger = now
            self.press_times.clear()
            threading.Thread(target=self.callback, daemon=True).start()


class AudioRecorder:
    """Records audio from microphone."""
    
    def __init__(self, sample_rate: int, channels: int):
        self.sample_rate = sample_rate
        self.channels = channels
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.stream = None
        
    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"⚠️ {status}", file=sys.stderr)
        if self.is_recording:
            self.audio_queue.put(indata.copy())
            
    def start(self):
        while not self.audio_queue.empty():
            self.audio_queue.get_nowait()
        self.is_recording = True
        self.stream = sd.InputStream(
            samplerate=self.sample_rate, channels=self.channels,
            dtype=np.float32, callback=self._callback,
            blocksize=int(self.sample_rate * 0.1)
        )
        self.stream.start()

    def stop(self) -> np.ndarray:
        self.is_recording = False
        time.sleep(0.1)
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        time.sleep(0.1)

        chunks = []
        while not self.audio_queue.empty():
            chunks.append(self.audio_queue.get_nowait())
        return np.concatenate(chunks).flatten() if chunks else np.array([])

    def get_snapshot(self) -> np.ndarray:
        chunks = list(self.audio_queue.queue)
        return np.concatenate(chunks).flatten() if chunks else np.array([])


class Transcriber:
    """Fast transcription using Lightning Whisper MLX."""
    
    def __init__(self, config: Config):
        self.config = config
        self._whisper = None
        self._lock = threading.Lock()
        
    def load(self):
        if self._whisper:
            return
        print(f"Loading Whisper ({self.config.model_size})...")
        
        self._whisper = LightningWhisperMLX(
            model=self.config.model_size, batch_size=12, quant=self.config.quantize
        )
        
        print("   Warming up...")
        self._transcribe(np.zeros(self.config.sample_rate, dtype=np.float32))
        print("Model ready!\n")
                
    def _transcribe(self, audio: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, self.config.sample_rate)
            temp_path = f.name
        try:
            result = self._whisper.transcribe(temp_path, language=self.config.language)
            return result.get("text", "").strip()
        finally:
            os.unlink(temp_path)
            
    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < self.config.sample_rate * self.config.min_audio_length:
            return ""
        if not self._whisper:
            self.load()
        with self._lock:
            try:
                return self._transcribe(audio)
            except Exception as e:
                print(f"⚠️ Transcription error: {e}", file=sys.stderr)
                return ""


def paste_text(text: str) -> bool:
    """Paste text using clipboard and Cmd+V."""
    if not text:
        return False
    try:
        proc = subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE,
                               env={**os.environ, "LANG": "en_US.UTF-8"})
        proc.communicate(text.encode("utf-8"))
        time.sleep(0.05)
        subprocess.run(["osascript", "-e",
            'tell application "System Events" to keystroke "v" using command down'],
            check=True, capture_output=True)
        return True
    except Exception as e:
        print(f"⚠️ Paste error: {e}", file=sys.stderr)
        return False


class SpeechToText:
    """Main speech-to-text controller."""
    
    def __init__(self, config: Config):
        self.config = config
        self.recorder = AudioRecorder(config.sample_rate, config.channels)
        self.transcriber = Transcriber(config)
        self.is_recording = False
        self.stop_event = threading.Event()
        self.streaming_thread = None
        
    def preload(self):
        self.transcriber.load()
        
    def toggle(self):
        if self.is_recording:
            self._stop()
        else:
            self._start()
            
    def _start(self):
        print("\n" + "=" * 50)
        print("RECORDING... (Triple-Ctrl to stop)")
        print("=" * 50)
        
        self.is_recording = True
        self.stop_event.clear()
        self.recorder.start()
        self.streaming_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.streaming_thread.start()
        
    def _stop(self):
        print("\n\nStopping...")
        self.is_recording = False
        self.stop_event.set()
        
        if self.streaming_thread:
            self.streaming_thread.join(timeout=3.0)
            time.sleep(0.2)
        
        audio = self.recorder.stop()
        
        if len(audio) < self.config.sample_rate * self.config.min_audio_length:
            print("⚠️ Recording too short")
            return
            
        print("Final transcription...")
        text = self.transcriber.transcribe(audio)
        
        if text:
            print(f"\n{'=' * 50}\nTRANSCRIPT:\n{'-' * 50}\n{text}\n{'=' * 50}")
            print("Pasted to cursor!" if paste_text(text) else "Copied to clipboard")
        else:
            print("⚠️ No speech detected")
            
        print("\nReady (Triple-Ctrl to start)\n")
        
    def _stream_loop(self):
        while not self.stop_event.wait(self.config.streaming_chunk_seconds):
            if self.stop_event.is_set() or not self.is_recording:
                break
            audio = self.recorder.get_snapshot()
            if len(audio) >= self.config.sample_rate * self.config.min_audio_length:
                try:
                    text = self.transcriber.transcribe(audio)
                    if text and not self.stop_event.is_set():
                        preview = text[-80:] if len(text) > 80 else text
                        print(f"\r💬 ...{preview}", end="", flush=True)
                except:
                    pass


def main():
    os.environ.setdefault("MallocStackLogging", "0")
    
    print("\nSpeech to Text for Apple Silicon")
    print("   Triple-tap Ctrl → Start/Stop | Ctrl+C → Exit\n")
    
    config = Config(
        model_size="distil-large-v3",
        quantize=None,
        language="en",
        streaming_chunk_seconds=2.0,
    )
    
    print(f"Model: {config.model_size} | Language: {config.language or 'auto'}\n")
    
    stt = SpeechToText(config)
    stt.preload()
    
    detector = TripleCtrlDetector(config.triple_click_window, stt.toggle)
    listener = keyboard.Listener(on_press=detector.on_press)
    listener.start()
    
    print("=" * 50)
    print("Triple-tap Ctrl to start/stop recording...")
    print("=" * 50 + "\n")
    
    signal.signal(signal.SIGINT, lambda *_: (print("\n\nGoodbye!"), sys.exit(0)))
    
    while True:
        time.sleep(0.1)


if __name__ == "__main__":
    main()
