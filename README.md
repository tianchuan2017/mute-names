# Mute Names · 隐去录音中的名字

A speaker has agreed to share a recording. Halfway through it, she names a friend who hasn't. Pick the words you need to cut, listen to the edit, then decide whether the copy is safe to share.

This is a small local tool for short 16-bit PCM WAV files with one or two channels. It writes a separate file of the same duration. The original stays where it was.

## Try a cut with just Python

Use Python 3.10 or newer. Work on a trusted computer, in a private folder outside cloud sync. Try a made-up recording first.

```sh
python mute_names.py voice.wav review.wav --language en --manual
```

1. Listen to the original in your usual player. Enter a time range in seconds, such as `0.52:1.08`. Separate multiple ranges with spaces.
2. Check the printed times. The tool adds 150 ms on either side, joins overlapping selections, then mutes those frames on every channel. Use `--pad-ms 50` for a narrower margin.
3. Type `WRITE` to save a new WAV. Press Enter to change the selection. An empty selection cancels.
4. Listen to the **whole copy** with headphones. Check the sounds just before and after each gap. If a syllable survives or a nearby word disappears, start again from the original with revised times and a fresh output name.

## Find words with a local transcript

Prepare the model once with internet access, before handling any private recording.

```sh
python -m pip install faster-whisper==1.2.1
python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
```

Disconnect. Use `en` for English and `zh` for Mandarin. The script loads a cached model on the CPU. You can also supply its local directory with `--model`.

```sh
HF_HUB_OFFLINE=1 python mute_names.py voice.wav edit.wav --language zh
```

Choose word numbers from the terminal, e.g. `6-8`, or type exact times. Both ends of a word range are included. The transcript can miss a name, guess its spelling or get the timing wrong. It stays visible in your terminal history and may be captured by logging or screen sharing. The script saves no transcript.

## What happened in two trials

I used two short synthetic recordings at 16 kHz. In one, the speaker said 王小林. The model wrote 王小琳. I could still select words 6 through 8 by ear and position.

| Recording | Word IDs | Muted seconds with padding | Frames silenced / total |
| --- | --- | --- | --- |
| English, Maya Green | 4–5 | 0.370–1.230 | 13,760 / 68,515 |
| Mandarin, 王小林 | 6–8 | 1.470–2.450 | 15,680 / 111,353 |

I checked the samples inside each range for silence and compared every frame outside against the original. A second transcription changed 今天 (today) to 明天 (tomorrow) next to the gap. Listening back, I could hear the start of 今 was clipped. I tried 1.545–2.315 seconds on the original, which kept the word intact. On the English clip, tightening both edges left part of Green audible. The best margins were different at each end.

Other clues can identify someone, including voice, background noise, names elsewhere in the story and the filename itself. Keep the original private. A partial export after an error should never be shared.

## 中文速用

先用虚构人名录一小段 16 位 PCM WAV，戴耳机听一遍。用上面的 `--manual` 命令可直接输入秒数，例如 `1.62:2.30`。想按字选取，先下载模型，断网后用 `--language zh` 运行。按读音和位置选择编号，如 `6-8`。输入 `WRITE` 后会另存一份。默认前后各多静音 150 毫秒。

从头听完副本，尤其留意静音处前后有没有残留的音节或被切掉的字。改选区时从原件重做，换一个新的输出文件名。声音、背景、上下文和文件名都可能暴露身份。终端会显示转写文字，请关闭录屏和共享。

## Tests

```sh
python -B -m unittest -v
```

The tests use synthetic samples and the Python standard library. Code licensed under MIT. Model weights and dependencies have their own licenses.
