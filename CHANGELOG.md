# Changelog

## 1.1.1 — 2026-12-10

Documentation only; the app itself is unchanged from 1.1.0.

- `THIRD_PARTY_NOTICES.md` now lists the model this version runs, Qwen4-35B-A3B
  (Apache-2.0), in place of Qwen3.8.
- `README.md`: disk space and download size updated for the new model (about 40 GB and
  38 GB).
- `CLAUDE.md` and `BUILD_NOTES.md` corrected where they still described 1.0.0: llama.cpp's
  one-off first-use compile on RTX 50-series cards, how an install updated from 1.0.0
  behaves, and that an 8 GB card has not yet been measured live.

## 1.1.0 — 2026-12-10

**A new language model: Qwen4-35B-A3B.** It replaces Qwen3.8 for both the rolling notes and
the full summary.

- **The rolling notes now use the full-quality model.** Before, they used a smaller 3-bit
  model, because the better one did not fit beside live transcription on a 16 GB card.
  Qwen4 is a mixture-of-experts model, so part of it can sit in system memory instead, and
  one 4-bit model now does both jobs. Live transcription is no slower: about a second after
  each pause, at most 1.3 s while a note is being written (1.8 s before). A note takes
  10-13 s to write, against 5-8 s.
- **Longer meetings summarise in full.** The summary has a 64k-token window and may use
  whatever of it is left after the meeting's notes. A summary that still reaches the end
  says so in its last line instead of stopping mid-sentence.
- **Needs 32 GB of system memory**, alongside a 16 GB NVIDIA card.

**Updating from 1.0.0:** the update button brings the new app, but not the new model (36 GB)
or the newer llama.cpp it needs. Run `DOWNLOAD_MODELS.bat` once after updating; it fetches
both and replaces the old llama.cpp. Until then the app keeps running on the Qwen3.8 model
it already has.

## 1.0.0 — 2026-11-11

First release. A fully offline Windows app for in-room meetings, started from the batch
[Meeting-Summarizer](https://github.com/NGJHD/Meeting-Summarizer).

**Live transcript**
- Listens to a USB or built-in microphone and shows an English transcript about a second
  after each pause. Mixed English and Mandarin comes out as English.
- Every 5 minutes, the block just finished is transcribed again whole, on the processor,
  and its lines are replaced with the cleaner, punctuated text without moving what you are
  reading.
- Real 12-hour clock times on every line.

**Rolling notes**
- A short plain-English note about each 5-minute block, written by a local language model,
  appended in the right-hand column. Quiet blocks get no note.

**Full summary**
- One button writes a summary of the whole meeting, topic by topic, in paragraphs, on the
  High Quality model. It is kept with the meeting and a copy is saved wherever you choose.
  It can also be made later for any past meeting.

**History**
- Every meeting's transcript, notes and summary are kept as text in `output\`, written as
  they happen. Rename and delete from the sidebar (right-click). Sessions with almost
  nothing said are not kept. Audio is never saved.

**Robustness**
- The microphone is remembered by name and found again on another USB port.
- If the microphone drops out mid-meeting, the meeting stays open and carries on by itself
  when it is plugged back in.
- Runs on one NVIDIA card with 16 GB of video memory, on the card with the most memory if
  there are several. Measured stable over a 3h43m session.
- Optional Port mode sends the notes and summary to a llama-server you already run.
