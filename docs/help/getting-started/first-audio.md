---
id: first-audio
title: Your first audio
kind: task
summary: Generate your first speech, sound effect or music step by step in the Advanced Audio Studio or the Simple Audio screen.
keywords: [first audio, generate audio, speech, text to speech, voice, music, sound effect, sfx, tutorial, how to]
related: [getting-started, audio-studio, first-image, first-video, models-and-downloads]
appliesTo: []
order: 60
---

This walkthrough makes a short piece of audio from text: spoken words, a sound effect or a piece
of music. You need a workspace and an installed audio model; see
[Getting started](help:getting-started) if you have neither. Each model supports only some kinds
of audio, so a tab you cannot use is greyed out.

## In the Advanced UI

1. Choose **Audio** in the sidebar. The page is titled **Audio Studio**.
2. If no audio model is installed, the page shows **Audio Studio needs an audio model**. Choose
   **Download** next to a recommended model, or **Browse all models**.
3. Pick a tab. **Speech** is the default; the others are **Music**, **Sound FX** and **Voice
   Clone**.
4. Pick a model in **Model** in the settings bar.
5. Write the text:
   - **Speech**: type the words to speak. Choose a **Voice** and a **Language**. Some speech
     models handle several speakers; they show a turn editor instead, where you type what each
     speaker says and choose **Add turn** for the next line.
   - **Sound FX**: describe the sound, such as "a door creak, distant thunder".
   - **Music**: describe the mood, instruments, tempo and genre.
   - **Voice Clone**: type the words, then choose **Select reference voice** under **Reference
     voice** and pick a recording of the voice to copy.
6. Set **Length (s)** if the model offers it. **Seed** sits in the **Advanced** fold; choose
   **Show** to see it.
7. Choose **Generate**.
8. The run appears under **Latest audio** with a **Rendering** strip and **Cancel**. Each
   finished take gets a card with a play button and buttons to mark it as a favorite, download
   it, send it to the Video Editor or discard it. Playing a take opens a player with
   **Download**, **Send to Video Editor** and **Run again**.

**See all in Assets** lists every audio clip in the workspace. To keep a cloned voice for later,
choose **Save voice** after picking the reference.

## In the Simple UI

1. Choose **Audio** in the sidebar.
2. If the **Model** field reads **No audio model installed**, open **Model Manager** and download
   one. Audio models are listed on its **Utility** tab.
3. Pick a tab: **Music** (the default), **Speech** or **SFX**. The Simple screen has no Voice
   Clone.
4. Type under **Prompt** ("Describe the audio…"), or for **Speech** under **Script** ("What should
   it say…").
5. Pick a **Model**, a **Voice** for speech, and a **Duration**. Duration starts at 8 seconds and
   offers only the lengths the model supports.
6. Choose **Generate audio**. The button reads **Generating…** and a strip under it shows the
   progress, with **Cancel**.
7. The take appears under **Latest audio**. Play it, then **Download** it or choose **Run
   again** for another take.

## Next

- Put the audio under a clip: see [Video Editor](help:video-editor).
- Learn the other Audio Studio tools, such as Song Lab: see [Audio Studio](help:audio-studio).
