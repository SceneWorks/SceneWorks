---
id: audio-studio
title: Audio Studio
kind: page
summary: Generate speech, sound effects, music, cloned voices and experimental songs, and manage the takes.
keywords: [audio, speech, text to speech, sound fx, music, voice clone, song lab, takes, voice]
related: [models, queue, assets, video-editor]
appliesTo:
  - advanced:Audio
  - simple:audio#simple-ui
order: 30
---

Audio Studio makes sound from text. Use it to speak a script, to create a sound effect, to
write music, to say new lines in a voice you have a recording of, or to try the experimental
**Song Lab**. Finished audio is saved to your [Assets](help:assets).

A row of mode tabs sits at the top. Below it are the prompt box, a settings bar and a
results area that lists every run and its takes.

## Modes

Choose a mode from the tab row. A tab is disabled when no installed model supports that mode;
install a model in [Models](help:models) to enable it. The prompt placeholder changes with the
mode.

- **Speech** turns text into spoken audio. Type the words to speak.
- **Sound FX** generates a sound from a description, such as a door creak or distant thunder.
- **Music** generates music from a description of mood, instruments, tempo and genre.
- **Voice Clone** speaks your text in a voice taken from a recording.

**Song Lab** is a separate tab, marked **Experimental**, that opens a different screen. See
[Song Lab](#song-lab) below.

## Writing the prompt

Type into the prompt box. In **Speech**, a multi-speaker script is available for models that
support it: each turn has a speaker and a text field, **Add turn** adds another, and a remove
button on each turn takes it out. Choose **Generate** when you are ready. The button stays
disabled until there is something to say or describe. The run is queued, and you can follow it in the
[Queue](help:queue).

## Settings bar

The settings bar sits under the prompt. It always has a **Model** picker, which lists the
installed models for the current mode. The other fields depend on the mode and the model.

- **Voice** chooses the speaker for **Speech** models that offer a voice bank.
- **Language** sets the language of your text, for **Speech**, **Sound FX** and **Music**
  models that list languages.
- **Length (s)** sets how long the clip is, for **Speech**, **Sound FX** and **Music**. Voice
  Clone follows the length of the reference recording, and song models follow their lyrics
  and **Sections** instead.
- **BPM** and **Key** guide **Music** models that accept them.
- **Lyrics** appears for models that sing.
- **Sections** and a **Quant tier** picker appear for song models. Tiers you have not
  downloaded are listed but cannot be picked. Higher precision uses more memory.

### Source track (extend / edit)

Music models that can edit audio show **Source track (extend / edit)**. Choose **Select
audio** to pick a clip from your library. The **Edit** chips choose what to do with it: the
choices depend on the model, and typically include extend, inpaint and repaint. Inpaint and
repaint also show **Region start (s)** and **Region end (s)** for the part of the clip to
change, and an **Edit strength** field shows once a source is set. With no source track, the
studio makes new music from the prompt.

### Reference voice (Voice Clone)

**Voice Clone** needs a reference recording. Choose **Select reference voice** to pick one.

- **Saved voices** lists voices you saved earlier; choose one to use it again, or use the
  delete button on a voice to remove it.
- **Save this reference as a voice** names the current recording and **Save voice** stores
  it, so you can pick it by name next time.
- **Match strength** appears for models that convert an existing voice recording. Leave it
  empty to use the model default.

### Advanced

The **Advanced** section opens under the settings bar and shows a line about what the selected
model can do. The text "cleared values → model default" reminds you that a cleared field falls
back to the model default. Fields appear only when the model supports them:

- **Seed** repeats a result.
- **Steps**, **Guidance (CFG)** and **Schedule shift** control the sampling. Song models
  have a **Guidance (CFG)** switch and a **Guidance scale** instead.
- **Negative prompt** says what to avoid.
- **Max tokens per section** and **Repetition penalty** apply to song models.
- **Output limiter** chooses how loud peaks are handled: **Model default (clamp)**, **Clamp —
  hard-clip peaks** or **Rescale — normalize the whole stem**.

## Model settings

[Audio Studio model settings](help:audio-model-settings) explains each setting in the settings
bar, the source track band and **Advanced**: what it does, its range and default, and which
models offer it.

## Takes and results

Each time you generate, the results area adds a run under **Latest audio**. A run shows the
mode, the model, the settings used and when it started, and a progress bar while it renders.
Its audio clips are takes, numbered **Take 1**, **Take 2** and so on.

For each take you can:

- play or pause it, and open it in the player to scrub, step back 5 seconds, step forward 5
  seconds or loop;
- mark it as a favorite;
- download it, and download separate stems when the run produced them;
- choose **Send to Video Editor** to put it on the [Video Editor](help:video-editor) timeline;
- choose **Discard take** to remove it.

**Run again** on a run header repeats that run with its own saved settings, not the current
controls. **See all in Assets** opens your Assets. When there is nothing yet, the area reads **No audio yet**.

## Song Lab

**Song Lab** is the experimental screen for YuE2, a song model that is separate from the
standard Music mode. It is noncommercial, and the tab appears only when the model is present.
It opens with a licence screen: read the terms, then choose **Enable the experimental Song
Lab**. **Withdraw licence acceptance** turns it off again. If the weights are not installed yet, the lab offers to
install them.

The top of the lab holds **Prompt guide**, the generation settings and a **Presets** strip.
The settings include a **Weight tier** (BF16 or a smaller derived tier), **Compute precision**,
a **Decoder**, and **Takes**, the number of songs to make per run. Name the current
settings and save them as a preset to reuse them; you can keep up to twelve.

A tab row switches between four views.

- **Compose** makes a new song from **Style** (genre, instruments, mood, vocal timbre) and
  **Lyrics**. **Plan source** chooses whether to **Sample a new plan**, **Supply an ABC score**
  or **Restore a saved plan**, and **Planning** chooses **Full (melody + harmony)**, **Melody
  only** or **Off (no score)**. The action button reads **Plan the score**, **Generate song**
  or **Render from the saved plan**, depending on those choices.
- **Cover** makes a new version of an existing recording. Choose a **Cover score source**
  (**Score version** or **Paste ABC**) and a **Cover mode** of **Melody** or **Full**. In
  melody mode, a keep choice picks the vocal, the instrumental or both.
- **Scores** keeps the score versions that planning produced. Select one to read its sections
  and chords, edit or import an ABC score, and render it as a song.
- **Compare** lists two versions side by side so you can listen to their renders and save the
  comparison.

Runs appear in **Song Lab runs**, each with its takes and an **Inspect settings and
provenance** fold.

## Simple UI

The Simple version of Audio Studio is one scrolling screen for quick generation.

- The top switch has **Music**, **Speech** and **SFX**. It does not have **Voice Clone** or
  **Song Lab**.
- Type into **Prompt**. For **Speech** the placeholder asks what it should say.
- The settings bar has a model picker, a **Voice** picker for **Speech** models that offer
  voices, and a row of length choices in seconds for modes that use a length.
- **Generate audio** starts the run and reads **Generating…** while it works. Progress and a
  cancel control appear below it.
- **Latest audio** lists your takes. Play a take with its play button, open it in the
  player, or download it.

**Source track (extend / edit)**, **Saved voices**, **Advanced** and the run
actions such as **Run again** are in the Advanced UI. See [Simple and Advanced UI](help:simple-and-advanced-ui) for
how to switch.
