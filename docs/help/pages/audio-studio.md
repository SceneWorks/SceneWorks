---
id: audio-studio
title: Audio Studio
kind: page
summary: Generate speech, sound effects, music, cloned voices and experimental songs, and manage the takes.
keywords: [audio, speech, text to speech, sound fx, sfx, music, voice clone, song lab, yue2, takes, voice, lyrics, cover, score]
related: [models, queue, assets, video-editor, audio-model-settings, prompt-guides]
appliesTo:
  - advanced:Audio
  - advanced:Audio/dialog=guide#prompt-guide
  - advanced:Audio/mode=speech#speech
  - advanced:Audio/mode=music#music
  - advanced:Audio/mode=sfx#sound-fx
  - advanced:Audio/mode=voiceclone#voice-clone
  - advanced:Audio/surface=yue2#song-lab
  - advanced:Audio/labGate=license#enable-the-song-lab
  - advanced:Audio/labTab=compose#compose
  - advanced:Audio/labTab=cover#cover
  - advanced:Audio/labTab=scores#scores
  - advanced:Audio/labTab=compare#compare
  - simple:audio#simple-ui
  - simple:audio/mode=music#simple-music-tab
  - simple:audio/mode=speech#simple-speech-tab
  - simple:audio/mode=sfx#simple-sfx-tab
order: 30
---

Audio Studio makes sound from text. Use it to speak a script, to create a sound effect, to
write music, to say new lines in a voice you have a recording of, or to try the experimental
**Song Lab**. Finished audio is saved to your [Assets](help:assets).

The main workflow:

1. Pick a mode tab: **Speech**, **Music**, **Sound FX** or **Voice Clone**.
2. Type the words to speak, or describe the sound or music you want.
3. Check the settings bar: the model, and the voice, language and length where they apply.
4. Choose **Generate**. The run joins the [Queue](help:queue), and its takes appear under
   **Latest audio** when it finishes.
5. Play the takes, keep the ones you like, and send a take to the
   [Video Editor](help:video-editor) or find it later in [Assets](help:assets).

## Models you need

Each mode needs an
[installed model](help:models-and-downloads#when-a-studio-has-no-model) that serves it, for example Kokoro for **Speech**,
MOSS-SoundEffect for **Sound FX**, ACE-Step for **Music** and OpenVoice or Chatterbox for
**Voice Clone**. With no audio model at all, the page shows **Audio Studio needs an audio
model** with a list of recommended downloads; choose **Download** on one, or **Browse all
models** to open [Models](help:models). The page opens once a model is installed.

If only the experimental YuE2 song model is installed, the page opens so you can reach the Song
Lab, and the standard modes show **No standard audio model installed** with the same download
offers. YuE2 does not serve the standard modes.

## Modes

The tab row at the top switches modes. A tab is greyed out, with the tooltip "No installed model
supports this mode.", when no installed model serves it; the tab you are on always stays
clickable. Switching modes keeps the model if it serves the new mode, and otherwise picks one
that does. The page remembers your last mode and settings for each [workspace](help:workspaces).

### Speech

**Speech** reads your text aloud. Type the words exactly as they should be spoken. Pick a
**Voice** from the model's voice bank and, when the model lists them, a **Language**. **Length
(s)** caps the clip length.

Models that can voice a conversation, such as MOSS-TTSD, replace the prompt with a
[multi-speaker script](#multi-speaker-script). A model that streams, such as MOSS-TTS-Realtime,
shows a **Streams incrementally** badge next to **Latest audio**: the first audio arrives before
the whole clip finishes.

### Music

**Music** writes music from a description of mood, instruments, tempo and genre. With ACE-Step
you can add [BPM and Key](#bpm-and-key) and optional [Lyrics](#lyrics), and you can extend or
edit an existing track with [Source track (extend / edit)](#source-track-extend--edit).

YuE song models (the YuE CoT and ICL checkpoints) work differently: they sing lyrics you write
section by section. With a YuE model selected, the prompt becomes a [song lyrics
editor](#song-lyrics), the settings bar shows [Genre tags](#genre-tags) and
[Sections](#sections-and-quant-tier), and ICL checkpoints can follow a
[reference song](#reference-song).

### Sound FX

**Sound FX** generates a sound from a description, such as a door creak, distant thunder or
footsteps on gravel. Describe the source, the space and the texture of the sound. **Length (s)**
sets the clip length, and [Advanced](#advanced) offers the sampling settings.

### Voice Clone

**Voice Clone** speaks your text in the voice of a reference recording. Type the words to speak,
then pick the recording under [Reference voice](#reference-voice). **Generate** stays disabled
until a reference is chosen. The clip follows the length of your text, not a length setting.

How the voice is made depends on the model. A native clone model, such as Chatterbox, renders
your script straight in the reference voice in one step. Otherwise a base voice speaks the script
and OpenVoice V2 converts it to match the reference; this path adds
[Match strength](#reference-voice).

## Prompt guide

**Prompt guide**, at the top right of the page, opens the
[writing guide](help:prompt-refinement#prompt-guides) for the selected model:
what to describe, which words work, and examples. The Song Lab has its own **Prompt guide** for
YuE2. See [Prompt guides](help:prompt-guides) for the full list.

## Writing the prompt

Type into **Prompt**. The placeholder changes with the mode, for example "Type the words to
speak…" in **Speech** and "Describe the sound — a door creak, distant thunder, footsteps on
gravel…" in **Sound FX**.

### Generate

**Generate** starts the run; <kbd>⌘</kbd> <kbd>↵</kbd> does the same. It stays disabled until the
run can go: the prompt (or script, or lyrics) is filled in, a model is installed, **Voice Clone**
has a reference, and no run is being sent. A message under the prompt explains when the selected
model refuses a setting.

### Refine my prompt

**Refine my prompt**, under the prompt, asks a local language model to
[rewrite your text](help:prompt-refinement#refine-my-prompt) using the
selected model's prompt guide. Review the **Suggested rewrite**, then choose **Apply** to use it
or **Keep original**. If the refinement model is not installed, choose **Download refinement
model**. **Refinement model** appears when more than one rewriter is installed. With a YuE model,
it rewrites the genre tags instead of the prompt.

### Multi-speaker script

For a model that voices several speakers, the prompt becomes a list of turns. Each turn has a
speaker choice (**S1**, **S2** and so on, up to the model's limit), a text box for what that
speaker says, and its own **Refine my prompt**. **Add turn** adds a turn; the trash button removes
one (the last turn cannot be removed). Turns are spoken in order.

### Song lyrics

With a YuE model on **Music**, the prompt becomes a lyrics editor with one row per song section.
Pick the section tag (such as **[verse]** or **[chorus]**) on the left and type its lines; about
four lines fill one 30-second section. **Add section** adds a row, alternating verse and chorus;
the trash button removes one. At least one section needs lyrics before you can generate.

## Settings bar

The settings bar sits under the prompt. It always has a **Model** picker. The other fields appear
only when the mode and the model use them. A footer line under the bar summarises what the
selected model offers: its number of voices and languages, its output rate, its maximum length,
and "streaming" when it streams.

### Model

**Model** lists the installed models that serve the current mode. Switching modes switches to a
model that serves the new mode. See [Model](help:audio-model-settings#model).

### Voice

**Voice** picks the speaker for a **Speech** model that ships a voice bank. Voices are grouped by
accent and gender when the model describes them.

### Language

**Language** sets the language of your text, for **Speech**, **Sound FX** and **Music** models
that list languages.

### Length (s)

**Length (s)** sets the clip length in seconds, from 1 up to the model's maximum, for **Speech**,
**Sound FX** and **Music**. For a **Music** extend, it is the new total length. **Voice Clone**
follows its text, and YuE songs follow their lyrics and **Sections** instead. See
[Duration](help:audio-model-settings#duration).

### BPM and Key

**BPM** (tempo) and **Key** guide a **Music** model that accepts them. Leave them empty to let the
model choose. YuE song models do not take them.

### Lyrics

**Lyrics**, on **Music**, holds words for the music to sing. Leave it empty for an instrumental.
This box is separate from the description in the prompt.

### Genre tags

**Genre tags** is the prompt of a YuE song: genre, instruments, mood, vocal gender and timbre,
for example "pop, piano, uplifting, female, airy vocal". Type a tag and press <kbd>Enter</kbd> or a
comma to add it; the cross on a tag removes it. **Suggested tags** opens YuE's published tag list
in five categories; choose a tag to add or remove it. A song needs at least one tag.

### Sections and Quant tier

**Sections** sets how many of your lyric sections a YuE song sings, starting from the first.
**Quant tier** picks the installed weight tier that renders the song. Tiers you have not downloaded
are listed but cannot be picked, and higher precision uses [more memory](help:memory-admission). See
[Quant tier](help:quant-tiers#quant-tier).

### Source track (extend / edit)

A **Music** model that can edit audio, such as ACE-Step, shows **Source track (extend / edit)**.
Leave it empty to make new music from the prompt. To work on an existing clip, choose **Select
audio** and pick or upload an audio file (**Change** picks another). Then pick an **Edit** chip.
The chips come from the model; for ACE-Step they are:

- **extend** continues the clip. **Length (s)** sets the new total length, and the new part starts
  where the source ends.
- **inpaint** and **repaint** regenerate one stretch of the clip. Set **Region start (s)** and
  **Region end (s)**; an empty end runs to the end of the clip.
- **cover** restyles the whole clip to follow your description. It needs ACE-Step's extra cover
  component (about 9 GB); if that is missing, the run stops with an error that names it.

**Edit strength** appears once a source is set. It takes a value from 0 to 1, and SceneWorks saves
it with the take, but ACE-Step, the only model with edits today, does not read it, so changing it
does not change the result. See [Edit strength](help:audio-model-settings#edit-strength).

### Reference song

YuE song models show a **Reference** band. It is active only for an ICL checkpoint (a model
whose name ends in ICL); for other YuE models it reads "Reference songs need an ICL checkpoint".
The song then follows the reference's style.

- **Single track** uses one mixed recording: choose **Select reference song**.
- **Vocal + instrumental** uses a separate vocal and backing track: choose **Select vocal track**
  and **Select instrumental track**. Both are needed. This pair usually steers better than one
  mixed track.
- **Reference start (s)** and **Reference end (s)** choose the part of the reference to use (30
  seconds by default). A chorus is usually the most useful part. The start must come before the
  end.

### Reference voice

**Voice Clone** shows the **Reference voice** band.

- **Select reference voice** picks a recording from your library or uploads one. Use a clean
  clip of one person speaking.
- **Saved voices** lists voices you saved. Choose a name to use that recording again; the trash
  button deletes the saved voice (not the recording).
- **Save this reference as a voice**: type a name and choose **Save voice** to keep the current
  recording as a named voice. SceneWorks warns you if it sounds very like a voice you already
  saved.
- **Match strength** appears only for the OpenVoice conversion path. It sets how closely the
  result matches the reference tone, from 0 to 1. Leave it empty for the model default (0.3).

## Advanced

**Advanced** opens under the settings bar. Its hint "cleared values → model default" means an
empty field uses the model's own default. Fields appear only when the selected model uses them:

- **Seed** repeats a result: the same seed and settings give the same audio.
- **Guidance (CFG)** sets how closely a diffusion model, such as MOSS-SoundEffect, follows the
  prompt. At 1, guidance is off and **Negative prompt** is disabled.
- **Schedule shift** and **Steps** control the sampling. More steps take longer.
- **Negative prompt** lists what to avoid.
- For YuE songs, a **Guidance (CFG)** switch turns guidance on or off and **Guidance scale** sets
  its strength (1.5 for the first section and 1.2 after, by default). **Max tokens per section**
  and **Repetition penalty** tune how each section is generated.
- **Output limiter** chooses how a YuE song's loud peaks are handled: **Model default (clamp)**,
  **Clamp — hard-clip peaks** or **Rescale — normalize the whole stem**.
- **Sample rate** shows the model's output rate. It is fixed by the model, so it cannot be
  changed.

Each setting is explained in [Audio Studio model settings](help:audio-model-settings#advanced).

## Model settings

[Audio Studio model settings](help:audio-model-settings) explains each setting in the settings
bar, the source track band and **Advanced**: what it does, its range and default, and which
models offer it.

## Takes and results

The results area on the right is headed **Latest audio**, with a count of your clips. It lists
this session's runs first, then recent clips from this workspace. When there is nothing yet, it
reads **No audio yet**. **See all in Assets** opens [Assets](help:assets).

While a run renders, a strip shows **Rendering**, the mode, model and number of takes, progress,
and where it runs. **Cancel** stops it and **Queue** opens the [Queue](help:queue). A failed run
keeps the full [job card](help:jobs-and-queue), with its error and **Retry**.

Each finished run has a header with its mode, model, settings and age. **Run again** repeats the
run with its own [saved settings](help:recipes-and-replay), not the current controls. Below it, each clip is a take card
(**Take 1**, **Take 2** and so on) with a waveform, its prompt and its length. On a take card:

- the play button plays or pauses the take and opens it in the [player](#player);
- the star (**Add to favorites**) marks it as a favorite;
- the download button saves the file; YuE takes also offer their vocal and instrumental stems;
- **Send to Video Editor** puts the take on the [Video Editor](help:video-editor) timeline;
- **Discard take** moves the take to the [Trashcan](help:assets-and-trash#the-trashcan) in [Assets](help:assets).

A **Truncated** badge on a song take means the song hit its length budget and was cut short.

### Player

Playing a take opens the player above the runs. Click the waveform to jump to a point. **Back 5
seconds** and **Forward 5 seconds** skip, and **Loop** repeats the take. The player header has
**Download**, **Send to Video Editor**, **Run again** and **Close player**. Only one take plays at
a time.

## Song Lab

**Song Lab** is the experimental screen for YuE2, a song model separate from YuE1 and from the
standard **Music** mode. YuE2 writes a symbolic score (an ABC music notation plan of melody and
harmony) and then sings it, so you can plan, edit and re-render a song. YuE2 is licensed for
noncommercial use only.

The **Song Lab** tab, marked **Experimental**, appears after the mode tabs only when YuE2 is in
the model catalog. Choosing it replaces the standard form; choosing a mode tab returns you to
exactly where you were. If YuE2 is missing from the catalog, the lab reads "YuE2 is not in this
model catalog."

The lab's header shows the model name, its policy chips (such as **Experimental** and
**Noncommercial**), **Prompt guide** and, once enabled, **Withdraw licence acceptance**, which
turns the lab off again until you accept the terms again.

### Enable the Song Lab

The first time, the lab shows **Before you use** YuE2: what the model is, its
[licence notice](help:license-acknowledgment),
**Read the full licence** and, for commercial work, the commercially licensed alternatives. Tick
**I understand YuE2 is experimental and separate from YuE1** and **I accept the licence terms
above — noncommercial use only**, then choose **Enable the experimental Song Lab**. SceneWorks
records the acceptance on the server. If it cannot check your acceptance, choose **Retry**.

### Install YuE2

If YuE2's weights are missing, **Install YuE2** lists its tiers. **BF16 (original)** is the
released checkpoint; **Download bf16** fetches it. **Q8** and **Q4** are smaller [tiers](help:quant-tiers) that
SceneWorks derives on your machine from BF16 (**Derive q8 here**); they are never downloaded
pre-quantized. Progress for each install shows under the list.

### Song Lab settings

The settings bar of the lab:

- **Model** shows the YuE2 version and licence. It cannot be changed.
- **Weight tier** picks **Default (BF16 weights)**, **BF16 (original)**, **Q8 (derived here)** or
  **Q4 (derived here)**. A tier that is not installed is marked "not installed" and blocks a run.
- **Compute precision** picks the precision of the song stages and the decoder: **Auto (BF16
  model + FP32 VAE on GPU; FP32 on CPU)**, **BF16 (model + VAE on GPU)** or **FP32 (model + VAE)**.
  The (i) next to it explains how quantized tiers compute.
- **Decoder** picks **Standard** or **Legacy (add-on install)**. The legacy decoder is a separate
  install: choose **Install the legacy decoder**.
- **Takes** sets how many songs one run makes, from 1 to 8.

A field that the current tab's job does not use is disabled, and its tooltip says why.

### Presets

The **Presets** strip saves the lab's settings for reuse. Type a **Preset name** and choose **Save
preset**; choose a preset's name to apply it, or its cross to delete it. You can keep up to twelve.
A preset keeps controls only, never your style, lyrics or scores.

### Style and lyrics

**Compose** and **Cover** share two text fields:

- **Style** describes the genre, instruments, mood and vocal timbre. **Suggested tags** adds or
  removes YuE's published tags.
- **Lyrics** has two views: **Sections**, a row per section with its tag, and **Text**, for
  pasting lyrics with `[verse]` and `[chorus]` lines.

When you restore a saved plan, both fields show the plan's own words and cannot be edited. A note
"Kept for this session only" means a text is too large to restore after a relaunch.

A pasted ABC score that is too large shows the same note with **Import it as a score version**.
That button opens [Scores](#scores) with the score loaded in **Import ABC**, so you can save it
as a version that is kept.

A tab row switches between **Compose**, **Cover**, **Scores** and **Compare**.

### Compose

**Compose** makes a new song from **Style** and **Lyrics**.

- **Plan source** chooses where the score comes from: **Sample a new plan** (YuE2 writes one),
  **Supply an ABC score** (paste your own in the box, then **Preview score** to check its
  sections, tempo and chords), or **Restore a saved plan** (pick one under **Saved plan**).
- **Planning** chooses what the plan holds: **Full (melody + harmony)**, **Melody only** or **Off
  (no score)**. **Off** is not available with a supplied score or **Plan only**.
- **Plan only (stop after the score)** writes the score without singing it, so you can review or
  edit it in [Scores](#scores) first.

The action button reads **Generate song**, **Plan the score** (with **Plan only**) or **Render
from the saved plan**. Problems that block it are listed next to it.

### Cover

**Cover** sings a new version of an existing score, with your style and lyrics.

- **Cover score source** picks **Score version** (choose a reviewed version from the list, then
  **Review score** to preview it or **Edit in Scores** to change it) or **Paste ABC** (paste a
  score and choose **Review score**).
- **Cover mode** is **Melody** (keep the melody, write new harmony) or **Full** (keep melody and
  harmony). In **Melody** mode, **Keep** chooses **Vocal and instrumental**, **Vocal only** or
  **Instrumental only**.
- **Source lyrics** holds the original words when your lyrics are a translation of them.
- For a score transcribed from a recording, tick **I reviewed this transcription, its warnings
  and octave evidence, and this score version** before you can cover it.

Choose **Generate cover** to start.

### Cover from a recording

The top of **Cover** turns a recording into a score, in three steps: transcribe it, review the
transcription and its score, then cover that score.

- Transcription needs SheetSage2 and MERT-v2-FullSong, which are downloaded only for covers,
  under the same noncommercial licence. **Set up covers** downloads them.
- **Choose or upload a recording** picks the audio, or **Record with microphone** records one
  (**Stop and use recording** or **Discard recording**).
- **Transcription settings** sets **Length limit (s)**, **Window overlap (s)** and **Look-ahead
  (s)** for long recordings.
- **Transcribe the recording** starts the job, which runs on the CPU. When it finishes, choose
  **Review this transcription**.
- **Review the transcription** shows the source, key, structure, chords, warnings and octave
  check, with download links for its exports. For each mode, **Review & edit in Scores** opens the
  imported score version and **Use for the cover** selects it.

### Scores

**Scores** keeps your **Score versions**: each plan, import and edit is a version that is never
overwritten. Choose a version in the list to see its preview (tempo, length, sections, chords),
its style, planning mode, seed and guidance, and **ABC score and lyrics**.

- **Import ABC** adds your own score as a version: paste it, pick **Full** or **Melody**,
  optionally set a seed and guidance, and choose **Save version**.
- **Render this version** sings the whole song again from this score. **Renders** lists the
  results.
- **Use as cover score** opens **Cover** with this version. **Score (.abc)** downloads the score.
- **Edit the score** applies one **Operation**: **Reharmonize (chords only)**, **Strip chords**,
  **Set tempo**, **Arrange sections**, **Set lyrics**, **Set style** or **Replace score**. Fill
  in its fields and a **Brief (what changes and why)**. **Check edit** tests the edit and shows
  what it keeps and changes; **Save as new version** saves it as a new version.

### Compare

**Compare** puts two versions side by side. Pick **Version A** and **Version B**, and optionally a
specific **Render A** and **Render B** (the latest completed render by default). Add **Listening
notes** and choose **Compare A / B**. The comparison lists how the two versions relate and how
their scores differ, and is saved; pick an earlier one from the list of saved comparisons.

### Song Lab advanced settings

**Advanced**, under the lab, holds the sampling and memory settings: **Seed**, **Guidance (CFG)**,
**Acoustic ODE steps**, **AR mode** and **Offload**; **Score planning sampling** and **Semantic
sampling** (temperature, top-p, top-k, repetition penalty, penalty window and token limits for
the two generation stages); and **Memory** (**Stage residency**, **Chunked attention**, **Attention
chunk size**, **Tiled decode** and **Decode tile (frames)**). Empty fields use the model default.
Change memory settings only if a song [runs out of memory](help:memory-admission).

### Song Lab runs

**Song Lab runs**, beside the lab, lists every YuE2 job in the workspace, newest first, with its
kind (such as **Song**, **Plan only** or **Cover**), status, policy chips and age. A running job
shows its progress and **Cancel**. When there are none it reads "No YuE2 runs in this project yet".

A finished run plays its takes, each with an **Audio** download, and offers **Score (.abc)**,
**Run record (.json)**, **Open score version**, **Review transcription** or **Restore this plan**
where they apply. **Decode again** re-renders the audio from the run's saved tokens with another
decoder. **Inspect settings and provenance** shows the exact settings, model and licence the run
used. A truncation warning means the run hit its token budget.

## Simple UI

The Simple version of Audio Studio is one screen for quick generation. It has no **Voice Clone**,
**Song Lab**, **Source track (extend / edit)**, **Saved voices** or **Advanced**; switch to the
Advanced UI for those (see [Simple and Advanced UI](help:simple-and-advanced-ui)).

1. Pick a tab: **Music**, **Speech** or **SFX**.
2. Type into **Prompt** (it reads **Script** on **Speech**).
3. Check **Model** (with a short description of the model), **Voice** on **Speech**, and
   **Duration** where the model has a length: 4, 8, 15 or 30 seconds, up to the model's limit.
4. Choose **Generate audio**. It reads **Generating…** while the run works, and a strip under it
   shows progress and a cancel control.

**Latest audio** shows your takes. Play one with its play button to open the player, where you
can seek, **Download**, **Run again** (for runs that can be repeated) or **Close player**.

### Simple Music tab

**Music** makes music from a description of mood, instruments, tempo and genre, with the music
model you pick.

### Simple Speech tab

**Speech** reads the **Script** aloud. Pick a **Voice** when the model offers several.

### Simple SFX tab

**SFX** makes a sound effect from a description, such as rain on a tin roof.
