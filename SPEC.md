# OpenSing v1 Specification (`opensing/v1`)

**OpenSing** is an open voicebank format for singing voices (`.osing`), a text format for songs (`.oscore`), and a command line renderer and checker for both. It is designed so that AI agents and people can write, sing, check and fix bilingual (EN + JP) vocals without a GUI.

## 1. `.osing` voicebank (`opensing/v1`)

A `.osing` file is a standard ZIP archive:

```text
my-voice.osing
├── opensing.json       # Required: who this voice is
├── voice.json          # Required: how to synthesize it
├── model/              # Required, one of the two backends:
│   ├── variance.onnx   # (neural-onnx) notes + phonemes -> how the singer moves pitch and loudness
│   ├── acoustic.onnx   # (neural-onnx) phonemes + pitch + loudness -> mel spectrogram
│   ├── vocoder.onnx    # (neural-onnx) mel spectrogram -> audio
│   └── profile.json    # (formant-dsp) settings of the built-in synth, which needs no AI models
├── g2p/                # Optional: extra pronunciations (en.json, ja.json)
├── art/                # Optional: pictures (preview.png, turnaround.png, icon.png)
└── SHA256SUMS.json     # Required: SHA-256 of every other member, lowercase hex
```

### Integrity rules
- Relative POSIX paths only (no leading `/`, no `\`, no `..`, no duplicate filenames).
- Binary files are stored with `ZIP_STORED` (method `0`), JSON files with `ZIP_DEFLATED` (method `8`).
- The keys of `SHA256SUMS.json` MUST be exactly the other members of the archive.
- `stats` in `opensing.json` (`files`, `models`, `artAssets`, `languages`, `modes`) MUST match the archive.

`opensing pack` fills in `format`, `backend`, `stats` and `SHA256SUMS.json`, so you do not write those by hand.

### `opensing.json`

```json
{
  "format": "opensing/v1",
  "id": "my-voice",
  "name": "My Voice",
  "languages": ["en", "ja"],
  "range": ["G3", "A5"],
  "sweetSpot": ["C4", "F5"],
  "modes": ["bright", "soft", "power", "deadpan"],
  "license": "MIT"
}
```

`range` is the lowest and highest note the voice can sing; `opensing verify` reports notes outside it.

### `g2p/en.json`, `g2p/ja.json`

Pronunciations that win over the built-in ones. Keys are lowercase words or hiragana: `{"vela": ["V", "EY", "L", "AH"]}`.

### Built-in synth

`voice.json` needs `"backend": "formant-dsp"` and `sampleRate`. `model/profile.json` has one setting: `formantScale` (above 1 = smaller, brighter voice). See `examples/demo-voice`.

### Physical voice

`voice.json` needs `"backend": "physical"` and `"sampleRate": 48000`. `model/profile.json` is required and has no settings yet (`{}`). A 48-section waveguide vocal tract sings vowels and consonants with no AI models. It uses the pronunciations above, puts a note's first consonants before the beat and holds the vowel on `-`. It does not add breaths and ignores `gender`, `gender_offset`, `breathiness` and `tension`. See `examples/physical-voice`.

### Talk-box voice

`voice.json` needs `"backend": "talkbox"` and `"sampleRate": 48000`. A modelled plucked string is sung through a talk-box mouth. It is an instrument, so it has no consonants. `model/profile.json` has one setting, `vowels`: `"pitch"` (default, the vowel follows the note name) or `"lyrics"`. See `examples/talkbox-voice`.

### Neural voices

`voice.json`:

| Field | Meaning |
| --- | --- |
| `backend` | `"neural-onnx"` |
| `sampleRate`, `hopSize`, `numMels` | Audio rate, samples per frame, spectrogram bands (Vela-01: 44100, 512, 128) |
| `f0CenterHz`, `f0Log2Scale` | How pitch is scaled for the acoustic model: `(log2(hz) - log2(f0CenterHz)) / f0Log2Scale` |
| `modes` | Singing styles and their ids, for example `{"bright": 0, "soft": 1, "power": 2, "deadpan": 0}` |
| `phonemeMap` | Every sound and its id: `SP` (silence), `AP` (breath), ARPAbet without stress for English, `ja_` + romaji for Japanese |
| `articulation` | How long this singer holds each consonant, in frames, measured on real recordings |

`articulation` has one length per consonant in each of three tables: `joined` (between two vowels), `initial` (after a rest) and `final` (before a rest). Joined consonants are shorter on fast notes and in groups. With `gap` = frames from the start of one vowel to the start of the next:

```text
length = joined[sound] * (min(gap, refFrames) / refFrames) ** speedExponent
         * exp(pair)      in a group of two consonants
         * exp(cluster)   in a group of three or more
         * exp(last)      for the last consonant of a group
```

The three models. `T` is the number of frames and MUST be free; ids are int64, everything else is float32:

| Model | Inputs | Output |
| --- | --- | --- |
| `variance.onnx` | `ph_ids` [1, T], `score_feats` [1, 9, T], `mode_id` [1], `noise` [1, 3, T] | [1, 2, T]: pitch movement in semitones, added to the written melody, and loudness (0 to 1, 60 dB range) |
| `acoustic.onnx` | `ph_ids` [1, T], `log_f0_norm` [1, T], `uv` [1, T], `energy` [1, T], `ph_rel_pos` [1, T], `mode_id` [1], `noise` [1, numMels, T] | [1, numMels, T]: mel spectrogram, in any scale the vocoder accepts |
| `vocoder.onnx` | `mel` [1, numMels, T] | hopSize * T audio samples |

- `score_feats` describes the melody around each frame. Compute it with `opensing.timeline.score_features` in training too.
- `energy` is loudness, `ph_rel_pos` the position inside the current sound (0 to 1).
- `uv` is always 1. The model decides from the phoneme what is voiced, and gets a pitch line that runs straight through unvoiced sounds.
- `noise` is standard normal. How much of it is used is set inside the models.

## 2. `.oscore` song (`opensing/score/v1`)

YAML or JSON in musical terms: bars, beats and note names, never engine ticks.

```yaml
format: opensing/score/v1
title: "Example"
bpm: 124
time_signature: "4/4"
key: "Am"                        # for people; not used when singing
voice: "my-voice"                # for people; the voice is chosen with --voice
defaults:
  mode: "bright"
  auto_pitch: true               # false = exactly the written pitch
tracks:
  - name: lead
    phrases:
      - bar: 1                   # the first bar is 1
        lang: en                 # or ja; also possible per note
        mode: bright
        notes:                   # [beat, length, pitch, lyric, {options}]
          - [0.0, 0.5, "A4", "mid"]
          - [0.5, 1.0, "C5", "night", {vibrato: 0.6}]
          - [1.5, 0.5, "D5", "-"]
  - name: double_l               # a copy of the lead for a wider sound
    derive_from: lead
    detune_cents: -7
    delay_ms: 13
    transpose: 0
    pan: -0.65                   # -1 left, 1 right
    gain_db: -6.0
```

- `beat` and `length` count quarter notes, in every time signature. The first beat of a bar is `0`.
- **A note's beat is where its vowel starts.** Consonants are sung just before the beat, and breaths go into rests of 0.3 s or more.
- English is written as words or syllables, one note each. `phonemes: "K AO F"` on a note says exactly what to sing.
- Japanese is written in hiragana or katakana. Kanji is not read. A small っ holds the next consonant, inside a lyric (`"きっ"`) or as its own note. The particle は is sung "wa": write `"わ"`.
- `lyric: "-"` holds the previous vowel on a new pitch.
- `mode` is `bright`, `soft`, `power` or `deadpan` (exactly the written pitch).
- Note options: `vibrato` (absent = as the singer would, `0` = straight tone, `0.3` or more = that much instead), `scoop: true` (slide up into the note), `flip: true` (flick up at its end), `gain_db`, `lang`, `mode`, `phonemes`.

The built-in synth is only a rough stand-in. It sings one vowel per note, right on the beat, without breaths, held vowels (`-`) or held consonants (っ). It is also the only one that uses `defaults.vibrato`, `gender_offset` on a track, and `breathiness`, `tension` and `gender` on a note or in `defaults`.

## 3. Command line

```bash
opensing pack     my-voice/ my-voice.osing
opensing validate my-voice.osing
opensing unpack   my-voice.osing folder/
opensing render   song.oscore --voice my-voice.osing --out out/
opensing verify   song.oscore out/lead.wav --voice my-voice.osing
opensing sing     take.npz --voice my-voice.osing --out take.wav
```

Every command takes `--json` for a report a program can read, and exits with `0` when everything is fine and `1` when it is not.

**render** writes one mono WAV per track and a stereo `mix.wav`. Every file starts **1 second before beat 0** (`preroll_sec` in the report), so the first breath and consonant are never cut. Line the files up with other tracks by that offset. The same score, voice and `--seed` give the same take; another seed gives another one.

**verify** reports for every note how far the sung pitch is from the written one, and lists problems: `pitch_error_..._cents`, `silent_or_dropped`, `below_voicebank_range`, `above_voicebank_range`, `clipping_risk`. An agent can fix that one note and render again. Pass `--voice`: neural voices glide to the next pitch while singing its consonants, and only the voicebank says where each vowel is held, which is where pitch is measured. It does not check whether the words can be understood.

**sing** skips the score and sings a finished performance, for example one read off a recording. A take is a NumPy `.npz` with four arrays, one value per frame: `ph_ids` (ids from `phonemeMap`), `semis` (pitch as a MIDI note number with decimals, drawn straight through unvoiced sounds), `loud` (0 to 1) and `mode` (ids from `modes`). The first frame is the first sample of the WAV. Neural voices only.

Neural voices need the `onnx` extra (CPU) or the `gpu` extra instead (NVIDIA card; set `CUDA_VISIBLE_DEVICES=""` to leave the card free).
