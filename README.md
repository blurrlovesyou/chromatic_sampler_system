# Chromatic Sampler

Chromatic Sampler is a Python application for musical composition using field recordings. It extracts tonal snippets from hours of raw field recordings using pitch detection, stores them in a local database, and maps them to a DAW style piano roll with cent, volume, and duration controls. Resulting in an ever evolving instrument.

The application was developed in colaboration with a friend of mine, using field recordings collected across Europe during an Interrail trip. For a video demonstration, watch it on https://youtu.be/IpCuczABDrM.

### Audio Demonstration

A cover of *Avril 14th* by Aphex Twin, composed using field recordings within Chromatic Sampler.

[Listen to Avril 14th](demos/fullavril.wav)

## Modules

### Analyser

This module is built on the SwiftF0 library, and is able to detect chromatic sound. The user places their folder of choice into the window, which can contain any amount of subfolders and recordings of any length, and the analyser is able to take in these recordings, filter them, cut them up, then sort and store them one by one as new sets of snippets with new assigned metadata.  Hours of recordings as input, and a database of snippets as output.


![Analyser](screenshots/analyzer.png)

### Visualiser

The second module is a tool for the user to view that database. The snippets are listed within this module along with their detected note, the deviation in cents and their respective spectra and spectrograms. Users can click on the snippets and play them, as well as adjust their duration.

![Visualiser](screenshots/visualizer.png)

### Player

The third module is a piano roll, similar to those found in most modern DAW’s. This is the playable part of the application, where musical composition takes place. The user places note blocks in the piano roll, which upon placement are assigned a random snippet from the database in which the corresponding note has been detected. Should the user place a block on A4 for example, a random snippet in which A4 has been detected will be assigned. Composing in the application thus works extremely similar to how it would in a modern DAW, allowing the users to also adjust the snippets in cents, volume and duration.

![Player](screenshots/player.png)

## Methodology

Pitch detection is performed using SwiftF0. A high-pass filter is applied during analysis to reduce low-frequency interference. The original recordings remain unfiltered during playback.

Spectral analysis is implemented using SciPy.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
pip install sounddevice
```

Run the application:

```bash
python main.py
```

## Further Development

Further development may include improvements to pitch detection, automatic tuning, MIDI import and additional sample editing functionality.
