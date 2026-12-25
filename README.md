# NStral

NStral turns a recording of a physical system (any number of sensors, any length, gaps allowed) into one fixed vector per
sensor. The encoder is frozen: small linear or nearest-neighbour heads on top of it classify recordings, score anomalies and
forecast events. It is built for [CAFE](https://github.com/Forgis-Labs/CAFE), Forgis' benchmark of frozen encoders for
physical AI.

**Status: research in progress.** This repository holds the code. No weights and no official score are published yet.

## The network

Four Transformer blocks of width 384 with 6 heads, 9.4 million parameters, trained from random weights. The code of the blocks
follows [Timestral](https://github.com/mistralai/timestral); none of its released weights is used. Attention runs both ways in
time, and the fourth block also reads across sensors. What is added:

- **Patches of 16 samples**, with a second input that marks missing values.
- **Absolute level.** The network normalises each sensor, which would discard how high a recording lies. Mean, spread, last value
  and range in raw units are therefore embedded and added to the patches: 1003 hPa and 1013 hPa forecast different weather.
- **32 learned filters** of 41 samples. Each patch receives their mean and maximum response.
- **Readout.** One forward pass gives, per sensor, the mean (96 values), the maximum (96) and the last patch (32) of a linear map of
  the last block.

## The training

Four steps in ten use synthetic recordings generated on the fly (oscillations, cycles, drifts, regime changes, faults), four use
windows of public series, two use public labelled recordings.

The main objectives are small tasks. A batch holds families of recordings; a head like the one a user would fit is solved in
closed form inside the training step, and its error on held-out recordings is the loss. There are three kinds: will an event
happen in the next 256 samples, which class does a recording belong to, and which windows contain a fault. The other objectives
are self-supervised: two altered views of a recording must stay closer than different recordings, and simple statistics, filter
responses and the near future must be readable from the embedding.

## What is where

| Path | Content |
|---|---|
| `tsp/backbone.py`, `tsp/model.py` | the blocks and the encoder |
| `tsp/generator.py` | synthetic recordings |
| `tsp/corpus.py`, `tsp/recorded.py` | public recordings: download and cleaning, training batches |
| `tsp/objectives.py`, `tsp/train.py`, `tsp/readout.py` | losses, training loop, final size of the readout |
| `tsp/dev.py`, `tsp/external.py` | development scores |
| `tsp/encoder.py`, `scripts/build_encoder.py` | the encoder behind CAFE's interface, as a package and as one file |
| `scripts/` | setup, scoring and comparison of runs |
| `train.sh` | retrains the encoder from nothing |

## Set up

On Ubuntu with an NVIDIA driver:

```bash
bash scripts/setup.sh                        # Python 3.11 environment, CAFE and its data, development series, tests
```

Three datasets of CAFE have terms of their own: gas251 (research use only), UR5E (CC BY-NC 4.0) and NASA (no licence stated). They
are left out unless you accept the terms with `bash scripts/setup.sh --accept-restricted`. A full CAFE score needs them. The exact
package versions are in `requirements.txt`.

## Train

```bash
bash train.sh corpus 0                       # folder for the public recordings, seed
```

This downloads about 9 GB of public recordings, builds the corpus and trains for 24,000 steps: about an hour on one A100, 20 GB of
GPU memory. The result is `runs/final-0`. Training is seeded but not bit-exact on a GPU, so a repetition gives slightly
different weights.

## Score

```bash
python scripts/dev_eval.py runs/final-0 --series data/tsb                 # development score, used for every choice
python scripts/build_encoder.py runs/final-0 --name NStral --out submissions/NStral
bash scripts/official.sh submissions/NStral                               # CAFE, all 46 datasets
```

`scripts/official.py` runs CAFE's own code with its two slowest steps moved to the GPU. `python scripts/official.py check` compares
the first with the original function and `tests/test_dev.py` the second. The plain `cafe score` accepts the same encoder file.

## Tests

```bash
python -m pytest -q tests
```

They need the environment above. Among other things they check that the blocks compute what the original Timestral computes, that no
CAFE dataset is in the training corpus, and that the one-file encoder gives the embeddings of the package.

## Training data

Synthetic recordings plus public ones. The repository contains no data: `tsp/corpus.py` downloads the files at fixed revisions and
writes a manifest with the address and sha256 of each.

| Source | Content | Licence |
|---|---|---|
| [LOTSA](https://huggingface.co/datasets/Salesforce/lotsa_data), 20 subsets | energy, weather, traffic, air quality, wind and solar power | Apache-2.0 for the collection |
| [FactoryNet](https://huggingface.co/datasets/Forgis/FactoryNet), 4 files | a laboratory robot arm and simulations; not AURSAD, not voraus-AD | per subset |
| [UCI 235](https://archive.ics.uci.edu/dataset/235) and [UCI 791](https://archive.ics.uci.edu/dataset/791) | household power, metro air compressor | CC BY 4.0 |
| [TSB-AD-U](https://www.thedatum.org/datasets/TSB-AD-U.zip), 7 sources | NAB, IOPS, WSD, SED, NEK, Power, MGAB; labels unused | per source |
| [MONSTER](https://huggingface.co/monster-monash), 8 datasets | activity, insects, spoken digits, EEG | per dataset |
| [UCR/UEA archives](https://www.timeseriesclassification.com), 129 datasets | labelled recordings of many kinds | no explicit licence |

CAFE takes six tasks from the UCR archive. Those are left out, together with 15 archive datasets that were recorded in the same
campaigns or belong to a database of the development series.

## How choices are made

- **Development data.** The recipe is chosen on the training rows of CAFE's classification and event tasks and on anomaly series outside
  CAFE. Some CAFE datasets are cross-validated, so a training row of one split is a test row of another.
- **Prior knowledge.** Two ideas, the absolute level and training with many sensors, came from published per-dataset scores and from
  the description of the datasets.

## Licence and credits

The code is released under the [Apache License 2.0](LICENSE). The public recordings used for training have licences of their own,
listed above.

The blocks follow Timestral by Mistral AI (Apache-2.0), two of the training terms follow Kabosu-0.6M (Apache-2.0), and the scoring
scripts build on CAFE by Forgis (MIT). Details and licence texts: [THIRD_PARTY.md](THIRD_PARTY.md).
