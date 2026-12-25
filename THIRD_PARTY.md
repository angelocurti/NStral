# Code by others

| Project | What is used here | Licence |
|---|---|---|
| [Timestral](https://github.com/mistralai/timestral), Mistral AI | `tsp/backbone.py` is a changed version of its context encoder: rearranged from packed rows to a grid of recordings, sensors and time, with an optional float64 mode. `tsp/model.py` builds on it. No released weight is part of this repository | [Apache-2.0](licenses/Timestral-Apache-2.0.txt) |
| [CAFE](https://github.com/Forgis-Labs/CAFE), Forgis AG | `scripts/official.py` and `tsp/dev.py` compute two of its functions on the GPU (`common.map_wide`, the ridge regression of the event task) and call the others; `tsp/objectives.py` contains a differentiable version of its anomaly head | [MIT](licenses/CAFE-MIT.txt) |
| [Kabosu-0.6M](https://github.com/Gruzver/PhysFM), G. R. Phocco Cáceres | the contrastive and the spreading term in `tsp/objectives.py` follow its training objective | [Apache-2.0](LICENSE) |

Datasets are not part of this repository. Their sources and licences are listed in the [README](README.md#training-data).
