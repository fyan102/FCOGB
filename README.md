## Orthogonal Gradient Boosting for Simpler Additive Rule Ensembles

This repository contains the code and datasets for the paper "Orthogonal Gradient Boosting for Simpler Additive Rule Ensembles".

### Important Notes
We have reimplemented the Orthogonal Gradient Boosting (OGB) code as a Python package called ```fastogb```. The package `fastogb` has also implemented more new features than the original `FCOGB` version. The new version is available at [PyPI](https://pypi.org/project/fastogb/). The code is available at [GitHub](https://github.com/fyan102/fastogb). Please use the new version to do the experiments with OGB. 

### Citation

If you use `FCOGB` or `fastogb` or its implementation of orthogonal gradient boosting in academic work, please cite:

```bibtex
@inproceedings{yang2024orthogonal,
  title={Orthogonal gradient boosting for simpler additive rule ensembles},
  author={Yang, Fan and Le Bodic, Pierre and Kamp, Michael and Boley, Mario},
  booktitle={International Conference on Artificial Intelligence and Statistics},
  pages={1117--1125},
  year={2024},
  organization={PMLR}
}
```

The citation is also available in [the citation documentation](docs/citation.md) and `CITATION.cff`.

### Setup
To replicate the experiments, you have to have Python of version at 3.9.11 installed on your machine. In addition you have to install dependencies via:

```
pip3 install -r requirements.txt
```

You need to add the ```FCOGB``` directory to the ```PYTHONPATH``` environment variable.

To run the experiments of comparing risks and scores of different algorithms: 

```
    cd experiments
    python combined.py
```

To run the experiments of comparing computational times of different algorithms: 

```
    cd experiments
    python time_combined.py
```

To compare the coverages: 

```
    cd experiments_coverage
    python main.py
```

The experiments for SIRUS are run in R language, the location of the file is: ```./sirus_experiments/sirus_experiments_datasets.R```.

The analysis are in the ```analysis``` folder.


