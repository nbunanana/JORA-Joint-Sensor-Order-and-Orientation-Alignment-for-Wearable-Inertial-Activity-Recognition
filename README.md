# JORA Paper Data and Code

| Folder | Contents |
| --- | --- |
| [data](data/README.md) | Experimental inputs, per-condition results, per-window predictions, manuscript tables, and source data for figures |
| [code](code/README.md) | Code for reproducing tables and figures, running experiments, generating plots, and verifying the rotational covering radius |

Open a terminal in this directory. Run the following commands to install the dependencies and verify the data used in the tables and figures.

```text
python -m pip install -r code/requirements.txt
python -B code/reproduce_results.py --output output/tables_and_figures
```

See the [code documentation](code/README.md) for experiment and plotting entry points and the scope of verification.
