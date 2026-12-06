# Vilnius public transport

Open **Vilnius.ipynb** in Jupyter. Edit the first code cell to choose the number of route clusters, the random seed, or the number of route 52 bootstrap resamples. Choose **Restart Kernel and Run All Cells**, or run the setup and then step through the analysis cells. The four scripts in `python/` read the prepared inputs in `data/`.

To open it locally, install JupyterLab and its kernel:

```shell
python -m pip install -r requirements.txt
python -m jupyterlab Vilnius.ipynb
```

Figures and tables appear during execution. Intermediate files go to a temporary directory. Use **Clear All Outputs** before saving if you want to open the notebook later with empty output cells.
