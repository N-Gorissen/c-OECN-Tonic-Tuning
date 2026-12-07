# Neuromorphic Neuron Simulation GUI

This project is based on [Circuit-Neuromodulation](https://github.com/lukaribar/Circuit-Neuromodulation) by Luka Ribar. It provides interactive PyQt6 interfaces for exploring conductance-based neuron models, including a reduced OECT-based conductance neuron (c-OECN) model and a number of added simulations and plots.

The original model and GUI ideas are described in:

* [Neuromodulation of Neuromorphic Circuits](https://arxiv.org/abs/1805.05696) (Ribar and Sepulchre, 2019)
* [Neuromorphic Control](https://arxiv.org/abs/2011.04441) (Ribar and Sepulchre, 2020)

This code is published as part of a Master Thesis titled "Application of Dynamics-Based Design Methods to an OECT-Based Conductance Neuron Model" as created at the TU/e, Dynamics & Control department. 

## Installation

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the simulations

Run one of the PyQt6 interfaces from the project directory:

```text
python run_gui.py
python run_gui_Na_pK.py
```

`run_gui.py` simulates the new c-OECN model with the parameters used throughout the report, and can be used as an example of a parameter setting that leads to tonic spiking. `run_gui_Na_pK.py` is a traditional persistent sodium and potassium conductance model. 

The interfaces include live simulation, activation, voltage-clamp, sensitivity, and current-voltage plots. Live PyQtGraph panels export as PNG at a resolution as specified in `gui_utilities.py`. Matplotlib curve groups export as a multi-page PDF or as numbered EPS files. Data export buttons are also available inside the GUI.


# Use of simulations and plots

* **Voltage trace:** Shows the simulated membrane voltage over time. The plot displays a scrolling window of *tint* ms. Simulation time advances at *sim_speed* ms per second of real time; the solver uses *time_step* ms steps, records plot data every *sstep* ms, and limits GUI refreshes to *max_fps* frames per second.
* **Activation trace:** Shows the time-varying activation (gate) values of the model's currents. It uses the same scrolling time window as the voltage trace.
* **Voltage clamp:** Shows the current response to a voltage-clamp step. The clamp holds at *V\** and steps by *ΔV*; the plot includes the configured pre-step and post-step periods. In the example gui scripts, the voltage clamp settings can be changed in the clamp tab on the right-hand side.
* **Input sensitivity:** Shows how a selected current changes with voltage as a model parameter is varied, i.e. *∂Iᵢ/∂p*. Select parameter checkboxes in the controls to choose which sensitivities to display.
* **I-V curves:** Show current versus voltage over *vmin* to *vmax*, calculated using each current's gate timescale and the current model parameters. The plots also show the applied current and, when enabled and in range, the resting fixed point.
* **Input conductance curves:** Show each selected current's input conductance as a function of voltage.
* **Activation functions:** Show each gate's steady-state activation, *x∞*, as a function of voltage.


# Export options

* **Live PyQtGraph panels:** Export the voltage trace, activation trace, voltage clamp, and sensitivity plots as PNG. Set the output width with `PYQTGRAPH_EXPORT_WIDTH` (default 2400 pixels; valid range 100–8192) and the axis and legend font size with `PYQTGRAPH_FONT_SIZE` in `gui_utilities.py`. Exported cosmetic pen widths are scaled with the image width.
* **Matplotlib curve groups:** Export I-V, input-conductance, or activation-function plots as a multi-page PDF (one plot per page) or EPS. When a group contains multiple plots, EPS exports are numbered files.
* **CSV data:** Export voltage and activation traces, voltage-clamp and sensitivity data, and the I-V, input-conductance, and activation-function curves. Files are comma-separated with a header row; the export dialog accepts `.csv` or `.txt` filenames.


## Project files

* `neuron_model.py` - neuron, conductance, gate, and solver definitions.
* `gui_utilities.py` - PyQt6 GUI and plotting utilities.
* `run_gui.py` - OECT-based neuron example.
* `run_gui_Na_pK.py` - sodium/potassium HH model example.
* `requirements.txt` - runtime dependencies for the PyQt6 interfaces.

## Attribution and license

This repository retains the original MIT license and copyright notice from the original project.
The original project is available at [github.com/lukaribar/Circuit-Neuromodulation](https://github.com/lukaribar/Circuit-Neuromodulation).