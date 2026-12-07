"""
PyQt6 GUI for a traditional Na,p + K conductance model.
"""

import numpy as np

from gui_utilities import PyQtGUI
from neuron_model import Neuron

# Membrane and applied current
C_mem = 1.0        # µF
I_app = 10.0       # µA

# Leak conductance
E_L = -80.0        # mV
gL = 8.0           # mS

# Persistent sodium conductance
gNa = 20.0         # mS
E_Na = 60.0        # mV
Na_V_half = -20.0  # mV
Na_k = 15.0        # mV
Na_tau = 1.0       # ms

# Potassium conductance
gK = 10.0          # mS
E_K = -90.0        # mV
K_V_half = -25.0   # mV
K_k = 5.0          # mV
K_tau = 25.0       # ms

# Simulation and plotting ranges
V_min = -100.0     # mV
V_max = 80.0       # mV
V_range = np.linspace(V_min, V_max, 100)  # mV
sim_window = 500.0  # ms
time_step = min(Na_tau, K_tau) / 25.0  # ms
sim_step = sim_window / 90.0  # ms

# Build the neuron using the existing conductance and logistic gate types.
neuron = Neuron(C=C_mem)
leak = neuron.add_conductance(gL, E_L)
na = neuron.add_conductance(gNa, E_Na)
na_gate = na.add_gate(Na_k, Na_V_half, Na_tau, v0=None)
k = neuron.add_conductance(gK, E_K)
k_gate = k.add_gate(K_k, K_V_half, K_tau, v0=None)

gui = PyQtGUI(
    neuron,
    i0=I_app,
    vmin=V_min,
    vmax=V_max,
    dv=0.1,  # mV
    time_step=time_step,
    plot_fixed_point=True,
    ymin=-100.0,
    ymax=100.0,
    sstep=sim_step,
    tint=sim_window,
    window_size=(900, 600),
)

# Add simulation, clamp, steady-state, and activation plots.
gui.add_sim_plot()
gui.add_activation_plot(
    activation_color_indices=(3, 2),
    activation_names=("Na,p", "K"),
)
gui.add_voltage_clamp_plot()
gui.add_input_sensitivity_plot()
gui.add_IV_curve(neuron, "Na,p", timescale_source=na_gate, color_index=(3, 5))
gui.add_IV_curve(neuron, "K", timescale_source=k_gate, color_index=(2, 5))
gui.add_Gi_curve(neuron, "Na,p", [1], V_range, color_index=3)
gui.add_Gi_curve(neuron, "K", [2], V_range, color_index=2)
gui.add_activation_curve("Na,p", na_gate, V_range, color_index=3)
gui.add_activation_curve("K", k_gate, V_range, color_index=2)

# Controls
na_tab = gui.add_tab("Na,p")
k_tab = gui.add_tab("K")
leak_tab = gui.add_tab("Leak")
neuron_tab = gui.add_tab("Neuron")
clamp_tab = gui.add_tab("V Clamp")

gui.add_label("Persistent sodium current", tab_name=na_tab)
gui.add_parameter_slider(
    "tau", na_gate, "timescale", 0.1, None, Na_tau,
    unit="ms", tab_name=na_tab,
)
gui.add_parameter_slider(
    "g_max", na, "g_max", 0.0, None, gNa,
    unit="mS", tab_name=na_tab,
)
gui.add_parameter_slider(
    "E_rev", na, "E_rev", None, None, E_Na,
    unit="mV", tab_name=na_tab,
)
gui.add_parameter_slider(
    "V_1/2", na_gate, "voff", None, None, Na_V_half,
    unit="mV", tab_name=na_tab, sensitivity_element=na,
)
gui.add_parameter_slider(
    "k", na_gate, "k", None, None, Na_k,
    unit="mV", tab_name=na_tab, sensitivity_element=na,
)

gui.add_label("Potassium current", tab_name=k_tab)
gui.add_parameter_slider(
    "tau", k_gate, "timescale", 0.1, None, K_tau,
    unit="ms", tab_name=k_tab,
)
gui.add_parameter_slider(
    "g_max", k, "g_max", 0.0, None, gK,
    unit="mS", tab_name=k_tab,
)
gui.add_parameter_slider(
    "E_rev", k, "E_rev", None, None, E_K,
    unit="mV", tab_name=k_tab,
)
gui.add_parameter_slider(
    "V_1/2", k_gate, "voff", None, None, K_V_half,
    unit="mV", tab_name=k_tab, sensitivity_element=k,
)
gui.add_parameter_slider(
    "k", k_gate, "k", None, None, K_k,
    unit="mV", tab_name=k_tab, sensitivity_element=k,
)

gui.add_label("Leak current", tab_name=leak_tab)
gui.add_parameter_slider(
    "g_max", leak, "g_max", 0.0, None, gL,
    unit="mS", tab_name=leak_tab,
)
gui.add_parameter_slider(
    "E_rev", leak, "E_rev", None, None, E_L,
    unit="mV", tab_name=leak_tab,
)

gui.add_label("Neuron parameters", tab_name=neuron_tab)
gui.add_iapp_slider(None, None, tab_name=neuron_tab)
gui.add_slider("C", 0.1, None, C_mem, gui.update_membrane_capacitance, unit="µF", tab_name=neuron_tab, update_curves=False)
gui.add_sim_speed_slider(0.1, 10000.0, 45.0, tab_name=neuron_tab)

gui.add_label("Voltage clamp", tab_name=clamp_tab)
gui.add_slider("V*", -100.0, 100.0, gui.clamp_v_star, gui.set_clamp_v_star, unit="mV", tab_name=clamp_tab, update_curves=False, sensitivity=False)
gui.add_slider("dV", 0.1, 20.0, gui.clamp_delta_v, gui.set_clamp_delta_v, unit="mV", tab_name=clamp_tab, update_curves=False, sensitivity=False)

gui.add_button("Pause", gui.pause)
gui.add_button("Reset", gui.reset)
gui.add_export_button("V Trace", lambda: gui.export_plot("simulation"), column=0)
gui.add_export_button("Activation", lambda: gui.export_plot("activation"), column=0)
gui.add_export_button("V Clamp", lambda: gui.export_plot("voltage_clamp"), column=0)
gui.add_export_button("Sensitivity", lambda: gui.export_plot("sensitivity"), column=0)
gui.add_export_button("IV", lambda: gui.export_curve_group("iv"), column=0)
gui.add_export_button("Input g", lambda: gui.export_curve_group("gi"), column=0)
gui.add_export_button("Activation function", lambda: gui.export_curve_group("activation"), column=0)

gui.add_export_button("V Trace Data", lambda _checked=False: gui.export_voltage_dataset(), column=1)
gui.add_export_button("Activation Data", lambda _checked=False: gui.export_activation_dataset(), column=1)
gui.add_export_button("V Clamp Data", lambda _checked=False: gui.export_voltage_clamp_dataset(), column=1)
gui.add_export_button("Sensitivity Data", lambda _checked=False: gui.export_sensitivity_dataset(), column=1)
gui.add_export_button("IV Data", lambda _checked=False: gui.export_iv_dataset(), column=1)
gui.add_export_button("Input g Data", lambda _checked=False: gui.export_gi_dataset(), column=1)
gui.add_export_button("Activation function Data", lambda _checked=False: gui.export_activation_curve_dataset(), column=1)


gui.run([0])
