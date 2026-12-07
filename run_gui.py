"""
PyQt-based DA GUI for neuron conductance simulation.
"""

from gui_utilities import PyQtGUI
from neuron_model import Neuron
import numpy as np

# Fast "Na,p" channel
kappa_C1 = 6.0      # mS
kappa_D1 = 7.0      # mV
E_rev1 = 45.0       # mV
V_Ta1 = -10.0       # mV
V_u_lo1 = -60.0     # mV
V_u_hi1 = 80.0      # mV
V_u_half1 = 8.5     # mV
k1_u = 4.0          # mV

# Slow "K" channel
kappa_C2 = 30.0     # mS
kappa_D2 = 2.0      # mV
E_rev2 = 0.0        # mV
V_Ta2 = 10.0       # mV

# Leak conductance
gL = 0.0           # mS
E_revL = 0.0       # mV

# Global settings
I0 = 30.0          # uA
C_mem = 1.0        # uF

# Timescales
tau_f = 1.0          # ms
tau_s = 25.0         # ms
tlow = min(tau_f, tau_s) / 25.0  # ms

# Simulation settings
sim_speed = 30.0     # ms/s
sim_window = 250.0   # ms
sim_step = sim_window / 90.0  # ms

# Voltage range
V_min = -5.0         # mV
V_max = 25.0        # mV
dv = 0.01           # mV
V_range = np.arange(V_min, V_max, dv)

neuron = Neuron(C=C_mem)
R = neuron.add_conductance(1.0) # Unit membrane conductance (mS)

# Fast inward
fast_da = neuron.add_da_conductance(
    kappa_C=kappa_C1,
    kappa_D=kappa_D1,
    V_Ta=V_Ta1,
    E_rev=E_rev1,
    V_u_lo=V_u_lo1,
    V_u_hi=V_u_hi1,
    V_u_half=V_u_half1,
    k_u=k1_u,
)
fast_gate = fast_da.add_gate(tau_f, v0=None, inward=True)

# Slow outward
slow_da = neuron.add_da_conductance(
    kappa_C=kappa_C2,
    kappa_D=kappa_D2,
    V_Ta=V_Ta2,
    E_rev=E_rev2,
)
slow_gate = slow_da.add_gate(tau_s, v0=None, inward=False)

leak = neuron.add_conductance(gL, E_revL)

gui = PyQtGUI(
    neuron,
    i0=I0,
    vmin=V_min,
    vmax=V_max,
    dv=dv,
    time_step=tlow,
    plot_fixed_point=True,
    ymin=-100.0,
    ymax=100.0,
    sstep=sim_step,
    tint=sim_window,
    window_size=(900, 600),
)

# Add plotting panels
gui.add_sim_plot()
gui.add_activation_plot(
    activation_color_indices=(3, 2),
    activation_names=("Fast", "Slow"),
)
gui.add_voltage_clamp_plot()
gui.add_input_sensitivity_plot()
gui.add_IV_curve(neuron, "Fast", timescale_source=fast_gate, color_index=(3, 5))
gui.add_IV_curve(neuron, "Slow", timescale_source=slow_gate, color_index=(2, 5))
gui.add_Gi_curve(neuron, "Fast", [1], V_range, color_index=3)
gui.add_Gi_curve(neuron, "Slow", [2], V_range, color_index=2)
gui.add_activation_curve("Fast", fast_gate, V_range, color_index=3)
gui.add_activation_curve("Slow", slow_gate, V_range, color_index=2)

# Create tabs for controls
fast_tab = gui.add_tab("Fast")
slow_tab = gui.add_tab("Slow")
leak_tab = gui.add_tab("Leak")
neuron_tab = gui.add_tab("Neuron")

# Fast tab controls
gui.add_label("Fast positive channel", tab_name=fast_tab)
gui.add_slider("timescale", 0.1, None, tau_f, lambda v: setattr(fast_gate, "timescale", v), unit="ms", tab_name=fast_tab)
gui.add_parameter_slider("κ_C", fast_da, "kappa_C", 0.1, None, kappa_C1, unit="mS", tab_name=fast_tab)
gui.add_parameter_slider("κ_D", fast_da, "kappa_D", 0.1, None, kappa_D1, unit="mV", tab_name=fast_tab)
gui.add_parameter_slider("E_rev", fast_da, "E_rev", None, None, E_rev1, unit="mV", tab_name=fast_tab)
gui.add_parameter_slider("V_Ta", fast_da, "V_Ta", None, None, V_Ta1, unit="mV", tab_name=fast_tab)
gui.add_parameter_slider("V_u_lo", fast_da, "V_u_lo", None, None, V_u_lo1, unit="mV", tab_name=fast_tab)
gui.add_parameter_slider("V_u_hi", fast_da, "V_u_hi", None, None, V_u_hi1, unit="mV", tab_name=fast_tab)
gui.add_parameter_slider("V_u_half", fast_da, "V_u_half", None, None, V_u_half1, unit="mV", tab_name=fast_tab)
gui.add_parameter_slider("k_u", fast_da, "k_u", 0.1, None, k1_u, unit="mV", tab_name=fast_tab)

# Slow tab controls
gui.add_label("Slow negative channel", tab_name=slow_tab)
gui.add_slider("timescale", 0.1, None, tau_s, lambda v: setattr(slow_gate, "timescale", v), unit="ms", tab_name=slow_tab)
gui.add_parameter_slider("κ_C", slow_da, "kappa_C", 0.1, None, kappa_C2, unit="mS", tab_name=slow_tab)
gui.add_parameter_slider("κ_D", slow_da, "kappa_D", 0.1, None, kappa_D2, unit="mV", tab_name=slow_tab)
gui.add_parameter_slider("E_rev", slow_da, "E_rev", None, None, E_rev2, unit="mV", tab_name=slow_tab)
gui.add_parameter_slider("V_Ta", slow_da, "V_Ta", None, None, V_Ta2, unit="mV", tab_name=slow_tab)

# Leak tab controls
gui.add_label("Leak channel", tab_name=leak_tab)
gui.add_parameter_slider("E_rev", leak, "E_rev", None, None, E_revL, unit="mV", tab_name=leak_tab)
gui.add_parameter_slider("g_max", leak, "g_max", 0.0, None, gL, unit="mS", tab_name=leak_tab)

# Neuron tab controls
gui.add_label("Neuron parameters", tab_name=neuron_tab)
gui.add_iapp_slider(None, None, tab_name=neuron_tab)
gui.add_slider("C", 0.1, None, C_mem, gui.update_membrane_capacitance, unit="µF", tab_name=neuron_tab, update_curves=False)
gui.add_sim_speed_slider(0.1, 10000.0, sim_speed, tab_name=neuron_tab)

# Voltage clamp tab controls
clamp_tab = gui.add_tab("V Clamp")
gui.add_label("Voltage clamp", tab_name=clamp_tab)
gui.add_slider("V*0", -100.0, 100.0, gui.clamp_v_star, gui.set_clamp_v_star, unit="mV", tab_name=clamp_tab, update_curves=False, sensitivity=False)
gui.add_slider("ΔV", 0.1, 20.0, gui.clamp_delta_v, gui.set_clamp_delta_v, unit="mV", tab_name=clamp_tab, update_curves=False, sensitivity=False)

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
