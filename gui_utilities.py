"""
PyQt-based GUI utilities for neural conductance simulation.
"""

import os
import time
from collections import deque
from typing import Optional

os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts=false")

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
pg.setConfigOptions(antialias=True, useOpenGL=True, foreground="k")
from pyqtgraph.exporters import ImageExporter
from scipy.integrate import solve_ivp
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib as mpl

UI_COLORS = [
    "#212e4f",  # space indigo
    "#00788f",  # cerulean
    "#429987",  # seagrass
    "#c98c2e",  # mustard
    "#c26133",  # orange
]
PYQTGRAPH_FONT_SIZE = 10
PYQTGRAPH_EXPORT_WIDTH = 2400  # Output pixel width; valid range is 100-8192.


class _SingleStepSpinBox(QtWidgets.QDoubleSpinBox):
    """Prevent a held mouse press from being interpreted as multiple clicks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mouse_press_active = False
        self._mouse_step_applied = False

    def mousePressEvent(self, event):
        self._mouse_press_active = True
        self._mouse_step_applied = False
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self._mouse_press_active = False
        self._mouse_step_applied = False

    def stepBy(self, steps):
        if self._mouse_press_active:
            if self._mouse_step_applied:
                return
            self._mouse_step_applied = True
        super().stepBy(steps)

    def wheelEvent(self, event):
        event.ignore()


def _configure_matplotlib_text_rendering():
    """Enable LaTeX rendering only when requested and available."""
    use_tex = os.environ.get("MPL_USE_TEX", "0").lower() in {"1", "true", "yes", "on"}
    mpl.rcParams["text.usetex"] = use_tex
    if use_tex:
        try:
            mpl.rcParams["text.latex.preamble"] = r"\\usepackage{amsmath}"
        except Exception:
            pass


mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=UI_COLORS)
_configure_matplotlib_text_rendering()


def _style_plot_legend(legend):
    """Give plot legends an opaque background"""
    legend.setBrush(pg.mkBrush("w"))
    legend.setPen(pg.mkPen("#808080", width=1))
    legend.setLabelTextSize(f"{PYQTGRAPH_FONT_SIZE}pt")


def _configure_pyqtgraph_axes(plot_widget):
    """Use black axes and labels on a white pyqtgraph plot"""
    font = QtGui.QFont()
    font.setPointSize(PYQTGRAPH_FONT_SIZE)
    for axis_name in ("left", "bottom", "right", "top"):
        axis = plot_widget.getAxis(axis_name)
        axis.setPen(pg.mkPen("k"))
        axis.setTextPen(pg.mkPen("k"))
        axis.setTickPen(pg.mkPen("k"))
        axis.setStyle(tickFont=font)
        axis.label.setFont(font)

class PyQtGUI:
    """
    Graphical user interface class with methods for plotting the IV curves and
    simulation results along with methods for adding sliders and buttons for
    changing the neuronal parameters.

    args:
        system: Neuron or Network class to be simulated

    kwargs:
        vmin, vmax, dv: voltage range of the IV curves
        dv: voltage step size for the IV curves
        i0: initial applied current
        plot_fixed_point: set to True to plot the fixed point in the I_ss
        time_step: Euler solver step size in ms
        sim_speed: speed of the simulation in ms/s
        ymin, ymax: voltage range for the time plot
        sstep: simulation step interval in ms
        tint: time window of the simulation plot in ms
        max_fps: maximum frames per second for the time plot
        window_size: optional initial window size as a (width, height) tuple in pixels
        solver_method: ODE solver method for the simulation (default: Euler)
        clamp_v_star: holding voltage for the voltage clamp
        clamp_delta_v: voltage step for the voltage clamp
        clamp_pre_step: duration of the pre-step in ms
        clamp_post_step: duration of the post-step in ms
    """
    _params = {
        "vmin": -3,
        "vmax": 3.1,
        "dv": 0.1,
        "i0": 0,
        "plot_fixed_point": False,
        "time_step": 0.01,  # ms
        "sim_speed": 45.0,
        "ymin": -100,
        "ymax": 100,
        "sstep": 1,  # ms
        "tint": 100,  # ms
        "max_fps": 144,
        "window_size": None,
        "solver_method": "Euler",
        "clamp_v_star": 0.0,
        "clamp_delta_v": 10.0,
        "clamp_pre_step": 3.0,  # ms
        "clamp_post_step": 150.0,  # ms
    }

    def __init__(self, system, **kwargs):
        self.__dict__.update(self._params)
        self.__dict__.update(kwargs)

        self.system = system
        self.V = np.arange(self.vmin, self.vmax, self.dv)
        vrange = self.vmax - self.vmin
        self.V_extended = np.arange(
            self.vmin - vrange / 2, self.vmax + vrange / 2, self.dv
        )

        self.i_app_const = self.i0
        self.i_app = lambda t: self.i_app_const

        self.IV_curves = []
        self.IV_size = 0
        self.Gi_curves = []
        self.Gi_size = 0
        self.activation_items = []
        self.activation_canvases = []
        self.axs_activation = []
        self.iv_canvases = []
        self.gi_canvases = []
        self.colors = UI_COLORS.copy()
        self.sliders = []

        self.v_rest = 0
        self.I_ss_rest = 0

        self.app = QtWidgets.QApplication.instance()
        if self.app is None:
            self.app = QtWidgets.QApplication([])
            self._created_app = True
        else:
            self._created_app = False

        self.fig = Figure()
        self.canvas = FigureCanvas(self.fig)

        self.axs_iv = []
        self.axs_Gi = []
        self.axsim = None
        self.sim_graph = None
        self.activation_graph = None
        self.clamp_graph = None
        self.clamp_trace = None
        self.clamp_times = []
        self.clamp_currents = []
        self.sensitivity_lines = {}
        self.sensitivity_parameters = []
        self.sim_idx = 1
        self._clamp_dirty = True
        self._sensitivity_dirty = True
        self.activation_trace_sources = []
        self.activation_line_list = []
        self.activation_ydata_list = []
        self._activation_color_indices = None
        self._activation_names = None

        self.pause_value = False
        self._run_started = False
        self._tab_layouts = {}

        self.window = QtWidgets.QMainWindow()
        self.window.setWindowTitle("Neuron DA PyQt GUI")
        self._build_ui()

        self.timer = QtCore.QTimer(self.window)
        self.timer.timeout.connect(self._on_timer)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.window.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)
        
        # Vertically aligned simulation and steady state plots
        self.fig_canvas = QtWidgets.QWidget()
        self.fig_layout = QtWidgets.QVBoxLayout(self.fig_canvas)
        main_layout.addWidget(self.fig_canvas, stretch=3)

        # Topmost tabs for simulation and clamp plots
        self.sim_tabs = QtWidgets.QTabWidget()

        self.Vtrace_panel = QtWidgets.QWidget()
        self.plot_layout = QtWidgets.QHBoxLayout(self.Vtrace_panel)
        self.plot_layout.setContentsMargins(8, 8, 8, 8)
        self.plot_layout.setSpacing(8)
        self.sim_tabs.addTab(self.Vtrace_panel, "V trace")

        self.activation_panel = QtWidgets.QWidget()
        self.activation_trace_layout = QtWidgets.QHBoxLayout(self.activation_panel)
        self.activation_trace_layout.setContentsMargins(8, 8, 8, 8)
        self.activation_trace_layout.setSpacing(8)
        self.sim_tabs.addTab(self.activation_panel, "Activation")

        self.clamp_panel = QtWidgets.QWidget()
        self.clamp_layout = QtWidgets.QHBoxLayout(self.clamp_panel)
        self.clamp_layout.setContentsMargins(8, 8, 8, 8)
        self.clamp_layout.setSpacing(8)
        self.sim_tabs.addTab(self.clamp_panel, "Voltage clamp")
        
        self.sensitivity_panel = QtWidgets.QWidget()
        self.sensitivity_layout = QtWidgets.QHBoxLayout(self.sensitivity_panel)
        self.sensitivity_layout.setContentsMargins(8, 8, 8, 8)
        self.sensitivity_layout.setSpacing(8)
        self.sim_tabs.addTab(self.sensitivity_panel, "Input sensitivity")

        self.sim_tabs.currentChanged.connect(self._on_sim_tab_changed)

        self.fig_layout.addWidget(self.sim_tabs)

        # Tabs for IV, Gi, and activation curves
        self.plot_tabs = QtWidgets.QTabWidget()

        self.iv_tab = QtWidgets.QWidget()
        self.iv_layout = QtWidgets.QHBoxLayout(self.iv_tab)
        self.iv_layout.setContentsMargins(8, 8, 8, 8)
        self.iv_layout.setSpacing(8)
        self.plot_tabs.addTab(self.iv_tab, "IV")

        self.gi_tab = QtWidgets.QWidget()
        self.gi_layout = QtWidgets.QHBoxLayout(self.gi_tab)
        self.gi_layout.setContentsMargins(8, 8, 8, 8)
        self.gi_layout.setSpacing(8)
        self.plot_tabs.addTab(self.gi_tab, "Input g")

        self.activation_tab = QtWidgets.QWidget()
        self.activation_layout = QtWidgets.QHBoxLayout(self.activation_tab)
        self.activation_layout.setContentsMargins(8, 8, 8, 8)
        self.activation_layout.setSpacing(8)
        self.plot_tabs.addTab(self.activation_tab, "Activation function")
        self.plot_tabs.setStyleSheet("QTabWidget::pane { background: white; }")
        for plot_tab in (self.iv_tab, self.gi_tab, self.activation_tab):
            plot_tab.setStyleSheet("background: white;")

        self.fig_layout.addWidget(self.plot_tabs)

        self.control_panel = QtWidgets.QWidget()
        self.control_panel.setFixedWidth(320)
        control_layout = QtWidgets.QVBoxLayout(self.control_panel)
        self.tabs = QtWidgets.QTabWidget()
        control_layout.addWidget(self.tabs)

        self.button_bar = QtWidgets.QWidget()
        button_layout = QtWidgets.QHBoxLayout(self.button_bar)
        control_layout.addWidget(self.button_bar)

        export_label = QtWidgets.QLabel("Export")
        export_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        control_layout.addWidget(export_label)

        export_scroll_area = QtWidgets.QScrollArea()
        export_scroll_area.setWidgetResizable(True)
        export_scroll_area.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        export_scroll_area.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        export_scroll_content = QtWidgets.QWidget()
        export_layout = QtWidgets.QGridLayout(export_scroll_content)
        export_layout.setColumnStretch(0, 1)
        export_layout.setColumnStretch(1, 1)
        export_layout.addWidget(QtWidgets.QLabel("Figure"), 0, 0)
        export_layout.addWidget(QtWidgets.QLabel("Data"), 0, 1)
        export_scroll_area.setWidget(export_scroll_content)
        control_layout.addWidget(export_scroll_area)

        self._export_button_layout = export_layout
        self._export_button_counts = [1, 1]

        control_layout.addStretch()
        main_layout.addWidget(self.control_panel, stretch=1)

        self._control_layout = control_layout
        self._button_layout = button_layout

    def add_tab(self, name):
        page = QtWidgets.QWidget()
        page_layout = QtWidgets.QVBoxLayout(page)
        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll_area.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        scroll_area.setWidget(content)
        page_layout.addWidget(scroll_area)
        self.tabs.addTab(page, name)
        self._tab_layouts[name] = layout
        return name

    def add_sim_plot(self):
        self.sim_graph = pg.PlotWidget()
        self.sim_graph.setBackground("w")
        _configure_pyqtgraph_axes(self.sim_graph)
        self.sim_graph.showGrid(x=True, y=True, alpha=0.3)
        self.sim_graph.setLabel("left", "V", units="mV")
        self.sim_graph.setLabel("bottom", "t", units="ms")
        self.sim_graph.addLegend(offset=(10, 10))
        self.sim_graph.setXRange(0, self.tint)
        self.sim_graph.setLimits(xMin=0, xMax=self.tint)
        self.sim_graph.setAntialiasing(True)
        self.plot_layout.insertWidget(0, self.sim_graph)


    def add_activation_plot(self, activation_color_indices=None, activation_names=None):
        if activation_color_indices is not None:
            self._activation_color_indices = activation_color_indices
        if activation_names is not None:
            self._activation_names = activation_names

        self.activation_graph = pg.PlotWidget()
        self.activation_graph.setBackground("w")
        _configure_pyqtgraph_axes(self.activation_graph)
        self.activation_graph.showGrid(x=True, y=True, alpha=0.3)
        self.activation_graph.setLabel("left", "Activation", units="-")
        self.activation_graph.setLabel("bottom", "t", units="ms")
        self.activation_legend = self.activation_graph.addLegend(offset=(10, 10))
        _style_plot_legend(self.activation_legend)
        self.activation_graph.setXRange(0, self.tint)
        self.activation_graph.setLimits(xMin=0, xMax=self.tint)
        self.activation_graph.setAntialiasing(True)
        self.activation_trace_layout.addWidget(self.activation_graph)

    def add_voltage_clamp_plot(self):
        if not hasattr(self, "clamp_layout"):
            return
        self.clamp_graph = pg.PlotWidget()
        self.clamp_graph.setBackground("w")
        _configure_pyqtgraph_axes(self.clamp_graph)
        self.clamp_graph.showGrid(x=True, y=True, alpha=0.3)
        self.clamp_graph.setLabel("left", "I", units="µA")
        self.clamp_graph.setLabel("bottom", "t", units="ms")
        self.clamp_graph.setXRange(-self.clamp_pre_step, self.clamp_post_step)
        self.clamp_graph.setLimits(xMin=-self.clamp_pre_step, xMax=self.clamp_post_step)
        self.clamp_graph.setAntialiasing(True)
        self.clamp_layout.addWidget(self.clamp_graph)
        self.update_voltage_clamp_plot()

    def add_input_sensitivity_plot(self):
        if not hasattr(self, "sensitivity_layout"):
            return
        self.sensitivity_graph = pg.PlotWidget()
        self.sensitivity_graph.setBackground("w")
        _configure_pyqtgraph_axes(self.sensitivity_graph)
        self.sensitivity_graph.showGrid(x=True, y=True, alpha=0.3)
        self.sensitivity_graph.setLabel(
            "left", "∂Iᵢ/∂p"
        )
        self.sensitivity_graph.setLabel("bottom", "V", units="mV")
        self.sensitivity_legend = self.sensitivity_graph.addLegend(offset=(10, 10))
        _style_plot_legend(self.sensitivity_legend)
        self.sensitivity_graph.setXRange(self.vmin, self.vmax)
        self.sensitivity_graph.setLimits(xMin=self.vmin, xMax=self.vmax)
        self.sensitivity_graph.setAntialiasing(True)
        self.sensitivity_layout.addWidget(self.sensitivity_graph)
        self.update_input_sensitivity_plot()

    def add_IV_curve(
        self, neuron, name, timescale_source=None, color_index=None
    ):
        self.IV_size += 1
        if color_index is None:
            color_index = (1, self.IV_size % len(self.colors) + 1)
        if (
            len(color_index) != 2
            or any(index < 1 or index > len(self.colors) for index in color_index)
        ):
            raise ValueError(
                f"color_index must contain two values from 1 to {len(self.colors)}"
            )
        iv_colors = [self.colors[index - 1] for index in color_index]

        fig = Figure(layout="constrained")
        #fig.tight_layout()
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        ax.set_xlabel(r"V [mV]")
        ax.set_ylabel(r"I [$\mu$A]")
        ax.set_title(name)

        self.axs_iv.append(ax)
        self.iv_canvases.append(canvas)
        self.IV_curves.append(
            IV_curve(
                neuron,
                name,
                self.V,
                iv_colors,
                timescale_source=timescale_source,
            )
        )

        self.iv_layout.addWidget(canvas)
        self.update_IV_curves()

    def add_Gi_curve(self, neuron, name, idx, V_range, color_index=1):
        self.Gi_size += 1
        if not 1 <= color_index <= len(self.colors):
            raise ValueError(f"color_index must be from 1 to {len(self.colors)}")
        fig = Figure(layout="constrained")
        #fig.tight_layout()
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        ax.set_xlabel(r"V [mV]")
        ax.set_ylabel(r"$G_i$ [ms$^{-1}$]")
        ax.set_title(name)

        self.axs_Gi.append(ax)
        self.gi_canvases.append(canvas)
        self.Gi_curves.append(
            Gi_curve(neuron, name, idx, V_range, self.colors[color_index - 1])
        )
        self.gi_layout.addWidget(canvas)
        self.update_Gi_curves()

    def add_activation_curve(self, name, gate, V_range, color_index=1):
        if not 1 <= color_index <= len(self.colors):
            raise ValueError(f"color_index must be from 1 to {len(self.colors)}")
        fig = Figure(layout="constrained")
        #fig.tight_layout()
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        ax.set_xlabel("V [mV]")
        ax.set_ylabel(r"$x_\infty,i$ [-]")
        ax.set_title(name)

        self.activation_items.append(
            (name, gate, np.asarray(V_range, dtype=float), self.colors[color_index - 1])
        )
        self.axs_activation.append(ax)
        self.activation_canvases.append(canvas)
        self.activation_layout.addWidget(canvas)
        self.update_activation_curves()

    def update_IV_curves(self):
        self.update_fixed_point()
        for idx, (iv_curve, ax) in enumerate(zip(self.IV_curves, self.axs_iv)):
            iv_curve.update(self.v_rest)
            ax.cla()
            ax.set_xlabel("V [mV]")
            ax.set_ylabel("I [mA]")
            ax.set_title(iv_curve.name)
            curve_label = {
                "fast": r"$\mathcal{I}^f$",
                "slow": r"$\mathcal{I}^s$",
            }.get(iv_curve.name.casefold(), iv_curve.name)
            for segment_idx, s in enumerate(iv_curve.segments):
                i1 = s.start
                i2 = s.end
                ax.plot(
                    self.V[i1 : i2 + 1],
                    np.asarray(iv_curve.I[i1 : i2 + 1]) / 1000,
                    s.color,
                    label=curve_label if segment_idx == 0 else "_nolegend_",
                )
            if (
                iv_curve.cols[0] != iv_curve.cols[1]
                and any(
                    segment.color == iv_curve.cols[1]
                    for segment in iv_curve.segments
                )
            ):
                ax.plot([], [], color=iv_curve.cols[1], label=r"$\partial\mathcal{I}/\partial V < 0$")
            ax.axvline(
                self.v_rest,
                color=self.colors[3],
                label=r"$V_0$",
            )

        self.axs_iv[-1].plot(
            self.V,
            np.ones(len(self.V)) * (self.i_app_const / 1000),
            self.colors[0],
            label=r"$I_{\mathrm{app}}$",
        )
        if self.plot_fixed_point and (self.vmin < self.v_rest < self.vmax):
            self.axs_iv[-1].plot(
                self.v_rest,
                self.I_ss_rest / 1000,
                self.colors[0],
                marker=".",
                markersize=10,
            )
        for ax in self.axs_iv:
            ax.margins(x=0.1, y=0.1)
            ax.legend()
        for canvas in self.iv_canvases:
            canvas.draw_idle()

    def update_Gi_curves(self):
        eps = 1e-3
        for Gi_curve_obj, ax in zip(self.Gi_curves, self.axs_Gi):
            Gi_curve_obj.update(eps)
            ax.cla()
            ax.set_xlabel("V [mV]")
            ax.set_ylabel(r"$\tilde{g}_i$ [ms$^{-1}$]")
            ax.set_title(Gi_curve_obj.name)
            ax.plot(
                np.asarray(Gi_curve_obj.V_range),
                np.asarray(Gi_curve_obj.Gi),
                Gi_curve_obj.color,
            )
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(min(ymin, 0), max(ymax, 0))
        for canvas in self.gi_canvases:
            canvas.draw_idle()

    def update_activation_curves(self):
        for (name, gate, V_range, color), ax in zip(
            self.activation_items, self.axs_activation
        ):
            ax.cla()
            ax.set_xlabel("V [mV]")
            ax.set_ylabel(r"$x_\infty$ [-]")
            ax.set_title(name)
            ax.plot(V_range, gate.x_inf(V_range), color)
            ax.set_xlim(self.vmin, self.vmax)
            ax.set_ylim(-0.1, 1.1)
        for canvas in self.activation_canvases:
            canvas.draw_idle()

    def update_fixed_point(self):
        I_ss = self.system.IV_ss(self.V_extended)
        zero_crossings = np.where(np.diff(np.sign(I_ss - self.i_app_const)))[0]
        if zero_crossings.size != 0:
            vdiff = abs(self.V_extended[zero_crossings] - self.v_rest)
            index = zero_crossings[vdiff.argmin()]
            self.v_rest = (
                self.V_extended[index] + self.V_extended[index + 1]
            ) / 2
            self.I_ss_rest = (I_ss[index] + I_ss[index + 1]) / 2

    def update_membrane_capacitance(self, val):
        setattr(self.system, "C", float(val))
        self._sensitivity_dirty = True
        if getattr(self, "_run_started", False):
            try:
                self.system.set_solver(self.solver_method, self.i_app, 0, self.sstep, dt=self.time_step)
            except Exception:
                pass

            if hasattr(self, "tdata"):
                self.tdata.clear()
                for ydata in self.ydata_list:
                    ydata.clear()
                for ydata in self.activation_ydata_list:
                    ydata.clear()
                for line in self.line_list:
                    line.setData([], [])
                for line in self.activation_line_list:
                    line.setData([], [])
                if self.sim_graph is not None:
                    self.sim_graph.setXRange(0, self.tint)
                self.canvas.draw_idle()
                self.update_Gi_curves()

    def update_iapp(self, val):
        self.i_app_const = val
        self.i_app = lambda t: val
        self._clamp_dirty = True
        self._sensitivity_dirty = True
        self.update_IV_curves()
        self.update_Gi_curves()

    def update_val(self, val, update_method):
        update_method(val)
        self._clamp_dirty = True
        self._sensitivity_dirty = True
        self.update_IV_curves()
        self.update_Gi_curves()
        self.update_activation_curves()
        if self.sim_tabs.currentIndex() == 3:
            self.update_input_sensitivity_plot()

    def update_sim_speed(self, val):
        self.sim_speed = val

    def _clamp_equilibrium_y0(self, v_hold):
        """
        Return a state vector whose gate states are at steady-state for v_hold.
        For any first-order element dx/dt = (target(V) - x) / tau, the
        equilibrium satisfies x_eq = x + dynamics(V, x) * tau, exactly.
        """
        y = np.array(self.system.get_init_conditions(), dtype=float)
        y[0] = v_hold
        for element in self.system.state_elements:
            x = y[element.v_index]
            tau = element.timescale if element.timescale != 0 else 1.0
            y[element.v_index] = x + element.dynamics(v_hold, x) * tau
        return y

    def _clamp_times(self, start, stop, dt):
        """Create clamp sample times with an exact sample at the step time."""
        times = np.arange(start, stop + dt, dt)
        zero_index = np.argmin(np.abs(times))
        if np.isclose(times[zero_index], 0.0, atol=dt / 2):
            times[zero_index] = 0.0
        return times

    def simulate_voltage_clamp(self):
        v_hold = self.clamp_v_star
        v_step = self.clamp_v_star + self.clamp_delta_v
        if self.solver_method == "Euler":
            dt = self.time_step
            times = self._clamp_times(
                -self.clamp_pre_step, self.clamp_post_step, dt
            )
            currents = np.zeros_like(times, dtype=float)
            y = self._clamp_equilibrium_y0(v_hold)

            for idx, t in enumerate(times):
                Vmem = v_hold if t < 0 else v_step
                y[0] = Vmem
                currents[idx] = self.system.i_sum(y)
                if idx < len(times) - 1:
                    dy = np.zeros_like(y, dtype=float)
                    for element in self.system.state_elements:
                        dy[element.v_index] = element.dynamics(Vmem, y[element.v_index])
                    y[1:] += dy[1:] * dt

            return times, currents

        # Use an ODE solver for time-dependent gate states when available
        if len(self.system.state_elements) == 0:
            times = np.linspace(-self.clamp_pre_step, self.clamp_post_step, 500)
            times = np.sort(np.append(times, 0.0))
            currents = np.zeros_like(times, dtype=float)
            y_eq = self._clamp_equilibrium_y0(v_hold)
            for idx, t in enumerate(times):
                Vmem = v_hold if t < 0 else v_step
                y_eq[0] = Vmem
                currents[idx] = self.system.i_sum(y_eq)
            return times, currents

        times = self._clamp_times(
            -self.clamp_pre_step, self.clamp_post_step, self.time_step
        )
        y0 = self._clamp_equilibrium_y0(v_hold)[1:]

        def gate_dynamics(t, y_gate):
            Vmem = v_hold if t < 0 else v_step
            y_full = np.empty(len(self.system.y0), dtype=float)
            y_full[0] = Vmem
            y_full[1:] = y_gate
            return np.array(
                [element.dynamics(Vmem, y_full[element.v_index]) for element in self.system.state_elements],
                dtype=float,
            )

        sol = solve_ivp(
            gate_dynamics,
            (times[0], times[-1]),
            y0,
            method=self.solver_method,
            t_eval=times,
        )

        currents = np.zeros_like(times, dtype=float)
        for idx, t in enumerate(times):
            Vmem = v_hold if t < 0 else v_step
            y = np.empty(len(self.system.y0), dtype=float)
            y[0] = Vmem
            y[1:] = sol.y[:, idx]
            currents[idx] = self.system.i_sum(y)

        return times, currents

    @staticmethod
    def _clamp_plot_data(times, currents):
        """Add the pre-step endpoint so the discontinuity is drawn at t=0."""
        zero_indices = np.flatnonzero(times == 0.0)
        if len(zero_indices) != 1 or zero_indices[0] == 0:
            return times, currents

        zero_index = zero_indices[0]
        plot_times = np.insert(times, zero_index, 0.0)
        plot_currents = np.insert(currents, zero_index, currents[zero_index - 1])
        return plot_times, plot_currents

    def update_voltage_clamp_plot(self):
        if getattr(self, "clamp_graph", None) is None:
            return
        times, currents = self.simulate_voltage_clamp()
        self.clamp_times = list(times)
        self.clamp_currents = list(currents)
        plot_times, plot_currents = self._clamp_plot_data(times, currents)
        self.clamp_graph.clear()
        self.clamp_graph.plot(
            plot_times,
            plot_currents,
            pen=pg.mkPen(color=self.colors[0], width=1.5),
            antialias=True,
        )
        self.clamp_graph.setXRange(-self.clamp_pre_step, self.clamp_post_step)
        self._clamp_dirty = False
        self._sensitivity_dirty = True

    def _parameter_sensitivity(self, parameter):
        """Return dI_i(V)/dp for the channel associated with a parameter."""
        widget = parameter["widget"]
        update_method = parameter["update_method"]
        element = parameter["element"]
        value = float(widget.value())
        step = max(abs(value) * 1e-5, 1e-5)

        widget.blockSignals(True)
        try:
            update_method(value + step)
            current_plus = np.asarray(element.out(self.V), dtype=float)
            update_method(value - step)
            current_minus = np.asarray(element.out(self.V), dtype=float)
        finally:
            update_method(value)
            widget.blockSignals(False)

        return (np.asarray(current_plus) - np.asarray(current_minus)) / (2.0 * step)

    def update_input_sensitivity_plot(self):
        if getattr(self, "sensitivity_graph", None) is None:
            return

        self.sensitivity_graph.clear()
        self.sensitivity_legend = self.sensitivity_graph.addLegend(offset=(10, 10))
        _style_plot_legend(self.sensitivity_legend)
        self.sensitivity_lines.clear()
        selected = [p for p in self.sensitivity_parameters if p["toggle"].isChecked()]
        if not selected:
            self._sensitivity_dirty = False
            return

        for index, parameter in enumerate(selected):
            sensitivity = self._parameter_sensitivity(parameter)
            line = self.sensitivity_graph.plot(
                self.V,
                sensitivity,
                pen=pg.mkPen(
                    color=self.colors[index % len(self.colors)], width=1.5
                ),
                name=(
                    f"{parameter['label']} "
                    f"[{parameter['sensitivity_unit']}]"
                ),
                antialias=True,
            )
            self.sensitivity_lines[parameter["label"]] = line

        self.sensitivity_graph.setXRange(self.vmin, self.vmax)
        self._sensitivity_dirty = False

    def add_slider(
        self,
        name,
        val_min=None,
        val_max=None,
        val_init=0.0,
        update_method=None,
        unit="",
        tab_name=None,
        update_curves=True,
        sensitivity=True,
        sensitivity_element=None,
    ):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(widget)
        label = QtWidgets.QLabel(name)
        spinbox = _SingleStepSpinBox()

        min_value = float(val_min) if val_min is not None else -1e9
        max_value = float(val_max) if val_max is not None else 1e9
        spinbox.setMinimum(min_value)
        spinbox.setMaximum(max_value)
        spinbox.setSingleStep(1.0)
        spinbox.setValue(val_init)
        spinbox.setDecimals(1)
        if unit:
            spinbox.setSuffix(f" {unit}")

        def update_with_unit(val):
            if update_method is not None:
                if update_curves:
                    self.update_val(val, update_method)
                else:
                    update_method(val)

        spinbox.valueChanged.connect(update_with_unit)
        layout.addWidget(label)
        layout.addWidget(spinbox)

        if tab_name in self._tab_layouts:
            self._tab_layouts[tab_name].addWidget(widget)
        else:
            self._control_layout.addWidget(widget)

        self.sliders.append((spinbox, val_init, update_method))
        if (
            sensitivity
            and sensitivity_element is not None
            and update_method is not None
            and tab_name in self._tab_layouts
        ):
            toggle = QtWidgets.QCheckBox()
            toggle.setVisible(self.sim_tabs.currentIndex() == 3)
            toggle.setToolTip("Plot input sensitivity for this parameter")
            toggle.toggled.connect(lambda _checked: self._mark_sensitivity_dirty())
            layout.insertWidget(0, toggle)
            self.sensitivity_parameters.append(
                {
                    "label": f"{tab_name}: {name}",
                    "sensitivity_unit": (
                        f"µA/{unit}" if unit else "µA per parameter unit"
                    ),
                    "toggle": toggle,
                    "widget": spinbox,
                    "update_method": update_method,
                    "element": sensitivity_element,
                }
            )
        return spinbox

    def _mark_sensitivity_dirty(self):
        self._sensitivity_dirty = True
        if getattr(self, "sensitivity_graph", None) is not None:
            self.update_input_sensitivity_plot()

    def _set_sensitivity_toggle_visibility(self, visible):
        for parameter in self.sensitivity_parameters:
            parameter["toggle"].setVisible(visible)

    def add_parameter_slider(
        self,
        name,
        target,
        attribute,
        val_min=None,
        val_max=None,
        val_init=0.0,
        unit="",
        tab_name=None,
        update_curves=True,
        sensitivity_element=None,
        value_transform=None,
    ):
        """Add a model-parameter slider and link it to its channel sensitivity."""
        if value_transform is None:
            value_transform = lambda value: value
        update_method = lambda value: setattr(
            target, attribute, value_transform(value)
        )
        return self.add_slider(
            name,
            val_min,
            val_max,
            val_init,
            update_method,
            unit=unit,
            tab_name=tab_name,
            update_curves=update_curves,
            sensitivity_element=(
                sensitivity_element if sensitivity_element is not None else target
            ),
        )

    def add_iapp_slider(self, val_min: Optional[float] = None, val_max: Optional[float] = None, tab_name=None):
        slider = self.add_slider(
            "I_app",
            val_min,
            val_max,
            self.i0,
            self.update_iapp,
            unit=r"µA",
            tab_name=tab_name,
        )
        return slider

    def add_button(self, name, on_press_method):
        button = QtWidgets.QPushButton(name)
        button.clicked.connect(on_press_method)
        self._button_layout.addWidget(button)
        return button

    def add_export_button(self, name, on_press_method, column=0):
        if column not in (0, 1):
            raise ValueError("column must be 0 or 1")
        button = QtWidgets.QPushButton(name)
        button.clicked.connect(on_press_method)
        row = self._export_button_counts[column]
        self._export_button_layout.addWidget(button, row, column)
        self._export_button_counts[column] += 1
        return button

    def export_plot(self, plot_name, filename=None):
        """Export a live simulation plot as PNG at the configured pixel width."""
        plot_widgets = {
            "simulation": self.sim_graph,
            "activation": self.activation_graph,
            "voltage_clamp": self.clamp_graph,
            "sensitivity": self.sensitivity_graph,
        }
        simulation_tab_indices = {
            "simulation": 0,
            "activation": 1,
            "voltage_clamp": 2,
            "sensitivity": 3,
        }
        if plot_name not in plot_widgets:
            raise ValueError(
                "plot_name must be 'simulation', 'activation', "
                "'voltage_clamp', or 'sensitivity'"
            )
        widget = plot_widgets[plot_name]
        if widget is None:
            return False

        previous_index = self.sim_tabs.currentIndex()
        self.sim_tabs.setCurrentIndex(simulation_tab_indices[plot_name])
        self.app.processEvents()
        try:
            if filename is None:
                filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self.window,
                    "Export plot as PNG",
                    f"{plot_name}.png",
                    "PNG image (*.png)",
                )
            if not filename:
                return False

            _, extension = os.path.splitext(filename)
            if not extension:
                filename = f"{filename}.png"
            elif extension.lower() != ".png":
                raise ValueError("filename must use the .png extension")

            if isinstance(PYQTGRAPH_EXPORT_WIDTH, bool) or not isinstance(
                PYQTGRAPH_EXPORT_WIDTH, int
            ):
                raise TypeError("PYQTGRAPH_EXPORT_WIDTH must be an integer number of pixels")
            if not 100 <= PYQTGRAPH_EXPORT_WIDTH <= 8192:
                raise ValueError("PYQTGRAPH_EXPORT_WIDTH must be between 100 and 8192 pixels")

            legend = widget.plotItem.legend
            ignores_transformations = (
                QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
            )
            legend_ignores_transformations = (
                legend is not None and bool(legend.flags() & ignores_transformations)
            )
            if legend is not None:
                legend.setFlag(ignores_transformations, False)
            original_pens = []
            try:
                exporter = ImageExporter(widget.plotItem)
                export_scale = (
                    PYQTGRAPH_EXPORT_WIDTH / exporter.getTargetRect().width()
                )
                for item in widget.listDataItems():
                    pen = item.opts.get("pen")
                    if not isinstance(pen, QtGui.QPen) or not pen.isCosmetic():
                        continue
                    original_pens.append((item, QtGui.QPen(pen)))
                    export_pen = QtGui.QPen(pen)
                    export_pen.setWidthF(pen.widthF() * export_scale)
                    item.setPen(export_pen)

                exporter.parameters()["width"] = PYQTGRAPH_EXPORT_WIDTH
                if not exporter.export(filename):
                    raise OSError(f"Could not export plot image to {filename}")
            finally:
                for item, pen in original_pens:
                    item.setPen(pen)
                if legend is not None:
                    legend.setFlag(
                        ignores_transformations, legend_ignores_transformations
                    )
            return True
        finally:
            self.sim_tabs.setCurrentIndex(previous_index)

    def export_voltage_dataset(self, filename=None):
        """Save the currently visible voltage trace as a two-column CSV file."""
        if not hasattr(self, "tdata") or not self.tdata or not self.ydata_list:
            return False

        if filename is None:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.window,
                "Export voltage dataset",
                "voltage_trace.csv",
                "CSV file (*.csv);;Text file (*.txt)",
            )
        if not filename:
            return False

        root, extension = os.path.splitext(filename)
        if not extension:
            filename = f"{root}.csv"

        times = np.asarray(self.tdata, dtype=float)
        voltage = np.asarray(self.ydata_list[0], dtype=float)
        window_start = max(0.0, times[-1] - self.tint)
        if window_start > 0.0:
            times = times - window_start

        if times.size != voltage.size:
            raise RuntimeError("Voltage trace data has inconsistent time and voltage lengths")

        np.savetxt(
            filename,
            np.column_stack((times, voltage)),
            delimiter=",",
            header="time,voltage",
            comments="",
        )
        return True

    def export_activation_dataset(self, filename=None):
        """Save the currently visible activation traces as a CSV file."""
        if not hasattr(self, "tdata") or not self.tdata or not self.activation_ydata_list:
            return False

        if filename is None:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.window,
                "Export activation dataset",
                "activation_trace.csv",
                "CSV file (*.csv);;Text file (*.txt)",
            )
        if not filename:
            return False

        root, extension = os.path.splitext(filename)
        if not extension:
            filename = f"{root}.csv"

        times = np.asarray(self.tdata, dtype=float)
        if any(len(data) != times.size for data in self.activation_ydata_list):
            raise RuntimeError("Activation trace data has inconsistent time and value lengths")

        activation = np.column_stack(
            [np.asarray(ydata, dtype=float) for ydata in self.activation_ydata_list]
        )

        window_start = max(0.0, times[-1] - self.tint)
        if window_start > 0.0:
            times = times - window_start

        names = [label for label, _ in self.activation_trace_sources]
        header = ",".join(["time", *names])
        np.savetxt(
            filename,
            np.column_stack((times, activation)),
            delimiter=",",
            header=header,
            comments="",
        )
        return True

    def export_voltage_clamp_dataset(self, filename=None):
        """Save the currently visible voltage-clamp trace as a CSV file."""
        if not self.clamp_times or not self.clamp_currents:
            return False

        if filename is None:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.window,
                "Export voltage clamp dataset",
                "voltage_clamp_trace.csv",
                "CSV file (*.csv);;Text file (*.txt)",
            )
        if not filename:
            return False

        root, extension = os.path.splitext(filename)
        if not extension:
            filename = f"{root}.csv"

        times = np.asarray(self.clamp_times, dtype=float)
        currents = np.asarray(self.clamp_currents, dtype=float)
        if times.size != currents.size:
            raise RuntimeError(
                "Voltage clamp data has inconsistent time and current lengths"
            )

        np.savetxt(
            filename,
            np.column_stack((times, currents)),
            delimiter=",",
            header="time,current",
            comments="",
        )
        return True

    def export_sensitivity_dataset(self, filename=None):
        """Save the active input sensitivities as a voltage-based CSV file."""
        selected = [
            parameter
            for parameter in self.sensitivity_parameters
            if parameter["toggle"].isChecked()
        ]
        if not selected:
            return False

        if filename is None:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.window,
                "Export sensitivity dataset",
                "sensitivity_data.csv",
                "CSV file (*.csv);;Text file (*.txt)",
            )
        if not filename:
            return False

        root, extension = os.path.splitext(filename)
        if not extension:
            filename = f"{root}.csv"

        self.update_input_sensitivity_plot()
        sensitivities = [
            np.asarray(self.sensitivity_lines[parameter["label"]].getData()[1], dtype=float)
            for parameter in selected
        ]
        if any(values.size != self.V.size for values in sensitivities):
            raise RuntimeError("Sensitivity data has inconsistent voltage and value lengths")

        header = ",".join(
            [
                "voltage_mV",
                *(
                    f"{parameter['label']} [{parameter['sensitivity_unit']}]"
                    for parameter in selected
                ),
            ]
        )
        np.savetxt(
            filename,
            np.column_stack((self.V, *sensitivities)),
            delimiter=",",
            header=header,
            comments="",
        )
        return True

    def export_curve_group(self, group_name, filename=None):
        """Export the Matplotlib figures in a curve tab as PDF or EPS."""
        curve_groups = {
            "iv": (self.iv_tab, self.iv_canvases),
            "gi": (self.gi_tab, self.gi_canvases),
            "activation": (self.activation_tab, self.activation_canvases),
        }
        if group_name not in curve_groups:
            raise ValueError("group_name must be 'iv', 'gi', or 'activation'")

        curve_tab, canvases = curve_groups[group_name]
        if not canvases:
            return False

        previous_index = self.plot_tabs.currentIndex()
        self.plot_tabs.setCurrentWidget(curve_tab)
        self.app.processEvents()
        try:
            selected_filter = "PDF document (*.pdf)"
            if filename is None:
                filename, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
                    self.window,
                    f"Export {group_name} plots",
                    f"{group_name}.pdf",
                    "PDF document (*.pdf);;EPS image (*.eps)",
                )
            if not filename:
                return False

            _, extension = os.path.splitext(filename)
            if not extension:
                extension = ".eps" if selected_filter.startswith("EPS") else ".pdf"
                filename = f"{filename}{extension}"
            extension = extension.lower()
            if extension not in {".pdf", ".eps"}:
                raise ValueError("filename must use the .pdf or .eps extension")

            if extension == ".pdf":
                with PdfPages(filename) as pdf:
                    for canvas in canvases:
                        pdf.savefig(canvas.figure)
            else:
                root, _ = os.path.splitext(filename)
                for index, canvas in enumerate(canvases, start=1):
                    eps_filename = (
                        filename if len(canvases) == 1 else f"{root}_{index}.eps"
                    )
                    canvas.figure.savefig(eps_filename, format="eps")
            return True
        finally:
            self.plot_tabs.setCurrentIndex(previous_index)

    def export_curve_data(self, group_name, filename=None):
        """Save the plotted data for a curve group as a voltage-based CSV file."""
        if group_name == "iv":
            self.update_IV_curves()
            curves = [
                (curve.name, self.V, np.asarray(curve.I, dtype=float) / 1000)
                for curve in self.IV_curves
            ]
            default_name = "iv_data.csv"
        elif group_name == "gi":
            self.update_Gi_curves()
            curves = [
                (
                    curve.name,
                    np.asarray(curve.V_range, dtype=float),
                    np.asarray(curve.Gi, dtype=float),
                )
                for curve in self.Gi_curves
            ]
            default_name = "input_g_data.csv"
        elif group_name == "activation":
            self.update_activation_curves()
            curves = [
                (
                    name,
                    np.asarray(voltage, dtype=float),
                    np.asarray(gate.x_inf(voltage), dtype=float),
                )
                for name, gate, voltage, _color in self.activation_items
            ]
            default_name = "activation_data.csv"
        else:
            raise ValueError("group_name must be 'iv', 'gi', or 'activation'")

        if not curves:
            return False

        voltage = curves[0][1]
        if any(
            values[1].size != voltage.size
            or values[2].size != voltage.size
            or not np.array_equal(values[1], voltage)
            for values in curves[1:]
        ):
            raise RuntimeError("Curve data has inconsistent voltage axes")

        if filename is None:
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.window,
                f"Export {group_name} data",
                default_name,
                "CSV file (*.csv);;Text file (*.txt)",
            )
        if not filename:
            return False

        root, extension = os.path.splitext(filename)
        if not extension:
            filename = f"{root}.csv"

        header = ",".join(["voltage", *(curve[0] for curve in curves)])
        data = np.column_stack([voltage, *(curve[2] for curve in curves)])
        np.savetxt(filename, data, delimiter=",", header=header, comments="")
        return True

    def export_iv_dataset(self, filename=None):
        return self.export_curve_data("iv", filename)

    def export_gi_dataset(self, filename=None):
        return self.export_curve_data("gi", filename)

    def export_activation_curve_dataset(self, filename=None):
        return self.export_curve_data("activation", filename)
        
    def set_clamp_v_star(self, val):
        self.clamp_v_star = float(val)
        self._clamp_dirty = True
        self._sensitivity_dirty = True
        self.update_voltage_clamp_plot()

    def set_clamp_delta_v(self, val):
        self.clamp_delta_v = float(val)
        self._clamp_dirty = True
        self._sensitivity_dirty = True
        self.update_voltage_clamp_plot()

    def add_label(self, text, tab_name=None):
        label = QtWidgets.QLabel(text)
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        if tab_name in self._tab_layouts:
            self._tab_layouts[tab_name].addWidget(label)
        else:
            self._control_layout.addWidget(label)
        return label

    def _init_time_plot(self, idx_list):
        if self.sim_graph is None:
            raise RuntimeError("Time plot needs to be specified before running")

        self._idx_list = list(idx_list)
        self.tdata = deque()
        self.ydata_list = []
        self.line_list = []
        self.activation_ydata_list = []
        self.activation_line_list = []
        self.sim_graph.clear()
        if self.activation_graph is not None:
            self.activation_graph.clear()
            self.activation_legend = self.activation_graph.addLegend(offset=(10, 10))
            _style_plot_legend(self.activation_legend)

        for line_idx, idx in enumerate(idx_list):
            ydata = deque()
            line = self.sim_graph.plot(
                [],
                [],
                pen=pg.mkPen(
                    color=self.colors[line_idx % len(self.colors)], width=1.5
                ),
                antialias=True,
            )
            self.line_list.append(line)
            self.ydata_list.append(ydata)

        if self.activation_graph is not None:
            self.activation_trace_sources = self._get_activation_trace_sources(
                self._activation_names
            )
            activation_color_indices = self._activation_color_indices
            if activation_color_indices is not None:
                if not activation_color_indices or any(
                    index < 1 or index > len(self.colors)
                    for index in activation_color_indices
                ):
                    raise ValueError(
                        f"activation_color_indices must contain values from 1 to {len(self.colors)}"
                    )
            for line_idx, (label, element) in enumerate(self.activation_trace_sources):
                ydata = deque()
                color_index = (
                    activation_color_indices[line_idx % len(activation_color_indices)]
                    if activation_color_indices is not None
                    else line_idx % len(self.colors) + 1
                )
                line = self.activation_graph.plot(
                    [],
                    [],
                    pen=pg.mkPen(
                        color=self.colors[color_index - 1],
                        width=1.5,
                    ),
                    name=label,
                    antialias=True,
                )
                self.activation_line_list.append(line)
                self.activation_ydata_list.append(ydata)

        self.sim_graph.setXRange(0, self.tint)
        if self.activation_graph is not None:
            self.activation_graph.setXRange(0, self.tint)

    def _get_activation_trace_sources(self, current_names=None):
        sources = []
        activation_current_idx = 0
        for current_idx, element in enumerate(self.system.elements, start=1):
            gates = getattr(element, "gates", None)
            if gates:
                current_name = (
                    current_names[activation_current_idx]
                    if current_names is not None
                    and activation_current_idx < len(current_names)
                    else f"Current {current_idx}"
                )
                for gate_idx, gate in enumerate(gates, start=1):
                    sources.append((f"{current_name} activation {gate_idx}", gate))
                activation_current_idx += 1
            elif getattr(element, "v_index", None) is not None:
                current_name = (
                    current_names[activation_current_idx]
                    if current_names is not None
                    and activation_current_idx < len(current_names)
                    else f"Current {current_idx}"
                )
                sources.append((f"{current_name} activation", element))
                activation_current_idx += 1
        return sources

    def add_sim_speed_slider(self, val_min=0.1, val_max=200.0, val_init=None, tab_name=None):
        if val_init is None:
            val_init = self.sim_speed
        return self.add_slider(
            "Sim speed",
            val_min,
            val_max,
            val_init,
            self.update_sim_speed,
            unit="ms/s",
            tab_name=tab_name,
            update_curves=False,
            sensitivity=False,
        )

    def run(
        self,
        idx_list=[0],
        activation_color_indices=None,
        activation_names=None,
    ):
        if self.sim_graph is None:
            print("Time plot needs to be specified before running")
            return

        if self.timer.isActive():
            return

        if activation_color_indices is not None:
            self._activation_color_indices = activation_color_indices
        if activation_names is not None:
            self._activation_names = activation_names
        self.sim_idx = self.sim_tabs.currentIndex()

        if self.sim_idx in (0, 1):
            self._init_time_plot(idx_list)
        elif self.sim_idx == 3:
            self.update_input_sensitivity_plot()
        else:
            self.update_voltage_clamp_plot()

        self.system.set_solver(self.solver_method, self.i_app, 0, self.sstep, dt=self.time_step)
        self.last_real_time = time.time()
        self.sim_time_accum = 0.0
        self.next_frame_time = self.last_real_time
        self.t_start = None
        interval_ms = max(1, int(1000.0 / self.max_fps))
        self.timer.start(interval_ms)
        self._run_started = True

        if self.window_size is not None:
            if not isinstance(self.window_size, (tuple, list)) or len(self.window_size) != 2:
                raise ValueError("window_size must be a (width, height) tuple")
            window_width, window_height = (int(value) for value in self.window_size)
            if window_width <= 0 or window_height <= 0:
                raise ValueError("window_size width and height must be positive")
            self.window.resize(window_width, window_height)

        self.window.show()
        if self._created_app:
            self.app.exec()

    def pause(self):
        self.pause_value = not self.pause_value

    def reset(self):
        self.pause_value = False
        self.sim_time_accum = 0.0
        self._run_started = False
        if self.timer.isActive():
            self.timer.stop()

        try:
            self.system.set_solver(self.solver_method, self.i_app, 0, self.sstep, dt=self.time_step)
        except Exception:
            pass

        self.v_rest = 0
        self.I_ss_rest = 0

        if hasattr(self, "tdata"):
            self.tdata.clear()
            for ydata in self.ydata_list:
                ydata.clear()
            for ydata in self.activation_ydata_list:
                ydata.clear()
            for line in self.line_list:
                line.setData([], [])
            for line in self.activation_line_list:
                line.setData([], [])
            for graph in (self.sim_graph, self.activation_graph):
                if graph is not None:
                    graph.setXRange(0, self.tint)
            self.canvas.draw_idle()

        for widget, init_val, update_method in self.sliders:
            widget.blockSignals(True)
            widget.setValue(init_val)
            widget.blockSignals(False)
            if update_method is not None:
                try:
                    update_method(init_val)
                except TypeError:
                    update_method()

        self.last_real_time = time.time()
        self.sim_time_accum = 0.0
        self.next_frame_time = self.last_real_time
        self.t_start = None
        interval_ms = max(1, int(1000.0 / self.max_fps))
        self.timer.start(interval_ms)
        self._run_started = True

        self.update_IV_curves()
        self.update_Gi_curves()
        self.update_activation_curves()
        self._sensitivity_dirty = True
        
    def _on_sim_tab_changed(self, index):
        self._set_sensitivity_toggle_visibility(index == 3)
        if index in (0, 1):
            if not hasattr(self, "tdata"):
                self._init_time_plot(getattr(self, "_idx_list", [0]))
        elif index == 2:
            self._clamp_dirty = True
            self.update_voltage_clamp_plot()
        else:
            self._sensitivity_dirty = True
            self.update_input_sensitivity_plot()

    def _on_timer(self):
        if self.pause_value:
            self.last_real_time = time.time()
            return

        now = time.time()
        real_dt = now - self.last_real_time
        self.last_real_time = now
        self.sim_time_accum += real_dt * self.sim_speed

        if self.sim_tabs.currentIndex() in (0, 1):
            # Voltage and activation trace tabs
            while self.sim_time_accum >= self.time_step:
                t, y = self.system.step()
                self.sim_time_accum -= self.time_step
                self.tdata.append(t)
                for i, idx in enumerate(self._idx_list):
                    self.ydata_list[i].append(y[idx])
                for ydata, (_, element) in zip(self.activation_ydata_list, self.activation_trace_sources):
                    ydata.append(y[element.v_index])

            window_start = 0.0
            if self.tdata and (self.tdata[-1] > self.tint):
                window_start = self.tdata[-1] - self.tint
                while self.tdata and self.tdata[0] < window_start:
                    self.tdata.popleft()
                    for ydata in self.ydata_list:
                        ydata.popleft()
                    for ydata in self.activation_ydata_list:
                        ydata.popleft()

            if now >= self.next_frame_time:
                tplot = np.asarray(self.tdata, dtype=float)
                if window_start > 0.0:
                    tplot = tplot - window_start
                for i, line in enumerate(self.line_list):
                    line.setData(tplot, np.asarray(self.ydata_list[i], dtype=float))
                for i, line in enumerate(self.activation_line_list):
                    line.setData(tplot, np.asarray(self.activation_ydata_list[i], dtype=float))
                self.next_frame_time = now + 1.0 / self.max_fps

        elif self.sim_tabs.currentIndex() == 2:
            # Voltage clamp tab
            if self._clamp_dirty:
                self.update_voltage_clamp_plot()
            self.next_frame_time = now + 1.0 / self.max_fps
        else:
            if self._sensitivity_dirty:
                self.update_input_sensitivity_plot()
            self.next_frame_time = now + 1.0 / self.max_fps

class IV_curve:
    class Segment:
        def __init__(self, start, end, color):
            self.start = start
            self.end = end
            self.color = color

    def __init__(self, neuron, name, V, cols, timescale_source):
        self.neuron = neuron
        self.name = name
        self.V = V
        self.I = []
        self.cols = cols
        self.segments = []
        self.timescale_source = timescale_source

    def _current_timescale(self):
        return getattr(self.timescale_source, "timescale")

    def update(self, vrest, prev_segments=None):
        if not prev_segments:
            prev_segments = [self.Segment(0, self.V.size - 1, self.cols[0])]
        else:
            prev_segments = [
                self.Segment(segment.start, segment.end, segment.color)
                for segment in prev_segments
            ]

        tau = self._current_timescale()
        self.I = self.neuron.IV(self.V, tau, vrest)

        col = self.cols[1]
        dIdV = np.diff(self.I)
        indices = np.where(np.diff(np.sign(dIdV)) != 0)
        indices = indices[0] + 1
        indices = np.append(indices, self.V.size)

        slope = dIdV[0] < 0
        prev = 0
        new_segments = []

        for i in np.nditer(indices):
            if slope:
                new_segments.append(self.Segment(prev, i, col))
            slope = not slope
            prev = i

        for new_segment in new_segments:
            idx1 = idx2 = None
            for idx, prev_segment in enumerate(prev_segments):
                if prev_segment.start <= new_segment.start <= prev_segment.end:
                    idx1 = idx
                    col1 = prev_segment.color
                    start1 = prev_segment.start
                if prev_segment.start <= new_segment.end <= prev_segment.end:
                    idx2 = idx
                    col3 = prev_segment.color
                    end3 = prev_segment.end
            if (idx1 is None) or (idx2 is None):
                continue
            del prev_segments[idx1 : idx2 + 1]
            end1 = new_segment.start
            start3 = new_segment.end
            prev_segments.insert(idx1, self.Segment(start3, end3, col3))
            prev_segments.insert(idx1, new_segment)
            prev_segments.insert(idx1, self.Segment(start1, end1, col1))

        self.segments = prev_segments

    def get_segments(self):
        return self.segments

    def get_I(self):
        return self.I


class Gi_curve:
    def __init__(self, neuron, name, idx, V_range, color):
        self.neuron = neuron
        self.name = name
        self.idx = idx
        self.V_range = V_range
        self.color = color
        self.Gi = []
        self.els = []
        if isinstance(idx, (list, tuple, np.ndarray)):
            for i in idx:
                self.els.append(self.neuron.elements[int(i)])
        elif isinstance(idx, (int, np.integer)):
            self.els.append(self.neuron.elements[int(idx)])
        elif hasattr(idx, "g"):
            self.els.append(idx)
        else:
            try:
                self.els.append(self.neuron.elements[int(idx)])
            except Exception:
                self.els = []

    def update(self, eps):
        V = np.asarray(self.V_range)
        gi_list = []
        for eli in self.els:
            try:
                gi_val = eli.Gi(V, eps)
            except Exception:
                gi_val = np.zeros_like(V)
            gi_list.append(np.asarray(gi_val))

        self.Gi_all = gi_list
        if gi_list:
            try:
                self.Gi = np.sum(np.vstack(gi_list), axis=0)
            except Exception:
                self.Gi = gi_list[0]
        else:
            self.Gi = np.zeros_like(V)
