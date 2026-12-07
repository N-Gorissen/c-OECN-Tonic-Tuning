"""
Single neuron circuit model
Circuit consists of a parallel interconnection of an arbitrary number of either
'Current' or 'Conductance' elements
"""

import numpy as np
from numpy import exp, tanh
from scipy.integrate import BDF, solve_ivp


def sigmoid(x, k=1.0):
    # Numerically stable logistic sigmoid supporting scalars and arrays.
    if k == 0:
        k = 1e-6  # Avoid division by zero
    x = np.asarray(x, dtype=float)
    z = x / k
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    neg = ~pos
    exp_z = np.exp(z[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


class EulerSolver:
    """
    ODE solver using the basic Euler step

    args:
        odesys: f(t,y) -> dy/dt = f(t,y)
        t0: initial time
        y0: initial state
        dt: time step

    methods:
        step: iterate a single simulation step
    """

    def __init__(self, odesys, t0, y0, dt):
        self.odesys = odesys
        self.t = t0
        self.y = y0
        self.dt = dt

    def step(self):
        deriv = self.odesys(self.t, self.y)
        # Check derivative is finite before applying Euler step
        if not np.all(np.isfinite(deriv)):
            raise FloatingPointError(f"Non-finite derivative at t={self.t}: {deriv}")
        self.y += deriv * self.dt
        # Check state is finite after step
        if not np.all(np.isfinite(self.y)):
            raise FloatingPointError(f"Non-finite state after Euler step at t={self.t}: {self.y}")
        self.t += self.dt

        # Return error message for compatibility with scipy solvers
        errorMessage = False
        return errorMessage


class System:
    """
    Parent class implementing basic simulation methods

    methods:
        sys: f(i_app, y) -> dV/dt = f(i_app, y)
        set_solver: set the ODE solver and simulation parameters
        step: iterate a single simulation step and return next (t,y)
    """

    def __init__(self):
        self.y0 = []

    def sys(self, i_app, y):
        pass

    def set_solver(self, solver, i_app, t0, sstep, dt=1):
        def odesys(t, y):
            return self.sys(i_app(t), y)

        if solver == "Euler":
            self.solver = EulerSolver(odesys, t0, self.y0, dt)
        elif solver == "BDF":
            self.solver = BDF(odesys, t0, self.y0, np.inf, max_step=sstep)
        else:
            raise ValueError("Undefined solver")

    def step(self):
        msg = self.solver.step()
        t = self.solver.t
        y = self.solver.y
        if msg:
            raise ValueError("Solver terminated with message: %s " % msg)

        return t, y

    def simulate(self, trange, i_app, method="Default", dt=1):
        def odesys(t, y):
            return self.sys(i_app(t), y)

        if method == "Default":
            sol = solve_ivp(odesys, trange, self.y0)
        elif method == "Euler":
            print("Not implemented")
        else:
            raise ValueError("Undefined solver")

        return sol


class SingleTimescaleElement:
    """
    Parent class for elements depending on a single filtered voltage Vx

    args:
        neuron: pointer to the neuron containing the element
        timescale: time constant of the first-order filter
        v0: initial condition
        v_index: index of Vx, assigned when interconnected in a circuit

    methods:
        out: Iout for input V
        outx: Iout using the appropriate Vx (when interconnected)
        IV: IV curve of the element in timescale tau
            -> return out(V) if tau <= timescale
            -> return out(Vrest) if tau > timescale
    """

    vx0 = None  # Default initial conditions for first-order filters

    def __init__(self, neuron, timescale, v0):
        self.neuron = neuron
        self.timescale = timescale
        self.v0 = v0
        self.v_index = None

        if (timescale == 0) and (v0 is not None):
            raise ValueError(
                "Initial condition of an instantaneous element " "cannot be set"
            )

        created_state = self._add_timescale(neuron.timescales, neuron.y0)
        if created_state:
            neuron.state_elements.append(self)

    def _add_timescale(self, timescales, y0):
        """
        Add a first-order filter for Vx, or associate the element with an
        existing Vx.

        Returns True when a new state variable is created.
        """

        if (self.timescale in timescales) and (self.v0 is None):
            self.v_index = timescales.index(self.timescale)
            return False
        else:
            timescales.append(self.timescale)
            self.v_index = len(timescales) - 1
            if self.v0 is not None:
                y0.append(self.v0)
            else:
                y0.append(self.vx0)
            return True

    def out(self, V):
        """
        Steady-state output depending on the input V
        """
        return V

    def outx(self, y):
        """
        Output depending on the appropriate Vx
        """
        return self.out(y[self.v_index])

    def IV(self, C, V, tau, Vrest=0):
        """
        I-V curve of the element in timescale tau
        """
        if self.timescale <= tau:
            return self.out(V)
        else:
            return self.out(Vrest)

    def dynamics(self, Vmem, x):
        """
        Default first-order filter dynamics for a stateful element.
        """
        if self.timescale == 0:
            return 0.0
        return (Vmem - x) / self.timescale


class Neuron(System):
    """
    Parallel interconnection of current or conductance elements
    C dV/dT = - sum(I_x) + Iapp
    where I_x is the output current of each current/conductance element

    kwargs:
        C: membrane capacitance
        v0: initial voltage
        vx0: default initial state for current/conductance elements

    methods:
        add_current: add current element
        add_conductance: add conductance element
        IV: IV curve in timescale tau and resting voltage Vrest
        IV_ss: steady-state IV curve
        get_init_conditions: return y0
        i_sum: sum(Ix) for all conductance/circuit elements
    """

    # Membrane capacitor value + init conditions
    _stdPar = {"C": 1, "v0": 0.0, "vx0": 0.0}

    @property
    def stdPar(self):
        return type(self)._stdPar

    def __init__(self, **kwargs):
        self.__dict__.update(self.stdPar)  # Default circuit parameters
        self.__dict__.update(kwargs)  # Modify circuit parameters

        SingleTimescaleElement.vx0 = self.vx0  # Default initial conditions

        self.timescales = [0]  # Timescales of membrane voltage + all filters
        self.y0 = [self.v0]  # Initial conditions
        self.state_elements = []  # Elements that contribute additional state variables

        self.elements = []  # List containing all circuit elements

    def add_current(self, a, voff, timescale, v0=None):
        I = self.CurrentElement(self, a, voff, timescale, v0)
        self.elements.append(I)
        return I

    def add_conductance(self, g_max, E_rev=0):
        I = self.ConductanceElement(self, g_max, E_rev)
        self.elements.append(I)
        return I

    def add_da_conductance(self, kappa_C, kappa_D, V_Ta, E_rev=0,
                           V_u_lo=0.0, V_u_hi=0.0, V_u_half=0.0, k_u=1.0):
        D = self.DaConductanceElement(self, kappa_C, kappa_D, V_Ta, E_rev,
                          V_u_lo, V_u_hi, V_u_half, k_u)
        self.elements.append(D)
        return D

    def IV(self, V, tau, Vrest=0):
        I = 0
        for el in self.elements:
            I += el.IV(V, tau, Vrest)

        return I

    def IV_ss(self, V):
        I = 0
        for el in self.elements:
            I += el.out(V)

        return I

    def get_init_conditions(self):
        return np.array(self.y0)

    def i_sum(self, y):
        """
        Returns total internal current
        """
        s = 0.0
        for idx, el in enumerate(self.elements):
            val = el.outx(y)
            if not np.all(np.isfinite(val)):
                raise FloatingPointError(f"Non-finite contribution from element {idx}: {val}")
            s += val
        return s

    def sys(self, i_app, y):
        """
        Returns the state vector update
        y[0] = membrane voltage
        y[1],y[2],... = Element first-order filters, in order of definition
        """
        dy = []
        dvmem = (i_app - self.i_sum(y)) / self.C
        dy.append(dvmem)

        # First-order state dynamics
        for element in self.state_elements:
            dy.append(element.dynamics(y[0], y[element.v_index]))

        return np.array(dy)

    class CurrentElement(SingleTimescaleElement):
        """
        Current element of the form:
            Iout = a * tanh(Vx - voff).
            taux * dVx/dt = Vmem - Vx
        """

        def __init__(self, neuron, a, voff, timescale, v0):
            super().__init__(neuron, timescale, v0)

            self.a = a
            self.voff = voff

        def out(self, V):
            return self.a * tanh(V - self.voff)

    class ConductanceElement:
        """
        Single conductance element consisting of multiple gates:
            Iout = g_max * x1 * x2 * ... * xn * (V - E_rev)
            *args: [x1,x2,...,xn] = steady state gates

        methods:
            add_gate: add a gating variable to the conductance element
            out: steady-state current depending on the input V
            outx: dynamic current depending on active state y
            IV: IV curve of the element in timescale tau
            Gi: input conductance across V_range
        """

        def __init__(self, neuron, g_max, E_rev=0):
            self.neuron = neuron
            self.g_max = g_max
            self.E_rev = E_rev
            self.gates = []

        class Gate(SingleTimescaleElement):
            """
            Single gating variable with sigmoidal activation/inactivation:
                x = S( (Vx - voff) / k )
                taux * dVx/dt = Vmem - Vx

            methods:
                x_inf: x_inf(V) = S((V - voff)/k)
                outx: x_inf(Vx)
                dynamics: (x_inf(Vmem) - x) / tau
                d_out_dV: derivative of x_inf with respect to V
            """

            def __init__(self, neuron, k, voff, timescale, v0):
                super().__init__(neuron, timescale, v0)

                self.k = k
                self.voff = voff

            def _add_timescale(self, timescales, y0):
                """
                Ensure each gate gets its own gating variable state.
                """
                timescales.append(self.timescale)
                self.v_index = len(timescales) - 1
                if self.v0 is not None:
                    y0.append(self.v0)
                else:
                    y0.append(self.vx0)
                return True

            def x_inf(self, V):
                return sigmoid(V - self.voff, self.k)

            def outx(self, y):
                return y[self.v_index]

            def dynamics(self, Vmem, x):
                return (self.x_inf(Vmem) - x) / self.timescale

            def d_out_dV(self, V, eps=1e-6):
                """
                Central-difference derivative supporting scalar or array V
                """
                V = np.asarray(V)
                eps = float(eps)
                return (self.x_inf(V + eps) - self.x_inf(V - eps)) / (2.0 * eps)

        # Add a gating variable to the conductance element
        def add_gate(self, k, voff, timescale, v0=None):
            x = self.Gate(self.neuron, k, voff, timescale, v0)
            self.gates.append(x)
            return x

        # Steady-state current depending on the input V
        def out(self, V):
            iout = self.g_max * (V - self.E_rev)
            for x in self.gates:
                iout *= x.x_inf(V)
            return iout

        # Dynamic current depending on active state y
        def outx(self, y):
            iout = self.g_max * (y[0] - self.E_rev)
            for x in self.gates:
                iout *= x.outx(y)
            return iout

        def IV(self, V, tau, Vrest=0):
            I = self.g_max * (V - self.E_rev)
            gates_fast = [g for g in self.gates if g.timescale <= tau]
            gates_slow = [g for g in self.gates if g.timescale > tau]

            for g in gates_fast:
                I *= g.x_inf(V)

            for g in gates_slow:
                I *= g.x_inf(Vrest)

            return I

        def Gi(self, V_range, eps=1e-6):
            """
            Compute input conductance across V_range. `V_range` may be scalar or
            an array. 
            Input conductance is defined as 
            Gi = d dot{V}/dx * dx_{infty}/dV,
            where x is the gating variable, and x_{infty} is the steady-state 
            value of the gating variable.
            Assumes a single gate per element.
            """
            V_range = np.asarray(V_range)
            c_mem = float(getattr(self.neuron, "C", 1.0))
            dI_dx = self.g_max * (V_range - self.E_rev) / c_mem

            if not self.gates:
                return dI_dx

            # Assuming one gate for simplicity
            dxi_dV = self.gates[0].d_out_dV(V_range, eps)

            return dI_dx * dxi_dV


    class DaConductanceElement:
        """
        Da-type conductance element consisting of one or multiple gates:
            Iout = g_max * x1 * x2 * ... * xn * (V - E_rev)
        where x_inf(V) = I_Da(V) / (g_max * (V - E_rev)), and
        x is defined by x_inf(V) = I_Da(V) / (g_max * (V - E_rev)). 

        methods:
            add_gate: add a gating variable to the conductance element
            out: steady-state value of the gating variable depending on the input V
            outx: dynamic current depending on active state y
            IV: IV curve of the element in timescale tau
            Gi: input conductance across V_range
        """

        def __init__(self, neuron, kappa_C, kappa_D, V_Ta, E_rev=0,
                    V_u_lo=0.0, V_u_hi=0.0, V_u_half=0.0, k_u=1.0):
            self.neuron = neuron
            self.E_rev = float(E_rev)
            self.kappa_C = float(kappa_C)
            self.kappa_D = float(kappa_D)
            self.V_Ta = float(V_Ta)
            # inverter u(V)
            self.V_u_lo = float(V_u_lo)
            self.V_u_hi = float(V_u_hi)
            self.V_u_half = float(V_u_half)
            self.k_u = float(k_u)
            self.gates = []

        class Gate(SingleTimescaleElement):
            """Gate for Da conductance: x_inf computed from I_Da and normalized
            by g*(V-E). Dynamics: (x_inf(Vmem) - x) / tau

            methods:
                x_inf: x_inf(V) = I_Da(V) / (g*(V-E))
                outx: x_inf(Vx)
                dynamics: (x_inf(Vmem) - x) / tau
                d_out_dV: derivative of x_inf with respect to V
                set_inward: set the gate to inward or outward
            """

            def __init__(self, neuron, parent, timescale, v0=None, inward=True):
                self.parent = parent
                self.inward = bool(inward)
                super().__init__(neuron, timescale, v0)

            def _add_timescale(self, timescales, y0):
                timescales.append(self.timescale)
                self.v_index = len(timescales) - 1
                if self.v0 is not None:
                    y0.append(self.v0)
                else:
                    y0.append(self.vx0)
                return True

            def I_Da(self, V):
                kC = self.parent.kappa_C
                kD = self.parent.kappa_D
                VTa = self.parent.V_Ta
                E = self.parent.E_rev
                V = np.asarray(V)

                # softplus function S(x) = ln(1+e^x)
                def S(x):
                    x = np.asarray(x, dtype=float)
                    # prevent overflow for large positive x
                    return np.where(x > 50, x, np.log1p(np.exp(x)))

                if self.inward:
                    # inverter u(V) defined by logistic curve
                    V_u_lo = self.parent.V_u_lo
                    V_u_hi = self.parent.V_u_hi
                    V_u_half = self.parent.V_u_half
                    k_u = self.parent.k_u
                    # defined with negative sign, i.e. as deactivating for increasing V
                    uV = V_u_lo + (V_u_hi - V_u_lo) * sigmoid(-(V - V_u_half), k_u) 

                    S1 = S((V - uV + VTa) / kD)
                    S2 = S((E - uV + VTa) / kD)
                    return kC * kD * (S1 - S2)
                else:
                    S1 = S((2.0 * V - VTa) / kD)
                    S2 = S((E + V - VTa) / kD)
                    return kC * kD * (S1 - S2)

            def x_inf(self, V):
                V = np.asarray(V, dtype=float)
                scalar_input = V.ndim == 0
                V = np.atleast_1d(V)
                denom = self.parent.kappa_C * (V - self.parent.E_rev)
                eps = 1e-7

                singular = np.abs(denom) < eps
                x_inf = np.empty_like(V, dtype=float)

                if np.any(singular):
                    derivative_eps = 1e-6
                    limit_values = (
                        self.I_Da(V[singular] + derivative_eps)
                        - self.I_Da(V[singular] - derivative_eps)
                    ) / (2.0 * derivative_eps * self.parent.kappa_C)
                    x_inf[singular] = limit_values

                regular = ~singular
                if np.any(regular):
                    x_inf[regular] = self.I_Da(V[regular]) / denom[regular]

                x_inf = np.clip(x_inf, 0.0, 1.0)
                if scalar_input:
                    return float(x_inf[0])
                return x_inf

            def outx(self, y):
                return y[self.v_index]

            def dynamics(self, Vmem, x):
                # (x_inf(Vmem) - x) / tau
                return (self.x_inf(Vmem) - x) / self.timescale

            def d_out_dV(self, V, eps=1e-6):
                V = np.asarray(V)
                eps = float(eps)
                return (self.x_inf(V + eps) - self.x_inf(V - eps)) / (2.0 * eps)

            def set_inward(self, inward=True):
                self.inward = bool(inward)

        def add_gate(self, timescale, v0=None, inward=True):
            x = self.Gate(self.neuron, self, timescale, v0, inward=inward)
            self.gates.append(x)
            return x

        # Steady-state current depending on the input V
        def out(self, V):
            x_val = 1.0
            for x in self.gates:
                x_val *= x.x_inf(V)
            return self.kappa_C * x_val * (V - self.E_rev)

        # Dynamic current depending on active state y
        def outx(self, y):
            x_val = 1.0
            for x in self.gates:
                try:
                    x_val *= x.outx(y)
                except Exception:
                    x_val *= x.x_inf(y[0])
            # I_Da = kappa_C * x_val * (V - E_rev)
            return self.kappa_C * x_val * (y[0] - self.E_rev)

        def IV(self, V, tau, Vrest=0):
            x_val = 1.0
            for x in self.gates:
                if x.timescale <= tau:
                    x_val *= x.x_inf(V)
                else:
                    x_val *= x.x_inf(Vrest)
            return self.kappa_C * x_val * (V - self.E_rev)

        def Gi(self, V_range, eps=1e-6):
            V = np.asarray(V_range)
            c_mem = float(getattr(self.neuron, "C", 1.0))
            dI_dx = self.kappa_C * (V - self.E_rev) / c_mem
            if not self.gates:
                return dI_dx
            try:
                dxi_dV = self.gates[0].d_out_dV(V, eps)
            except Exception:
                dxi_dV = np.zeros_like(V)
            return dI_dx * dxi_dV