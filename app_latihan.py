import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math

# ====================
# 1. KONFIGURASI & SETUP TANGKI AIR
# ====================

@dataclass
class WaterTankConfig:

    tank_diameter: float = 2.0
    tank_height: float = 3.0
    tank_volume: float = field(init=False)

    inlet_pipe_diameter: float = 0.1
    outlet_pipe_diameter: float = 0.15

    inlet_pipe_length: float = 5.0
    outlet_pipe_length: float = 10.0

    pump_pressure: float = 200000.0

    initial_water_height: float = 0.5
    initial_water_volume: float = field(init=False)

    water_density: float = 1000.0
    gravity: float = 9.81

    inlet_loss_coefficient: float = 0.5
    outlet_loss_coefficient: float = 0.8
    friction_factor: float = 0.02

    building_occupants: int = 100
    water_consumption_per_person: float = 150
    daily_water_demand: float = field(init=False)

    simulation_time: float = 7200
    time_step: float = 1

    def __post_init__(self):

        self.tank_volume = np.pi * (self.tank_diameter/2)**2 * self.tank_height

        self.initial_water_volume = (
            np.pi*(self.tank_diameter/2)**2*self.initial_water_height
        )

        self.daily_water_demand = (
            self.building_occupants *
            self.water_consumption_per_person / 1000
        )

    def copy(self):
        params = {k: v for k, v in self.__dict__.items()
                 if k not in ['tank_volume',
                              'initial_water_volume',
                              'daily_water_demand']}
        return WaterTankConfig(**params)


# ====================
# 2. MODEL FISIKA TANGKI AIR
# ====================

class WaterTankPhysics:

    def __init__(self, config: WaterTankConfig):
        self.config = config

    def calculate_tank_cross_section(self):

        return np.pi*(self.config.tank_diameter/2)**2


    # ===== INLET FLOW =====

    def calculate_inlet_flow_rate(self, h):

        inlet_area = np.pi*(self.config.inlet_pipe_diameter/2)**2

        hydrostatic = (
            self.config.water_density *
            self.config.gravity *
            h
        )

        deltaP = self.config.pump_pressure - hydrostatic

        if deltaP <= 0:
            return 0

        velocity = np.sqrt(2*deltaP/self.config.water_density)

        loss = 1/(1+self.config.inlet_loss_coefficient)

        return inlet_area * velocity * loss


    # ===== OUTLET FLOW =====

    def calculate_outlet_flow_rate(self, h):

        if h <= 0:
            return 0

        outlet_area = np.pi*(self.config.outlet_pipe_diameter/2)**2

        velocity = np.sqrt(2*self.config.gravity*h)

        loss = 1/np.sqrt(
            1 +
            self.config.outlet_loss_coefficient +
            self.config.friction_factor *
            (self.config.outlet_pipe_length /
             self.config.outlet_pipe_diameter)
        )

        return outlet_area * velocity * loss


# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class DifferentialEquations:

    def __init__(self, physics: WaterTankPhysics):

        self.physics = physics
        self.config = physics.config

    def system_equations(self, t, y,
                         inlet_active=True,
                         outlet_active=True):

        h = y[0]

        # batas fisik
        h = max(0, min(h, self.config.tank_height))

        Qin = 0
        Qout = 0

        if inlet_active:
            Qin = self.physics.calculate_inlet_flow_rate(h)

        if outlet_active:
            Qout = self.physics.calculate_outlet_flow_rate(h)

        A = self.physics.calculate_tank_cross_section()

        dhdt = (Qin - Qout) / A

        return [dhdt]


# ====================
# 4. SIMULATOR
# ====================

class WaterTankSimulator:

    def __init__(self, config):

        self.config = config
        self.physics = WaterTankPhysics(config)
        self.eq = DifferentialEquations(self.physics)

        self.time_history = None
        self.height_history = None
        self.volume_history = None


    def run_simulation(self,
                       inlet_active=True,
                       outlet_active=True):

        t_eval = np.arange(
            0,
            self.config.simulation_time,
            self.config.time_step
        )

        y0 = [self.config.initial_water_height]

        sol = solve_ivp(
            lambda t, y:
            self.eq.system_equations(
                t, y,
                inlet_active,
                outlet_active
            ),
            [0, self.config.simulation_time],
            y0,
            t_eval=t_eval,
            max_step=1
        )

        self.time_history = sol.t/60
        self.height_history = sol.y[0]

        A = self.physics.calculate_tank_cross_section()

        self.volume_history = A * self.height_history

        return {
            "final_height": self.height_history[-1],
            "final_volume": self.volume_history[-1]
        }


    # ===== WAKTU PENUH =====

    def calculate_fill_time(self):

        cfg = self.config.copy()
        cfg.initial_water_height = 0

        sim = WaterTankSimulator(cfg)

        sim.run_simulation(True, False)

        for t, h in zip(sim.time_history, sim.height_history):

            if h >= cfg.tank_height:

                return t

        return None


    # ===== WAKTU KOSONG =====

    def calculate_empty_time(self):

        cfg = self.config.copy()
        cfg.initial_water_height = cfg.tank_height

        sim = WaterTankSimulator(cfg)

        sim.run_simulation(False, True)

        for t, h in zip(sim.time_history, sim.height_history):

            if h <= 0.01:

                return t

        return None


# ====================
# 5. VISUALISASI
# ====================

class PlotlyVisualization:

    @staticmethod
    def plot_water_height(sim):

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=sim.time_history,
                y=sim.height_history,
                mode="lines",
                name="Water Height"
            )
        )

        fig.update_layout(
            title="Water Height vs Time",
            xaxis_title="Time (minutes)",
            yaxis_title="Height (m)"
        )

        return fig


# ====================
# 6. STREAMLIT APP
# ====================

def create_sidebar():

    st.sidebar.title("Parameter")

    d = st.sidebar.slider("Tank Diameter",1.0,5.0,2.0)
    h = st.sidebar.slider("Tank Height",1.0,10.0,3.0)
    initial = st.sidebar.slider("Initial Water Height",0.0,h,0.5)

    occupants = st.sidebar.number_input("Occupants",10,500,100)

    return WaterTankConfig(
        tank_diameter=d,
        tank_height=h,
        initial_water_height=initial,
        building_occupants=occupants
    )


def main():

    st.title("Water Tank Simulation")

    config = create_sidebar()

    simulator = WaterTankSimulator(config)

    mode = st.radio(
        "Scenario",
        ["Fill","Drain","Both"]
    )

    if mode == "Fill":

        simulator.run_simulation(True,False)

    elif mode == "Drain":

        simulator.run_simulation(False,True)

    else:

        simulator.run_simulation(True,True)


    st.plotly_chart(
        PlotlyVisualization.plot_water_height(simulator)
    )


    st.subheader("Analysis")

    fill_time = simulator.calculate_fill_time()
    empty_time = simulator.calculate_empty_time()

    if fill_time:
        st.write("Time to Fill:",round(fill_time,2),"minutes")

    if empty_time:
        st.write("Time to Empty:",round(empty_time,2),"minutes")


if __name__ == "__main__":
    main()