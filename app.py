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
    """Konfigurasi parameter tangki air"""
    # Dimensi tangki
    tank_diameter: float = 2.0          # m
    tank_height: float = 3.0             # m
    tank_volume: float = field(init=False, default=None)  # m³
    
    # Parameter pipa
    inlet_pipe_diameter: float = 0.1     # m
    outlet_pipe_diameter: float = 0.15    # m
    inlet_pipe_length: float = 5.0        # m
    outlet_pipe_length: float = 10.0       # m
    
    # Parameter aliran
    pump_pressure: float = 200000.0        # Pa (tekanan pompa)
    
    # Kondisi awal
    initial_water_height: float = 0.5      # m
    initial_water_volume: float = field(init=False, default=None)  # m³
    
    # Parameter fisik
    water_density: float = 1000.0          # kg/m³
    gravity: float = 9.81                   # m/s²
    atmospheric_pressure: float = 101325.0  # Pa
    
    # Koefisien kerugian
    inlet_loss_coefficient: float = 0.5     # Koefisien kerugian inlet
    outlet_loss_coefficient: float = 0.8    # Koefisien kerugian outlet
    friction_factor: float = 0.02            # Faktor gesekan pipa
    
    # Kebutuhan air asrama
    building_occupants: int = 100            # Jumlah penghuni
    water_consumption_per_person: float = 150  # L/orang/hari
    daily_water_demand: float = field(init=False, default=None)  # m³/hari
    
    # Parameter simulasi
    simulation_time: float = 21600.0          # detik (6 jam)
    time_step: float = 1.0                   # detik
    
    def __post_init__(self):
        """Validasi konfigurasi dan hitung atribut turunan"""
        # Hitung volume tangki
        self.tank_volume = np.pi * (self.tank_diameter/2)**2 * self.tank_height
        
        # Hitung volume air awal
        self.initial_water_volume = np.pi * (self.tank_diameter/2)**2 * self.initial_water_height
        
        # Hitung kebutuhan air harian
        self.daily_water_demand = (self.building_occupants * 
                                   self.water_consumption_per_person / 1000.0)
        
        # Validasi
        if self.initial_water_height > self.tank_height:
            st.warning("⚠️ Ketinggian air awal melebihi tinggi tangki!")
    
    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                 if k not in ['tank_volume', 'initial_water_volume', 'daily_water_demand']}
        new_config = WaterTankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update satu parameter"""
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")

# ====================
# 2. MODEL FISIKA TANGKI AIR
# ====================

class WaterTankPhysics:
    """Model fisika untuk sistem tangki air"""
    
    def __init__(self, config: WaterTankConfig):
        self.config = config
        # Batas kecepatan realistis (SNI 03-6481-2000)
        self.MAX_VELOCITY = 3.0  # m/s (kecepatan maksimum aman)
        self.MIN_VELOCITY = 0.6  # m/s (hindari sedimentasi)
    
    def calculate_inlet_flow_rate(self, water_height: float) -> float:
        """
        Hitung laju aliran masuk (m³/s)
        """
        # Luas penampang pipa inlet
        inlet_area = np.pi * (self.config.inlet_pipe_diameter/2)**2
        
        # Tekanan hidrostatik
        hydrostatic_pressure = self.config.water_density * self.config.gravity * water_height
        
        # Tekanan efektif (pompa - hidrostatik)
        effective_pressure = self.config.pump_pressure - hydrostatic_pressure
        
        # Jika tekanan efektif terlalu kecil, tidak ada aliran
        if effective_pressure <= 5000:  # Minimum 0.05 bar
            return 0.0
        
        # Kecepatan teoritis (Bernoulli)
        theoretical_velocity = np.sqrt(2 * effective_pressure / self.config.water_density)
        
        # Terapkan batas kecepatan 
        actual_velocity = min(theoretical_velocity, self.MAX_VELOCITY)
        
        # Faktor kerugian total (minor losses + friction)
        total_loss = (1.0 + self.config.inlet_loss_coefficient + 
                     self.config.friction_factor * 
                     self.config.inlet_pipe_length / 
                     self.config.inlet_pipe_diameter)
        
        loss_factor = 1.0 / total_loss
        
        # Laju aliran volumetrik
        flow_rate = inlet_area * actual_velocity * loss_factor
        
        return max(flow_rate, 0.0)
    
    def calculate_outlet_flow_rate(self, water_height: float) -> float:
        """
        Hitung laju aliran keluar REALISTIS (m³/s)
        Menggunakan Hukum Torricelli: v = Cd × √(2gh)
        """
        if water_height <= 0.005:  # Threshold 5 mm
            return 0.0
        
        # Luas penampang pipa outlet
        outlet_area = np.pi * (self.config.outlet_pipe_diameter/2)**2
        
        # Kecepatan teoritis Torricelli
        theoretical_velocity = np.sqrt(2 * self.config.gravity * water_height)
        
        # Hitung koefisien discharge (Cd)
        total_loss = (1.0 + self.config.outlet_loss_coefficient + 
                     self.config.friction_factor * 
                     self.config.outlet_pipe_length / 
                     self.config.outlet_pipe_diameter)
        
        cd = 1.0 / np.sqrt(total_loss)
        cd = np.clip(cd, 0.4, 0.95)  # Batasi Cd antara 0.4 dan 0.95
        
        # Kecepatan aktual
        actual_velocity = theoretical_velocity * cd
        
        # Batasi kecepatan maksimum
        MAX_GRAVITY_VELOCITY = 5.0  # m/s
        actual_velocity = min(actual_velocity, MAX_GRAVITY_VELOCITY)
        
        # Laju aliran volumetrik
        flow_rate = outlet_area * actual_velocity
        
        return flow_rate
    
    def calculate_simultaneous_flow(self, water_height: float, 
                                   inlet_active: bool = True,
                                   outlet_active: bool = True) -> Tuple[float, float, float]:
        """
        Hitung laju aliran saat pengisian dan pengosongan bersamaan
        """
        inlet_rate = self.calculate_inlet_flow_rate(water_height) if inlet_active else 0.0
        outlet_rate = self.calculate_outlet_flow_rate(water_height) if outlet_active else 0.0
        net_rate = inlet_rate - outlet_rate
        
        return inlet_rate, outlet_rate, net_rate
    
    def find_equilibrium_height(self) -> Optional[float]:
        """
        Cari titik keseimbangan (equilibrium) dimana Q_in = Q_out
        """
        from scipy.optimize import minimize_scalar
        
        def net_flow(h):
            if h < 0 or h > self.config.tank_height:
                return float('inf')
            Q_in = self.calculate_inlet_flow_rate(h)
            Q_out = self.calculate_outlet_flow_rate(h)
            return abs(Q_in - Q_out)
        
        # Cari di seluruh rentang ketinggian
        result = minimize_scalar(net_flow, bounds=(0, self.config.tank_height), method='bounded')
        
        if result.fun < 1e-6:  # Jika net flow sangat kecil
            return result.x
        return None
    
    def calculate_tank_cross_section(self) -> float:
        """Hitung luas penampang tangki"""
        return np.pi * (self.config.tank_diameter/2)**2
    
    def height_to_volume(self, height: float) -> float:
        """Konversi ketinggian ke volume"""
        return self.calculate_tank_cross_section() * height
    
    def volume_to_height(self, volume: float) -> float:
        """Konversi volume ke ketinggian"""
        return volume / self.calculate_tank_cross_section()
    
    def calculate_optimal_tank_size(self) -> Dict:
        """Hitung ukuran tangki optimal"""
        cross_section = self.calculate_tank_cross_section()
        
        # Volume minimum untuk cadangan 1.5 hari
        min_volume = self.config.daily_water_demand * 1.5
        
        # Diameter optimal (rasio tinggi:diameter = 1.5:1)
        optimal_diameter = (4 * min_volume / (1.5 * np.pi))**(1/3)
        optimal_height = 1.5 * optimal_diameter
        
        return {
            'min_volume': min_volume,
            'optimal_diameter': optimal_diameter,
            'optimal_height': optimal_height,
            'optimal_volume': np.pi * (optimal_diameter/2)**2 * optimal_height,
            'current_diameter': self.config.tank_diameter,
            'current_height': self.config.tank_height,
            'current_volume': self.config.tank_volume
        }

# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class DifferentialEquations:
    """Sistem persamaan diferensial untuk simulasi"""
    
    def __init__(self, physics_model: WaterTankPhysics):
        self.physics = physics_model
        self.config = physics_model.config
    
    def system_equations(self, t: float, y: np.ndarray, 
                        inlet_active: bool = True,
                        outlet_active: bool = True) -> np.ndarray:
        """
        Sistem persamaan diferensial:
        dh/dt = (Q_in(h) - Q_out(h)) / A_tank
        """
        h = np.clip(y[0], 0, self.config.tank_height)
        
        # Hitung laju aliran
        Q_in, Q_out, net_rate = self.physics.calculate_simultaneous_flow(h, inlet_active, outlet_active)
        
        # Luas penampang tangki
        A = self.physics.calculate_tank_cross_section()
        
        # Perubahan ketinggian
        if A > 0:
            dh_dt = net_rate / A
        else:
            dh_dt = 0.0
        
        return np.array([dh_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        """Kondisi awal"""
        return np.array([self.config.initial_water_height])

# ====================
# 4. SIMULATOR UTAMA 
# ====================

class WaterTankSimulator:
    """Simulator utama"""
    
    def __init__(self, config: WaterTankConfig):
        self.config = config
        self.physics = WaterTankPhysics(config)
        self.equations = DifferentialEquations(self.physics)
        
        # Results storage
        self.time_history = None
        self.height_history = None
        self.volume_history = None
        self.inlet_rate_history = None
        self.outlet_rate_history = None
        self.net_rate_history = None
        self.results = None
    
    def run_simulation(self, inlet_active: bool = True, 
                      outlet_active: bool = True,
                      skip_metrics: bool = False) -> Dict:
        """Jalankan simulasi"""
        
        t_span = (0, self.config.simulation_time)
        t_eval = np.arange(0, self.config.simulation_time, self.config.time_step)
        y0 = self.equations.get_initial_conditions()
        
        # Solve ODE
        solution = solve_ivp(
            fun=lambda t, y: self.equations.system_equations(t, y, inlet_active, outlet_active),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        # Store results
        self.time_history = solution.t / 60.0  # menit
        self.height_history = solution.y[0]
        
        A = self.physics.calculate_tank_cross_section()
        self.volume_history = self.height_history * A
        
        # Calculate flow rates
        self.inlet_rate_history = []
        self.outlet_rate_history = []
        self.net_rate_history = []
        
        for h in self.height_history:
            Q_in, Q_out, Q_net = self.physics.calculate_simultaneous_flow(h, inlet_active, outlet_active)
            self.inlet_rate_history.append(Q_in)
            self.outlet_rate_history.append(Q_out)
            self.net_rate_history.append(Q_net)
        
        # Calculate metrics
        if not skip_metrics:
            self.results = self._calculate_comprehensive_metrics(inlet_active, outlet_active)
        else:
            self.results = self._calculate_basic_metrics()
        
        return self.results
    
    def _calculate_basic_metrics(self) -> Dict:
        """Metrik dasar - HANYA volume awal dan akhir"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi dulu")
        
        A = self.physics.calculate_tank_cross_section()
        initial_volume = A * self.config.initial_water_height
        final_volume = self.volume_history[-1]
        
        return {
            'max_height': float(np.max(self.height_history)),
            'min_height': float(np.min(self.height_history)),
            'final_height': float(self.height_history[-1]),
            'initial_height': float(self.config.initial_water_height),
            'max_volume': float(np.max(self.volume_history)),
            'min_volume': float(np.min(self.volume_history)),
            'initial_volume': float(initial_volume),
            'final_volume': float(final_volume),
            'max_inlet_rate': float(np.max(self.inlet_rate_history)) if self.inlet_rate_history else 0.0,
            'max_outlet_rate': float(np.max(self.outlet_rate_history)) if self.outlet_rate_history else 0.0,
            'avg_inlet_rate': float(np.mean(self.inlet_rate_history)) if self.inlet_rate_history else 0.0,
            'avg_outlet_rate': float(np.mean(self.outlet_rate_history)) if self.outlet_rate_history else 0.0,
            'tank_full': bool(self.height_history[-1] >= self.config.tank_height - 0.01),
            'tank_empty': bool(self.height_history[-1] <= 0.01),
            'time_to_fill': None,
            'time_to_empty': None
        }
    
    def _calculate_comprehensive_metrics(self, inlet_active: bool, outlet_active: bool) -> Dict:
        """Metrik komprehensif"""
        metrics = self._calculate_basic_metrics()
        
        # Cari waktu mencapai penuh/kosong
        if inlet_active and not outlet_active:
            for i, h in enumerate(self.height_history):
                if h >= self.config.tank_height:
                    metrics['time_to_fill'] = float(self.time_history[i])
                    break
        
        if not inlet_active and outlet_active:
            for i, h in enumerate(self.height_history):
                if h <= 0.01:
                    metrics['time_to_empty'] = float(self.time_history[i])
                    break
        
        # Analisis untuk skenario bersamaan
        if inlet_active and outlet_active:
            # Cari titik keseimbangan
            metrics['equilibrium_height'] = self.physics.find_equilibrium_height()
            
            # Analisis tren
            if len(self.height_history) > 1:
                dh = self.height_history[-1] - self.height_history[0]
                if dh > 0.01:
                    metrics['trend'] = 'Naik (pengisian dominan)'
                elif dh < -0.01:
                    metrics['trend'] = 'Turun (pengosongan dominan)'
                else:
                    metrics['trend'] = 'Stabil (mendekati equilibrium)'
        
        return metrics
    
    def calculate_fill_time_detailed(self) -> Dict:
        """Hitung waktu pengisian dengan analisis detail"""
        fill_config = self.config.copy()
        fill_config.initial_water_height = 0.0
        
        fill_sim = WaterTankSimulator(fill_config)
        fill_sim.run_simulation(inlet_active=True, outlet_active=False, skip_metrics=True)
        
        # Waktu pengisian
        fill_time = fill_sim.time_history[-1]
        for i, h in enumerate(fill_sim.height_history):
            if h >= self.config.tank_height:
                fill_time = fill_sim.time_history[i]
                break
        
        # Profil laju aliran
        heights = np.linspace(0, self.config.tank_height, 20)
        flow_rates = []
        pressures = []
        
        for h in heights:
            Q = self.physics.calculate_inlet_flow_rate(h)
            flow_rates.append(float(Q * 3600))  # m³/jam
            P_hydro = self.config.water_density * self.config.gravity * h / 1000  # kPa
            pressures.append(float(P_hydro))
        
        return {
            'fill_time_minutes': float(fill_time),
            'fill_time_hours': float(fill_time / 60),
            'reached_full': bool(fill_time < fill_sim.time_history[-1]),
            'profile': {
                'heights': [float(h) for h in heights],
                'flow_rates': flow_rates,
                'hydrostatic_pressures': pressures
            }
        }
    
    def calculate_empty_time_detailed(self) -> Dict:
        """Hitung waktu pengosongan dengan analisis detail"""
        empty_config = self.config.copy()
        empty_config.initial_water_height = self.config.tank_height
        
        empty_sim = WaterTankSimulator(empty_config)
        empty_sim.run_simulation(inlet_active=False, outlet_active=True, skip_metrics=True)
        
        # Waktu pengosongan
        empty_time = empty_sim.time_history[-1]
        for i, h in enumerate(empty_sim.height_history):
            if h <= 0.01:
                empty_time = empty_sim.time_history[i]
                break
        
        # Waktu paruh
        half_height = self.config.tank_height / 2
        half_time = None
        for i, h in enumerate(empty_sim.height_history):
            if h <= half_height:
                half_time = empty_sim.time_history[i]
                break
        
        # Analisis Torricelli
        heights = np.linspace(0.1, self.config.tank_height, 20)
        theoretical_velocities = []
        actual_velocities = []
        flow_rates = []
        
        outlet_area = np.pi * (self.config.outlet_pipe_diameter/2)**2
        
        # Hitung koefisien discharge
        total_loss = (1.0 + self.config.outlet_loss_coefficient + 
                     self.config.friction_factor * 
                     self.config.outlet_pipe_length / 
                     self.config.outlet_pipe_diameter)
        cd = 1.0 / np.sqrt(total_loss)
        cd = np.clip(cd, 0.4, 0.95)
        
        for h in heights:
            v_theor = float(np.sqrt(2 * self.config.gravity * h))
            v_actual = float(v_theor * cd)
            Q = float(outlet_area * v_actual * 3600)  # m³/jam
            
            theoretical_velocities.append(v_theor)
            actual_velocities.append(v_actual)
            flow_rates.append(Q)
        
        # Waktu teoritis
        A_tank = self.physics.calculate_tank_cross_section()
        theoretical_time = (2 * A_tank * np.sqrt(self.config.tank_height)) / (cd * outlet_area * np.sqrt(2 * self.config.gravity))
        
        return {
            'empty_time_minutes': float(empty_time),
            'empty_time_hours': float(empty_time / 60),
            'half_time_minutes': float(half_time) if half_time else None,
            'reached_empty': bool(empty_time < empty_sim.time_history[-1]),
            'cd': float(cd),
            'theoretical_time_minutes': float(theoretical_time / 60),
            'profile': {
                'heights': [float(h) for h in heights],
                'theoretical_velocities': theoretical_velocities,
                'actual_velocities': actual_velocities,
                'flow_rates': flow_rates
            }
        }
    
    def analyze_simultaneous_scenario(self) -> Dict:
        """Analisis detail untuk skenario bersamaan"""
        
        # Cari titik equilibrium
        equilibrium_height = self.physics.find_equilibrium_height()
        
        # Analisis net flow
        net_rates = np.array(self.net_rate_history)
        
        # Klasifikasi perilaku
        if equilibrium_height:
            if self.height_history[-1] > equilibrium_height + 0.1:
                behavior = "Menuju equilibrium dari atas"
            elif self.height_history[-1] < equilibrium_height - 0.1:
                behavior = "Menuju equilibrium dari bawah"
            else:
                behavior = "Mendekati equilibrium"
        else:
            if np.mean(net_rates) > 0:
                behavior = "Pengisian dominan"
            else:
                behavior = "Pengosongan dominan"
        
        # Hitung waktu mencapai equilibrium
        time_to_equilibrium = None
        if equilibrium_height:
            for i, h in enumerate(self.height_history):
                if abs(h - equilibrium_height) < 0.05:
                    time_to_equilibrium = self.time_history[i]
                    break
        
        return {
            'equilibrium_height': float(equilibrium_height) if equilibrium_height else None,
            'equilibrium_exists': equilibrium_height is not None,
            'behavior': behavior,
            'time_to_equilibrium_minutes': float(time_to_equilibrium) if time_to_equilibrium else None,
            'avg_net_rate': float(np.mean(net_rates) * 3600),
            'max_net_rate': float(np.max(np.abs(net_rates)) * 3600),
            'final_trend': 'Naik' if net_rates[-1] > 0 else 'Turun' if net_rates[-1] < 0 else 'Stabil'
        }

# ====================
# 5. VISUALISASI (DIPERBAIKI - HAPUS VOLUME MASUK/KELUAR)
# ====================

class PlotlyVisualization:
    """Visualisasi hasil simulasi"""
    
    @staticmethod
    def plot_water_height(simulator: WaterTankSimulator, title: str = "Profil Ketinggian Air"):
        """Plot profil ketinggian"""
        fig = go.Figure()
        
        time = simulator.time_history
        height = simulator.height_history
        config = simulator.config
        
        # Garis utama
        fig.add_trace(go.Scatter(
            x=time, y=height,
            mode='lines',
            name='Ketinggian Air',
            line=dict(color='#1f77b4', width=3),
            fill='tozeroy',
            fillcolor='rgba(31, 119, 180, 0.1)',
            hovertemplate='<b>Waktu</b>: %{x:.1f} menit<br><b>Ketinggian</b>: %{y:.2f} m<br><b>Volume</b>: %{customdata:.2f} m³<extra></extra>',
            customdata=simulator.volume_history
        ))
        
        # Titik awal
        fig.add_trace(go.Scatter(
            x=[time[0]], y=[height[0]],
            mode='markers',
            name=f'Awal: {height[0]:.2f} m',
            marker=dict(color='blue', size=10, symbol='circle')
        ))
        
        # Titik akhir
        fig.add_trace(go.Scatter(
            x=[time[-1]], y=[height[-1]],
            mode='markers',
            name=f'Akhir: {height[-1]:.2f} m',
            marker=dict(color='green', size=10, symbol='circle')
        ))
        
        # Garis referensi
        fig.add_hline(y=config.tank_height, line_dash="dash", line_color="red",
                     annotation_text=f"Maks: {config.tank_height:.1f} m")
        fig.add_hline(y=0, line_dash="dash", line_color="gray",
                     annotation_text="Dasar")
        
        fig.update_layout(
            title=title,
            xaxis_title="Waktu (menit)",
            yaxis_title="Ketinggian Air (m)",
            hovermode="x unified",
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_flow_rates(simulator: WaterTankSimulator):
        """Plot laju aliran"""
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Laju Aliran vs Waktu', 'Laju Aliran Rata-rata'),
            specs=[[{"secondary_y": False}, {"type": "bar"}]]
        )
        
        time = simulator.time_history
        
        # Plot 1: Laju aliran vs waktu
        fig.add_trace(
            go.Scatter(x=time, y=simulator.inlet_rate_history,
                      mode='lines', name='Q_in (masuk)',
                      line=dict(color='green', width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=time, y=simulator.outlet_rate_history,
                      mode='lines', name='Q_out (keluar)',
                      line=dict(color='red', width=2)),
            row=1, col=1
        )
        
        # Plot 2: Bar chart rata-rata
        avg_in = float(np.mean(simulator.inlet_rate_history)) if simulator.inlet_rate_history else 0
        avg_out = float(np.mean(simulator.outlet_rate_history)) if simulator.outlet_rate_history else 0
        
        fig.add_trace(
            go.Bar(x=['Masuk', 'Keluar'], y=[avg_in, avg_out],
                  marker_color=['green', 'red'],
                  text=[f'{avg_in:.3f} m³/s', f'{avg_out:.3f} m³/s'],
                  textposition='auto'),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=True, template="plotly_white")
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_yaxes(title_text="Laju Aliran (m³/s)", row=1, col=1)
        fig.update_yaxes(title_text="Laju Aliran (m³/s)", row=1, col=2)
        
        return fig
    
    @staticmethod
    def plot_simultaneous_analysis(simulator: WaterTankSimulator, analysis: Dict):
        """Plot analisis untuk skenario bersamaan"""
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Profil Ketinggian dengan Equilibrium', 'Net Flow vs Waktu')
        )
        
        time = simulator.time_history
        height = simulator.height_history
        config = simulator.config
        
        # Plot 1: Height with equilibrium
        fig.add_trace(
            go.Scatter(x=time, y=height, mode='lines',
                      name='Ketinggian', line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        if analysis['equilibrium_height']:
            fig.add_hline(y=analysis['equilibrium_height'], line_dash="dot",
                         line_color="green", row=1, col=1,
                         annotation_text=f"Equilibrium: {analysis['equilibrium_height']:.2f} m")
        
        # Plot 2: Net flow
        fig.add_trace(
            go.Scatter(x=time, y=simulator.net_rate_history,
                      mode='lines', name='Net Flow',
                      line=dict(color='purple', width=2)),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=True, template="plotly_white")
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=2)
        fig.update_yaxes(title_text="Ketinggian (m)", row=1, col=1)
        fig.update_yaxes(title_text="Net Flow (m³/s)", row=1, col=2)
        
        return fig
    
    @staticmethod
    def plot_tank_status(simulator: WaterTankSimulator):
        """Plot dashboard status tangki - HAPUS volume masuk/keluar"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Profil Ketinggian', 'Volume Air', 'Distribusi Aliran', 'Ringkasan Metrik'),
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "table"}]
            ]
        )
        
        time = simulator.time_history
        results = simulator.results or {}
        
        # Plot 1: Ketinggian
        fig.add_trace(
            go.Scatter(x=time, y=simulator.height_history,
                      mode='lines', name='Ketinggian',
                      line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        # Plot 2: Volume
        fig.add_trace(
            go.Scatter(x=time, y=simulator.volume_history,
                      mode='lines', name='Volume',
                      line=dict(color='purple', width=2)),
            row=1, col=2
        )
        
        # Plot 3: Distribusi aliran rata-rata
        avg_in = float(np.mean(simulator.inlet_rate_history)) if simulator.inlet_rate_history else 0
        avg_out = float(np.mean(simulator.outlet_rate_history)) if simulator.outlet_rate_history else 0
        
        fig.add_trace(
            go.Bar(x=['Masuk', 'Keluar'], y=[avg_in, avg_out],
                  marker_color=['green', 'red']),
            row=2, col=1
        )
        
        # Plot 4: Tabel ringkasan - HANYA volume awal dan akhir
        table_data = [
            ["Volume Awal", f"{results.get('initial_volume', 0):.2f} m³"],
            ["Volume Akhir", f"{results.get('final_volume', 0):.2f} m³"],
            ["Ketinggian Awal", f"{results.get('initial_height', 0):.2f} m"],
            ["Ketinggian Akhir", f"{results.get('final_height', 0):.2f} m"],
            ["Q_in Rata-rata", f"{results.get('avg_inlet_rate', 0):.3f} m³/s"],
            ["Q_out Rata-rata", f"{results.get('avg_outlet_rate', 0):.3f} m³/s"],
            ["Status", "✅ Penuh" if results.get('tank_full') else ("⚠️ Kosong" if results.get('tank_empty') else "🔄 Proses")]
        ]
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Metrik', 'Nilai'], 
                          fill_color='lightblue',
                          font=dict(size=12)),
                cells=dict(values=list(zip(*table_data)), 
                          fill_color='white',
                          font=dict(size=11))
            ),
            row=2, col=2
        )
        
        fig.update_layout(height=600, showlegend=True, template="plotly_white")
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=2)
        fig.update_yaxes(title_text="Ketinggian (m)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=2)
        fig.update_yaxes(title_text="Laju Aliran (m³/s)", row=2, col=1)
        
        return fig

# ====================
# 6. FUNGSI TAMPILAN (DIPERBAIKI)
# ====================

def display_fill_time_results(fill_results):
    """Tampilkan hasil pengisian"""
    if fill_results['reached_full']:
        st.success(f"✅ Tangki PENUH dalam **{fill_results['fill_time_minutes']:.1f} menit** ({fill_results['fill_time_hours']:.2f} jam)")
    else:
        st.warning(f"⚠️ Tangki BELUM PENUH setelah {fill_results['fill_time_minutes']:.1f} menit")
    
    # Grafik profil
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fill_results['profile']['heights'],
        y=fill_results['profile']['flow_rates'],
        mode='lines+markers',
        name='Laju Aliran',
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=fill_results['profile']['heights'],
        y=fill_results['profile']['hydrostatic_pressures'],
        mode='lines',
        name='Tekanan Hidrostatik',
        line=dict(color='red', width=2, dash='dash'),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title="Profil Pengisian",
        xaxis_title="Ketinggian Air (m)",
        yaxis_title="Laju Aliran (m³/jam)",
        yaxis2=dict(title="Tekanan (kPa)", overlaying='y', side='right'),
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

def display_empty_time_results(empty_results):
    """Tampilkan hasil pengosongan"""
    if empty_results['reached_empty']:
        st.success(f"✅ Tangki KOSONG dalam **{empty_results['empty_time_minutes']:.1f} menit** ({empty_results['empty_time_hours']:.2f} jam)")
    else:
        st.warning(f"⚠️ Tangki BELUM KOSONG setelah {empty_results['empty_time_minutes']:.1f} menit")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Waktu Paruh", f"{empty_results['half_time_minutes']:.1f} menit" if empty_results['half_time_minutes'] else "N/A")
    with col2:
        st.metric("Koefisien Discharge (Cd)", f"{empty_results['cd']:.3f}")
    with col3:
        st.metric("Waktu Teoritis", f"{empty_results['theoretical_time_minutes']:.1f} menit")
    
    # Grafik profil
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(
            x=empty_results['profile']['heights'],
            y=empty_results['profile']['flow_rates'],
            mode='lines+markers',
            name='Laju Aliran',
            line=dict(color='red', width=2)
        ),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(
            x=empty_results['profile']['heights'],
            y=empty_results['profile']['actual_velocities'],
            mode='lines',
            name='Kecepatan Aktual',
            line=dict(color='orange', width=2)
        ),
        secondary_y=True
    )
    
    fig.add_trace(
        go.Scatter(
            x=empty_results['profile']['heights'],
            y=empty_results['profile']['theoretical_velocities'],
            mode='lines',
            name='Kecepatan Teoritis',
            line=dict(color='gray', width=2, dash='dash')
        ),
        secondary_y=True
    )
    
    fig.update_layout(
        title="Profil Pengosongan (Hukum Torricelli)",
        xaxis_title="Ketinggian Air (m)",
        height=400
    )
    fig.update_yaxes(title_text="Laju Aliran (m³/jam)", secondary_y=False)
    fig.update_yaxes(title_text="Kecepatan (m/s)", secondary_y=True)
    
    st.plotly_chart(fig, use_container_width=True)

def display_simultaneous_results(simulator, analysis):
    """Tampilkan analisis skenario bersamaan"""
    st.subheader("📊 Analisis Sistem Bersamaan")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if analysis['equilibrium_height']:
            st.metric("Titik Equilibrium", f"{analysis['equilibrium_height']:.2f} m")
        else:
            st.metric("Titik Equilibrium", "Tidak ada")
    
    with col2:
        st.metric("Rata-rata Net Flow", f"{analysis['avg_net_rate']:.2f} m³/jam")
    
    with col3:
        st.metric("Perilaku", analysis['behavior'])
    
    if analysis['time_to_equilibrium_minutes']:
        st.success(f"✅ Mencapai equilibrium dalam {analysis['time_to_equilibrium_minutes']:.1f} menit")

def create_sidebar():
    """Buat sidebar untuk input parameter"""
    st.sidebar.title("⚙️ Parameter Tangki Air")
    
    st.sidebar.subheader("📏 Dimensi Tangki")
    tank_diameter = st.sidebar.slider("Diameter Tangki (m)", 0.5, 5.0, 2.0, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tangki (m)", 1.0, 10.0, 3.0, 0.1)
    initial_height = st.sidebar.slider("Ketinggian Air Awal (m)", 0.0, tank_height, 0.5, 0.1)
    
    st.sidebar.subheader("🔧 Parameter Pipa")
    inlet_diameter = st.sidebar.slider("Diameter Pipa Inlet (cm)", 2.0, 30.0, 10.0, 1.0) / 100
    outlet_diameter = st.sidebar.slider("Diameter Pipa Outlet (cm)", 2.0, 30.0, 15.0, 1.0) / 100
    pump_pressure = st.sidebar.slider("Tekanan Pompa (bar)", 0.5, 5.0, 2.0, 0.1) * 100000
    
    st.sidebar.subheader("👥 Kebutuhan Air")
    occupants = st.sidebar.number_input("Jumlah Penghuni", 10, 500, 100, 10)
    consumption = st.sidebar.slider("Konsumsi per Orang (L/hari)", 50, 300, 150, 10)
    
    st.sidebar.subheader("⏱️ Parameter Simulasi")
    sim_time = st.sidebar.slider("Waktu Simulasi (jam)", 1, 24, 6, 1) * 3600
    
    with st.sidebar.expander("⚡ Parameter Lanjutan"):
        inlet_loss = st.slider("Koef. Kerugian Inlet", 0.1, 2.0, 0.5, 0.1)
        outlet_loss = st.slider("Koef. Kerugian Outlet", 0.1, 2.0, 0.8, 0.1)
        friction = st.slider("Faktor Gesekan Pipa", 0.01, 0.05, 0.02, 0.01)
    
    config = WaterTankConfig(
        tank_diameter=tank_diameter,
        tank_height=tank_height,
        initial_water_height=initial_height,
        inlet_pipe_diameter=inlet_diameter,
        outlet_pipe_diameter=outlet_diameter,
        pump_pressure=pump_pressure,
        building_occupants=occupants,
        water_consumption_per_person=consumption,
        simulation_time=sim_time,
        inlet_loss_coefficient=inlet_loss,
        outlet_loss_coefficient=outlet_loss,
        friction_factor=friction
    )
    
    return config

def display_results(simulator, results, scenario_desc):
    """Tampilkan ringkasan hasil - HANYA volume awal dan akhir"""
    st.subheader(f"📊 Ringkasan Hasil - {scenario_desc}")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Ketinggian Awal", f"{results['initial_height']:.2f} m")
        st.metric("Volume Awal", f"{results['initial_volume']:.2f} m³")
    
    with col2:
        st.metric("Ketinggian Akhir", f"{results['final_height']:.2f} m")
        st.metric("Volume Akhir", f"{results['final_volume']:.2f} m³")
    
    with col3:
        if results.get('time_to_fill'):
            st.metric("Waktu Pengisian", f"{results['time_to_fill']:.1f} menit")
        if results.get('time_to_empty'):
            st.metric("Waktu Pengosongan", f"{results['time_to_empty']:.1f} menit")
        if results.get('equilibrium_height'):
            st.metric("Titik Equilibrium", f"{results['equilibrium_height']:.2f} m")
    
    with col4:
        st.metric("Q_in Rata-rata", f"{results['avg_inlet_rate']*1000:.1f} L/s")
        st.metric("Q_out Rata-rata", f"{results['avg_outlet_rate']*1000:.1f} L/s")
        
        if results['tank_full']:
            st.success("✅ STATUS: Tangki Penuh")
        elif results['tank_empty']:
            st.warning("⚠️ STATUS: Tangki Kosong")
        else:
            trend = results.get('trend', 'Dalam Proses')
            st.info(f"ℹ️ STATUS: {trend}")

def main():
    """Aplikasi utama"""
    st.set_page_config(
        page_title="💧 Simulasi Tangki Air Asrama",
        page_icon="💧",
        layout="wide"
    )
    
    st.title("💧 Simulasi Sistem Tangki Air Asrama")
    st.markdown("Model fisika realistis dengan Hukum Torricelli & Tekanan Hidrostatik")
    
    # Sidebar
    config = create_sidebar()
    
    # Pilihan skenario
    st.subheader("🎮 Pilih Skenario Simulasi")
    scenario = st.radio(
        "Mode Operasi:",
        ["🚰 Pengisian Saja", "🌊 Pengosongan Saja", "🔄 Pengisian & Pengosongan Bersamaan"],
        horizontal=True
    )
    
    # Mapping skenario
    if "Pengisian Saja" in scenario:
        inlet_active, outlet_active = True, False
        scenario_desc = "Hanya Pengisian"
    elif "Pengosongan Saja" in scenario:
        inlet_active, outlet_active = False, True
        scenario_desc = "Hanya Pengosongan"
    else:
        inlet_active, outlet_active = True, True
        scenario_desc = "Pengisian & Pengosongan Bersamaan"
    
    # Jalankan simulasi
    with st.spinner("⏳ Menjalankan simulasi..."):
        simulator = WaterTankSimulator(config)
        results = simulator.run_simulation(inlet_active, outlet_active, skip_metrics=False)
    
    # Tampilkan hasil
    display_results(simulator, results, scenario_desc)
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Profil Ketinggian",
        "📊 Analisis Aliran",
        "⏱️ Waktu Pengisian",
        "🌊 Waktu Pengosongan",
        "📋 Dashboard"
    ])
    
    with tab1:
        st.subheader(f"📈 Profil Ketinggian Air")
        fig_height = PlotlyVisualization.plot_water_height(simulator)
        st.plotly_chart(fig_height, use_container_width=True)
    
    with tab2:
        st.subheader("📊 Analisis Laju Aliran")
        fig_flow = PlotlyVisualization.plot_flow_rates(simulator)
        st.plotly_chart(fig_flow, use_container_width=True)
        
        if inlet_active and outlet_active:
            st.subheader("⚖️ Analisis Sistem Bersamaan")
            simultaneous_analysis = simulator.analyze_simultaneous_scenario()
            display_simultaneous_results(simulator, simultaneous_analysis)
            
            fig_sim = PlotlyVisualization.plot_simultaneous_analysis(simulator, simultaneous_analysis)
            st.plotly_chart(fig_sim, use_container_width=True)
    
    with tab3:
        st.subheader("⏱️ Analisis Waktu Pengisian")
        if st.button("🚰 Hitung Waktu Pengisian Detail", type="primary", use_container_width=True):
            with st.spinner("Menghitung..."):
                fill_results = simulator.calculate_fill_time_detailed()
                display_fill_time_results(fill_results)
    
    with tab4:
        st.subheader("🌊 Analisis Waktu Pengosongan")
        if st.button("🌊 Hitung Waktu Pengosongan Detail", type="primary", use_container_width=True):
            with st.spinner("Menghitung..."):
                empty_results = simulator.calculate_empty_time_detailed()
                display_empty_time_results(empty_results)
    
    with tab5:
        st.subheader("📋 Dashboard Status")
        fig_status = PlotlyVisualization.plot_tank_status(simulator)
        st.plotly_chart(fig_status, use_container_width=True)

if __name__ == "__main__":
    main()