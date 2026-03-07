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
    inlet_velocity: float = 1.5           # m/s
    outlet_velocity: float = 2.0           # m/s (saat gravitasi)
    pump_pressure: float = 200000.0        # Pa (tekanan pompa)
    
    # Kondisi awal
    initial_water_height: float = 0.5      # m
    initial_water_volume: float = field(init=False, default=None)  # m³
    
    # Parameter fisik
    water_density: float = 1000.0          # kg/m³
    gravity: float = 9.81                   # m/s²
    water_viscosity: float = 0.001          # Pa·s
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
                                   self.water_consumption_per_person / 1000.0)  # m³/hari
        
        # Validasi
        if self.initial_water_height > self.tank_height:
            st.warning("Peringatan: Ketinggian air awal melebihi tinggi tangki!")
        
        if self.daily_water_demand > self.tank_volume * 24:
            st.warning("Peringatan: Kebutuhan air melebihi kapasitas suplai tangki!")
    
    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                 if k not in ['tank_volume', 'initial_water_volume', 'daily_water_demand']}
        new_config = WaterTankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update satu parameter dan hitung ulang atribut turunan"""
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
        # Batas kecepatan realistis untuk pipa air (SNI 03-6481-2000)
        self.MAX_VELOCITY = 3.0  # m/s (kecepatan maksimum aman)
        self.MIN_VELOCITY = 0.6  # m/s (kecepatan minimum hindari sedimentasi)
    
    def calculate_inlet_flow_rate(self, water_height: float) -> float:
        """
        Hitung laju aliran masuk REALISTIS (m³/s)
        - Kecepatan dibatasi maksimum 3 m/s
        - Mempertimbangkan tekanan pompa vs tekanan hidrostatik
        """
        # Luas penampang pipa inlet
        inlet_area = np.pi * (self.config.inlet_pipe_diameter/2)**2
        
        # Tekanan hidrostatik dari ketinggian air
        hydrostatic_pressure = self.config.water_density * self.config.gravity * water_height
        
        # Tekanan efektif (pompa - hidrostatik)
        effective_pressure = self.config.pump_pressure - hydrostatic_pressure
        
        # Jika tekanan efektif terlalu kecil, tidak ada aliran
        if effective_pressure <= 10000:  # Minimum 0.1 bar
            return 0.0
        
        # Kecepatan teoritis dari tekanan (Persamaan Bernoulli)
        theoretical_velocity = np.sqrt(2 * effective_pressure / self.config.water_density)
        
        # TERAPKAN BATAS KECEPATAN REALISTIS
        actual_velocity = min(theoretical_velocity, self.MAX_VELOCITY)
        
        # Faktor kerugian (loss coefficient)
        loss_factor = 1.0 / (1.0 + self.config.inlet_loss_coefficient + 
                            self.config.friction_factor * 
                            self.config.inlet_pipe_length / 
                            self.config.inlet_pipe_diameter)
        
        # Laju aliran volumetrik
        flow_rate = inlet_area * actual_velocity * loss_factor
        
        return max(flow_rate, 0.0)
    
    def calculate_outlet_flow_rate(self, water_height: float) -> float:
        """
        Hitung laju aliran keluar REALISTIS (m³/s)
        - Menggunakan Hukum Torricelli: v = √(2gh)
        - Koefisien discharge realistis (0.4-0.95)
        """
        if water_height <= 0.01:  # Threshold 1 cm
            return 0.0
        
        # Luas penampang pipa outlet
        outlet_area = np.pi * (self.config.outlet_pipe_diameter/2)**2
        
        # Kecepatan teoritis Torricelli
        theoretical_velocity = np.sqrt(2 * self.config.gravity * water_height)
        
        # BATAS KECEPATAN MAKSIMUM UNTUK ALIRAN GRAVITASI
        MAX_GRAVITY_VELOCITY = 5.0  # m/s (cegah erosi pipa)
        
        # Koefisien discharge yang lebih realistis
        base_cd = 1.0 / np.sqrt(1.0 + self.config.outlet_loss_coefficient)
        
        # Koreksi untuk pipa panjang
        friction_correction = 1.0 / np.sqrt(1.0 + self.config.friction_factor * 
                                            self.config.outlet_pipe_length / 
                                            self.config.outlet_pipe_diameter)
        
        cd = base_cd * friction_correction
        cd = np.clip(cd, 0.4, 0.95)  # Batasi koefisien discharge
        
        # Kecepatan aktual dengan batasan
        actual_velocity = min(theoretical_velocity * cd, MAX_GRAVITY_VELOCITY)
        
        # Laju aliran volumetrik
        flow_rate = outlet_area * actual_velocity
        
        return flow_rate
    
    def calculate_simultaneous_flow(self, water_height: float, 
                                   inlet_active: bool = True,
                                   outlet_active: bool = True) -> Tuple[float, float]:
        """
        Hitung laju aliran saat pengisian dan pengosongan bersamaan
        """
        inlet_rate = self.calculate_inlet_flow_rate(water_height) if inlet_active else 0.0
        outlet_rate = self.calculate_outlet_flow_rate(water_height) if outlet_active else 0.0
        
        return inlet_rate, outlet_rate
    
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
        """
        Hitung ukuran tangki optimal berdasarkan kebutuhan
        """
        cross_section = self.calculate_tank_cross_section()
        
        # Volume minimum untuk memenuhi kebutuhan 1 hari
        min_volume = self.config.daily_water_demand * 1.5  # 1.5 hari cadangan
        
        # Tinggi minimum
        min_height = min_volume / cross_section
        
        # Diameter optimal (asumsi rasio tinggi:diameter = 1.5:1)
        optimal_diameter = (4 * min_volume / (1.5 * np.pi))**(1/3)
        optimal_height = 1.5 * optimal_diameter
        
        return {
            'min_volume': min_volume,
            'min_height': min_height,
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
    """Sistem persamaan diferensial untuk simulasi tangki air"""
    
    def __init__(self, physics_model: WaterTankPhysics):
        self.physics = physics_model
        self.config = physics_model.config
    
    def system_equations(self, t: float, y: np.ndarray, 
                        inlet_active: bool = True,
                        outlet_active: bool = True) -> np.ndarray:
        """
        Sistem persamaan diferensial:
        y = [water_height]
        
        Returns:
        dy/dt = [dh/dt]
        """
        h = y[0]
        
        # Batasi ketinggian antara 0 dan tinggi tangki
        h = np.clip(h, 0, self.config.tank_height)
        
        # Hitung laju aliran
        Q_in, Q_out = self.physics.calculate_simultaneous_flow(h, inlet_active, outlet_active)
        
        # Luas penampang tangki
        A = self.physics.calculate_tank_cross_section()
        
        # Perubahan ketinggian (dh/dt = (Q_in - Q_out) / A)
        if A > 0:
            dh_dt = (Q_in - Q_out) / A
        else:
            dh_dt = 0.0
        
        # Batasi laju perubahan
        dh_dt = np.clip(dh_dt, -0.1, 0.1)
        
        return np.array([dh_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        """Kondisi awal sistem"""
        return np.array([self.config.initial_water_height])

# ====================
# 4. SIMULATOR UTAMA TANGKI AIR
# ====================

class WaterTankSimulator:
    """Simulator utama sistem tangki air"""
    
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
        self.results = None
    
    def run_simulation(self, inlet_active: bool = True, 
                      outlet_active: bool = True,
                      skip_metrics: bool = False) -> Dict:
        """
        Jalankan simulasi dengan opsi aktivasi inlet/outlet
        """
        # Setup time
        t_span = (0, self.config.simulation_time)
        t_eval = np.arange(0, self.config.simulation_time, self.config.time_step)
        
        # Initial conditions
        y0 = self.equations.get_initial_conditions()
        
        # Solve ODE system
        solution = solve_ivp(
            fun=lambda t, y: self.equations.system_equations(t, y, inlet_active, outlet_active),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9
        )
        
        # Store results
        self.time_history = solution.t / 60.0  # Convert to minutes
        self.height_history = solution.y[0]
        
        # Calculate volume
        A = self.physics.calculate_tank_cross_section()
        self.volume_history = self.height_history * A
        
        # Calculate flow rates
        self.inlet_rate_history = []
        self.outlet_rate_history = []
        
        for h in self.height_history:
            Q_in, Q_out = self.physics.calculate_simultaneous_flow(h, inlet_active, outlet_active)
            self.inlet_rate_history.append(Q_in)   # m³/s
            self.outlet_rate_history.append(Q_out) # m³/s
        
        # Calculate metrics
        if not skip_metrics:
            self.results = self._calculate_metrics(inlet_active, outlet_active)
        else:
            self.results = self._calculate_basic_metrics()
        
        return self.results
    
    def _calculate_basic_metrics(self) -> Dict:
        """Hitung metrik dasar"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        # Hitung total volume menggunakan metode trapezoid manual
        total_inlet = 0
        total_outlet = 0
        for i in range(1, len(self.time_history)):
            dt_actual = (self.time_history[i] - self.time_history[i-1]) * 60  # detik
            total_inlet += (self.inlet_rate_history[i-1] + self.inlet_rate_history[i]) / 2 * dt_actual
            total_outlet += (self.outlet_rate_history[i-1] + self.outlet_rate_history[i]) / 2 * dt_actual
        
        metrics = {
            # Ketinggian
            'max_height': np.max(self.height_history),
            'min_height': np.min(self.height_history),
            'final_height': self.height_history[-1],
            'avg_height': np.mean(self.height_history),
            
            # Volume
            'max_volume': np.max(self.volume_history),
            'min_volume': np.min(self.volume_history),
            'final_volume': self.volume_history[-1],
            'avg_volume': np.mean(self.volume_history),
            
            # Laju aliran
            'max_inlet_rate': np.max(self.inlet_rate_history) if self.inlet_rate_history else 0,
            'max_outlet_rate': np.max(self.outlet_rate_history) if self.outlet_rate_history else 0,
            'avg_inlet_rate': np.mean(self.inlet_rate_history) if self.inlet_rate_history else 0,
            'avg_outlet_rate': np.mean(self.outlet_rate_history) if self.outlet_rate_history else 0,
            
            # Total volume yang diproses
            'total_inlet_volume': total_inlet,
            'total_outlet_volume': total_outlet,
            
            # Status
            'tank_full': self.height_history[-1] >= self.config.tank_height - 0.01,
            'tank_empty': self.height_history[-1] <= 0.01,
            
            # Placeholder untuk waktu
            'time_to_fill': None,
            'time_to_empty': None
        }
        
        return metrics
    
    def _calculate_metrics(self, inlet_active: bool, outlet_active: bool) -> Dict:
        """Hitung metrik kinerja tangki"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        # Dapatkan metrik dasar
        metrics = self._calculate_basic_metrics()
        
        # Hitung waktu pengisian dan pengosongan secara terpisah
        if inlet_active and not outlet_active:
            for i, h in enumerate(self.height_history):
                if h >= self.config.tank_height:
                    metrics['time_to_fill'] = self.time_history[i]
                    break
        
        if not inlet_active and outlet_active:
            for i, h in enumerate(self.height_history):
                if h <= 0.01:
                    metrics['time_to_empty'] = self.time_history[i]
                    break
        
        return metrics
    
    def calculate_fill_time(self) -> Optional[Dict]:
        """
        Hitung waktu yang dibutuhkan untuk mengisi dari kosong ke penuh
        """
        # Buat konfigurasi baru dengan ketinggian awal 0
        fill_config = self.config.copy()
        fill_config.initial_water_height = 0.0
        
        # Buat simulator baru
        fill_sim = WaterTankSimulator(fill_config)
        
        # Setup time
        max_time = 24 * 3600  # 24 jam
        t_span = (0, max_time)
        t_eval = np.arange(0, max_time, 60)
        
        # Initial conditions
        y0 = np.array([0.0])
        
        # Solve ODE system untuk pengisian
        solution = solve_ivp(
            fun=lambda t, y: fill_sim.equations.system_equations(t, y, inlet_active=True, outlet_active=False),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        time_history = solution.t / 60.0
        height_history = solution.y[0]
        
        # Cari waktu saat ketinggian mencapai tinggi tangki
        fill_time = None
        fill_index = None
        
        for i, h in enumerate(height_history):
            if h >= self.config.tank_height - 0.001:
                fill_time = time_history[i]
                fill_index = i
                break
        
        if fill_time is None:
            fill_time = time_history[-1]
            fill_index = len(height_history) - 1
        
        # Hitung detail proses pengisian
        inlet_area = np.pi * (self.config.inlet_pipe_diameter/2)**2
        A_tank = self.physics.calculate_tank_cross_section()
        
        # Hitung laju aliran pada berbagai fase
        n_points = min(10, len(height_history))
        indices = np.linspace(0, fill_index, n_points, dtype=int)
        
        flow_rates = []
        heights = []
        effective_pressures = []
        
        for idx in indices:
            h = height_history[idx]
            
            hydrostatic = self.config.water_density * self.config.gravity * h
            effective_pressure = self.config.pump_pressure - hydrostatic
            
            if effective_pressure > 0:
                theoretical_velocity = np.sqrt(2 * effective_pressure / self.config.water_density)
                # Terapkan batas kecepatan maksimum
                MAX_VELOCITY = 3.0
                velocity = min(theoretical_velocity, MAX_VELOCITY)
                
                loss_factor = 1.0 / (1.0 + self.config.inlet_loss_coefficient +
                                    self.config.friction_factor * 
                                    self.config.inlet_pipe_length / 
                                    self.config.inlet_pipe_diameter)
                Q_in = inlet_area * velocity * loss_factor * 3600  # m³/jam
            else:
                Q_in = 0
            
            flow_rates.append(Q_in)
            heights.append(h)
            effective_pressures.append(effective_pressure / 1000)
        
        return {
            'fill_time_minutes': fill_time,
            'fill_time_hours': fill_time / 60,
            'reached_full': fill_index is not None,
            'final_height': height_history[fill_index] if fill_index is not None else height_history[-1],
            'flow_rate_profile': {
                'heights': heights,
                'flow_rates': flow_rates,
                'effective_pressures': effective_pressures
            }
        }
    
    def calculate_empty_time(self) -> Optional[Dict]:
        """
        Hitung waktu yang dibutuhkan untuk mengosongkan dari penuh ke kosong
        """
        # Buat konfigurasi baru dengan ketinggian awal penuh
        empty_config = self.config.copy()
        empty_config.initial_water_height = self.config.tank_height
        
        # Buat simulator baru
        empty_sim = WaterTankSimulator(empty_config)
        
        # Setup time
        max_time = 24 * 3600
        t_span = (0, max_time)
        t_eval = np.arange(0, max_time, 60)
        
        # Initial conditions
        y0 = np.array([self.config.tank_height])
        
        # Solve ODE system untuk pengosongan
        solution = solve_ivp(
            fun=lambda t, y: empty_sim.equations.system_equations(t, y, inlet_active=False, outlet_active=True),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        time_history = solution.t / 60.0
        height_history = solution.y[0]
        
        # Cari waktu saat ketinggian mencapai 0
        empty_time = None
        empty_index = None
        
        for i, h in enumerate(height_history):
            if h <= 0.001:
                empty_time = time_history[i]
                empty_index = i
                break
        
        if empty_time is None:
            empty_time = time_history[-1]
            empty_index = len(height_history) - 1
        
        # Hitung detail proses pengosongan
        outlet_area = np.pi * (self.config.outlet_pipe_diameter/2)**2
        
        n_points = min(10, len(height_history))
        indices = np.linspace(0, empty_index, n_points, dtype=int)
        
        flow_rates = []
        heights = []
        velocities = []
        
        for idx in indices:
            h = height_history[idx]
            
            theoretical_velocity = np.sqrt(2 * self.config.gravity * h)
            
            # Koefisien discharge
            cd = 1.0 / np.sqrt(1.0 + self.config.outlet_loss_coefficient + 
                              self.config.friction_factor * 
                              self.config.outlet_pipe_length / 
                              self.config.outlet_pipe_diameter)
            cd = np.clip(cd, 0.4, 0.95)
            
            actual_velocity = theoretical_velocity * cd
            Q_out = outlet_area * actual_velocity * 3600
            
            flow_rates.append(Q_out)
            heights.append(h)
            velocities.append(actual_velocity)
        
        # Hitung waktu paruh
        half_height = self.config.tank_height / 2
        half_time = None
        for i, h in enumerate(height_history):
            if h <= half_height:
                half_time = time_history[i]
                break
        
        return {
            'empty_time_minutes': empty_time,
            'empty_time_hours': empty_time / 60,
            'half_time_minutes': half_time,
            'reached_empty': empty_index is not None,
            'final_height': height_history[empty_index],
            'flow_rate_profile': {
                'heights': heights,
                'flow_rates': flow_rates,
                'velocities': velocities
            }
        }

# ====================
# 5. VISUALISASI DENGAN PLOTLY (DIPERBAIKI)
# ====================

class PlotlyVisualization:
    """Kelas untuk visualisasi hasil simulasi dengan Plotly - DIPERBAIKI"""
    
    @staticmethod
    def plot_water_height(simulator: WaterTankSimulator, title: str = "Profil Ketinggian Air"):
        """Plot profil ketinggian air dengan informasi yang lebih berguna"""
        fig = go.Figure()
        
        time = simulator.time_history
        height = simulator.height_history
        config = simulator.config
        
        # Hitung titik-titik penting
        max_height_idx = np.argmax(height)
        min_height_idx = np.argmin(height)
        
        # Garis ketinggian utama
        fig.add_trace(go.Scatter(
            x=time, 
            y=height,
            mode='lines',
            name='Ketinggian Air',
            line=dict(color='#1f77b4', width=3),
            hovertemplate='<b>Waktu</b>: %{x:.1f} menit<br><b>Ketinggian</b>: %{y:.2f} m<br><b>Volume</b>: %{customdata:.2f} m³<extra></extra>',
            customdata=simulator.volume_history
        ))
        
        # Titik maksimum
        fig.add_trace(go.Scatter(
            x=[time[max_height_idx]],
            y=[height[max_height_idx]],
            mode='markers',
            name='Tertinggi',
            marker=dict(color='green', size=12, symbol='diamond'),
            hovertemplate='<b>Tertinggi</b>: %{y:.2f} m pada %{x:.1f} menit<extra></extra>'
        ))
        
        # Titik minimum
        fig.add_trace(go.Scatter(
            x=[time[min_height_idx]],
            y=[height[min_height_idx]],
            mode='markers',
            name='Terendah',
            marker=dict(color='red', size=12, symbol='diamond'),
            hovertemplate='<b>Terendah</b>: %{y:.2f} m pada %{x:.1f} menit<extra></extra>'
        ))
        
        # Garis referensi
        fig.add_hline(y=config.tank_height, line_dash="dash", 
                     line_color="red", opacity=0.7,
                     annotation_text=f"Maksimum ({config.tank_height:.1f} m)",
                     annotation_position="top right")
        
        fig.add_hline(y=0, line_dash="dash", 
                     line_color="gray", opacity=0.5,
                     annotation_text="Dasar Tangki",
                     annotation_position="bottom right")
        
        # Zona aman (20% dari tinggi)
        safe_level = config.tank_height * 0.2
        fig.add_hrect(y0=0, y1=safe_level,
                     fillcolor="yellow", opacity=0.2, line_width=0,
                     annotation_text="Zona Kritis",
                     annotation_position="bottom left")
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=20, family="Arial, sans-serif", color="darkblue"),
                x=0.5
            ),
            xaxis_title="Waktu (menit)",
            yaxis_title="Ketinggian Air (m)",
            hovermode="x unified",
            showlegend=True,
            height=500,
            template="plotly_white",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        # Grid dan range
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray', range=[0, config.tank_height * 1.1])
        
        return fig
    
    @staticmethod
    def plot_flow_rates(simulator: WaterTankSimulator):
        """Plot laju aliran dengan perbandingan yang lebih informatif"""
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Laju Aliran vs Waktu', 'Perbandingan Laju Aliran Rata-rata'),
            vertical_spacing=0.2,
            row_heights=[0.6, 0.4]
        )
        
        time = simulator.time_history
        
        # Plot 1: Laju aliran vs waktu
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=simulator.inlet_rate_history,
                mode='lines',
                name='Aliran Masuk',
                line=dict(color='#2ca02c', width=2.5),
                fill='tozeroy',
                fillcolor='rgba(44, 160, 44, 0.2)',
                hovertemplate='Waktu: %{x:.1f} menit<br>Q_in: %{y:.4f} m³/s<br>≈ %{customdata:.1f} L/s<extra></extra>',
                customdata=np.array(simulator.inlet_rate_history) * 1000
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=simulator.outlet_rate_history,
                mode='lines',
                name='Aliran Keluar',
                line=dict(color='#d62728', width=2.5),
                fill='tozeroy',
                fillcolor='rgba(214, 39, 40, 0.2)',
                hovertemplate='Waktu: %{x:.1f} menit<br>Q_out: %{y:.4f} m³/s<br>≈ %{customdata:.1f} L/s<extra></extra>',
                customdata=np.array(simulator.outlet_rate_history) * 1000
            ),
            row=1, col=1
        )
        
        # Plot 2: Bar chart perbandingan
        avg_in = np.mean(simulator.inlet_rate_history) if simulator.inlet_rate_history else 0
        avg_out = np.mean(simulator.outlet_rate_history) if simulator.outlet_rate_history else 0
        max_in = np.max(simulator.inlet_rate_history) if simulator.inlet_rate_history else 0
        max_out = np.max(simulator.outlet_rate_history) if simulator.outlet_rate_history else 0
        
        categories = ['Rata-rata Masuk', 'Rata-rata Keluar', 'Maksimum Masuk', 'Maksimum Keluar']
        values = [avg_in, avg_out, max_in, max_out]
        colors = ['#2ca02c', '#d62728', '#1f77b4', '#ff7f0e']
        
        fig.add_trace(
            go.Bar(
                x=categories,
                y=values,
                marker_color=colors,
                text=[f'{v:.3f} m³/s<br>({v*1000:.0f} L/s)' for v in values],
                textposition='outside',
                textfont=dict(size=12),
                hovertemplate='%{x}: %{y:.4f} m³/s<br>≈ %{customdata:.0f} L/s<extra></extra>',
                customdata=np.array(values) * 1000
            ),
            row=2, col=1
        )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text="Analisis Laju Aliran Air",
                font=dict(size=20, family="Arial, sans-serif", color="darkblue"),
                x=0.5
            ),
            hovermode="x unified",
            showlegend=True,
            height=700,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        # Update axes
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_yaxes(title_text="Laju Aliran (m³/s)", row=1, col=1)
        fig.update_yaxes(title_text="Laju Aliran (m³/s)", row=2, col=1)
        
        return fig
    
    @staticmethod
    def plot_tank_status(simulator: WaterTankSimulator):
        """Plot status tangki dengan dashboard komprehensif"""
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=('Profil Ketinggian Air', 
                          'Volume Air dalam Tangki',
                          'Akumulasi Volume',
                          'Distribusi Aliran',
                          'Perubahan Ketinggian (dh/dt)',
                          'Ringkasan Metrik'),
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "scatter"}, {"type": "table"}]
            ],
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        time = simulator.time_history
        config = simulator.config
        
        # Plot 1: Water height dengan area
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=simulator.height_history,
                mode='lines',
                name='Ketinggian',
                line=dict(color='#1f77b4', width=2.5),
                fill='tozeroy',
                fillcolor='rgba(31, 119, 180, 0.2)',
                hovertemplate='Waktu: %{x:.1f} menit<br>h = %{y:.2f} m<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Plot 2: Water volume
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=simulator.volume_history,
                mode='lines',
                name='Volume',
                line=dict(color='#9467bd', width=2.5),
                fill='tozeroy',
                fillcolor='rgba(148, 103, 189, 0.2)',
                hovertemplate='Waktu: %{x:.1f} menit<br>V = %{y:.2f} m³<br>= %{customdata:.0f} L<extra></extra>',
                customdata=simulator.volume_history * 1000
            ),
            row=1, col=2
        )
        
        # Plot 3: Cumulative volume
        cum_in = [0]
        cum_out = [0]
        
        for i in range(1, len(time)):
            dt_actual = (time[i] - time[i-1]) * 60
            inlet_increment = (simulator.inlet_rate_history[i-1] + simulator.inlet_rate_history[i]) / 2 * dt_actual
            outlet_increment = (simulator.outlet_rate_history[i-1] + simulator.outlet_rate_history[i]) / 2 * dt_actual
            
            cum_in.append(cum_in[-1] + inlet_increment)
            cum_out.append(cum_out[-1] + outlet_increment)
        
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=cum_in,
                mode='lines',
                name='Volume Masuk',
                line=dict(color='#2ca02c', width=2),
                hovertemplate='Waktu: %{x:.1f} menit<br>Total Masuk: %{y:.2f} m³<extra></extra>'
            ),
            row=1, col=3
        )
        
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=cum_out,
                mode='lines',
                name='Volume Keluar',
                line=dict(color='#d62728', width=2),
                hovertemplate='Waktu: %{x:.1f} menit<br>Total Keluar: %{y:.2f} m³<extra></extra>'
            ),
            row=1, col=3
        )
        
        # Plot 4: Flow rate distribution (bar chart)
        avg_in = np.mean(simulator.inlet_rate_history) if simulator.inlet_rate_history else 0
        avg_out = np.mean(simulator.outlet_rate_history) if simulator.outlet_rate_history else 0
        
        fig.add_trace(
            go.Bar(
                x=['Masuk', 'Keluar'],
                y=[avg_in, avg_out],
                marker=dict(color=['#2ca02c', '#d62728']),
                text=[f'{avg_in:.3f} m³/s', f'{avg_out:.3f} m³/s'],
                textposition='auto',
                hovertemplate='%{x}: %{y:.4f} m³/s<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Plot 5: Rate of change (dh/dt)
        dh_dt = np.gradient(simulator.height_history, time * 60)  # m/s
        
        fig.add_trace(
            go.Scatter(
                x=time,
                y=dh_dt * 1000,  # Convert to mm/s
                mode='lines',
                name='Laju Perubahan',
                line=dict(color='#ff7f0e', width=2),
                hovertemplate='Waktu: %{x:.1f} menit<br>dh/dt = %{y:.2f} mm/s<extra></extra>'
            ),
            row=2, col=2
        )
        
        # Plot 6: Summary table
        results = simulator.results or {}
        
        table_data = [
            ["Ketinggian Akhir", f"{results.get('final_height', 0):.2f} m"],
            ["Volume Akhir", f"{results.get('final_volume', 0):.2f} m³"],
            ["Ketinggian Maks", f"{results.get('max_height', 0):.2f} m"],
            ["Ketinggian Min", f"{results.get('min_height', 0):.2f} m"],
            ["Q_in Rata-rata", f"{results.get('avg_inlet_rate', 0):.4f} m³/s"],
            ["Q_out Rata-rata", f"{results.get('avg_outlet_rate', 0):.4f} m³/s"],
            ["Total Masuk", f"{results.get('total_inlet_volume', 0):.2f} m³"],
            ["Total Keluar", f"{results.get('total_outlet_volume', 0):.2f} m³"],
            ["Status", "✅ Penuh" if results.get('tank_full') else ("⚠️ Kosong" if results.get('tank_empty') else "🔄 Proses")]
        ]
        
        fig.add_trace(
            go.Table(
                header=dict(values=['<b>Metrik</b>', '<b>Nilai</b>'],
                          fill_color='lightblue',
                          align='left',
                          font=dict(size=12)),
                cells=dict(values=list(zip(*table_data)),
                         fill_color='white',
                         align='left',
                         font=dict(size=11))
            ),
            row=2, col=3
        )
        
        # Update layout
        fig.update_layout(
            height=900,
            showlegend=True,
            template="plotly_white",
            title=dict(
                text="Dashboard Status Tangki Air",
                font=dict(size=20, family="Arial, sans-serif", color="darkblue"),
                x=0.5
            )
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=2)
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=3)
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=2)
        
        fig.update_yaxes(title_text="Ketinggian (m)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=2)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=3)
        fig.update_yaxes(title_text="Laju Aliran (m³/s)", row=2, col=1)
        fig.update_yaxes(title_text="Laju Perubahan (mm/s)", row=2, col=2)
        
        return fig

# ====================
# 6. FUNGSI TAMPILAN
# ====================

def display_fill_time_results(fill_results):
    """Tampilkan hasil analisis waktu pengisian"""
    if fill_results['reached_full']:
        st.success(f"✅ Tangki mencapai penuh dalam **{fill_results['fill_time_minutes']:.1f} menit** ({fill_results['fill_time_hours']:.2f} jam)")
    else:
        st.warning(f"⚠️ Tangki belum penuh setelah {fill_results['fill_time_minutes']:.1f} menit")
        st.info(f"Ketinggian akhir: {fill_results['final_height']:.2f} m")
    
    # Grafik profil
    profile = fill_results['flow_rate_profile']
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Laju Aliran vs Ketinggian', 'Tekanan Efektif vs Ketinggian'),
        vertical_spacing=0.15
    )
    
    fig.add_trace(
        go.Scatter(x=profile['heights'], y=profile['flow_rates'],
                  mode='lines+markers', name='Laju Aliran',
                  line=dict(color='blue', width=2),
                  marker=dict(size=8),
                  hovertemplate='Ketinggian: %{x:.2f} m<br>Laju: %{y:.1f} m³/jam<extra></extra>'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=profile['heights'], y=profile['effective_pressures'],
                  mode='lines+markers', name='Tekanan Efektif',
                  line=dict(color='red', width=2, dash='dash'),
                  marker=dict(size=8),
                  hovertemplate='Ketinggian: %{x:.2f} m<br>Tekanan: %{y:.1f} kPa<extra></extra>'),
        row=2, col=1
    )
    
    fig.update_layout(height=500, showlegend=True, template="plotly_white")
    fig.update_xaxes(title_text="Ketinggian Air (m)", row=1, col=1)
    fig.update_xaxes(title_text="Ketinggian Air (m)", row=2, col=1)
    fig.update_yaxes(title_text="Laju Aliran (m³/jam)", row=1, col=1)
    fig.update_yaxes(title_text="Tekanan Efektif (kPa)", row=2, col=1)
    
    st.plotly_chart(fig, use_container_width=True)

def display_empty_time_results(empty_results):
    """Tampilkan hasil analisis waktu pengosongan"""
    if empty_results['reached_empty']:
        st.success(f"✅ Tangki kosong dalam **{empty_results['empty_time_minutes']:.1f} menit** ({empty_results['empty_time_hours']:.2f} jam)")
    else:
        st.warning(f"⚠️ Tangki belum kosong setelah {empty_results['empty_time_minutes']:.1f} menit")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Waktu Paruh", f"{empty_results['half_time_minutes']:.1f} menit" if empty_results['half_time_minutes'] else "N/A")
    
    # Grafik profil
    profile = empty_results['flow_rate_profile']
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(x=profile['heights'], y=profile['flow_rates'],
                  mode='lines+markers', name='Laju Aliran',
                  line=dict(color='red', width=2),
                  marker=dict(size=8),
                  hovertemplate='Ketinggian: %{x:.2f} m<br>Laju: %{y:.1f} m³/jam<extra></extra>'),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(x=profile['heights'], y=profile['velocities'],
                  mode='lines+markers', name='Kecepatan',
                  line=dict(color='orange', width=2),
                  marker=dict(size=8),
                  hovertemplate='Ketinggian: %{x:.2f} m<br>Kecepatan: %{y:.2f} m/s<extra></extra>'),
        secondary_y=True
    )
    
    fig.update_layout(
        title="Profil Pengosongan Tangki",
        xaxis_title="Ketinggian Air (m)",
        height=400,
        hovermode="x unified"
    )
    fig.update_yaxes(title_text="Laju Aliran (m³/jam)", secondary_y=False)
    fig.update_yaxes(title_text="Kecepatan (m/s)", secondary_y=True)
    
    st.plotly_chart(fig, use_container_width=True)

# ====================
# 7. APLIKASI STREAMLIT
# ====================

def create_sidebar():
    """Buat sidebar untuk input parameter"""
    st.sidebar.title("⚙️ Parameter Tangki Air")
    
    st.sidebar.subheader("Dimensi Tangki")
    tank_diameter = st.sidebar.slider("Diameter Tangki (m)", 0.5, 5.0, 2.0, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tangki (m)", 1.0, 10.0, 3.0, 0.1)
    initial_height = st.sidebar.slider("Ketinggian Air Awal (m)", 0.0, tank_height, 0.5, 0.1)
    
    st.sidebar.subheader("Parameter Pipa")
    inlet_diameter = st.sidebar.slider("Diameter Pipa Inlet (cm)", 2.0, 30.0, 10.0, 1.0) / 100
    outlet_diameter = st.sidebar.slider("Diameter Pipa Outlet (cm)", 2.0, 30.0, 15.0, 1.0) / 100
    pump_pressure = st.sidebar.slider("Tekanan Pompa (bar)", 0.5, 5.0, 2.0, 0.1) * 100000
    
    st.sidebar.subheader("Kebutuhan Air Asrama")
    occupants = st.sidebar.number_input("Jumlah Penghuni", 10, 500, 100, 10)
    consumption = st.sidebar.slider("Konsumsi per Orang (L/hari)", 50, 300, 150, 10)
    
    st.sidebar.subheader("Parameter Simulasi")
    sim_time = st.sidebar.slider("Waktu Simulasi (jam)", 1, 12, 6, 1) * 3600
    
    with st.sidebar.expander("Parameter Lanjutan"):
        inlet_loss = st.slider("Koef. Kerugian Inlet", 0.1, 2.0, 0.5, 0.1)
        outlet_loss = st.slider("Koef. Kerugian Outlet", 0.1, 2.0, 0.8, 0.1)
        friction = st.slider("Faktor Gesekan", 0.01, 0.05, 0.02, 0.01)
    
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

def display_results(simulator, results, scenario_name=""):
    """Tampilkan hasil simulasi"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Ketinggian Akhir", f"{results['final_height']:.2f} m")
        st.metric("Volume Akhir", f"{results['final_volume']:.2f} m³")
    
    with col2:
        if results.get('time_to_fill') is not None:
            st.metric("Waktu Pengisian", f"{results['time_to_fill']:.1f} menit")
        if results.get('time_to_empty') is not None:
            st.metric("Waktu Pengosongan", f"{results['time_to_empty']:.1f} menit")
    
    with col3:
        st.metric("Laju Masuk Rata-rata", f"{results['avg_inlet_rate']:.4f} m³/s")
        st.metric("Laju Keluar Rata-rata", f"{results['avg_outlet_rate']:.4f} m³/s")

    with col4:
        st.metric("Volume Masuk Total", f"{results['total_inlet_volume']:.2f} m³")
        st.metric("Volume Keluar Total", f"{results['total_outlet_volume']:.2f} m³")
        
        if results['tank_full']:
            st.success("✅ Tangki Penuh")
        elif results['tank_empty']:
            st.warning("⚠️ Tangki Kosong")
        else:
            st.info("ℹ️ Tangki dalam proses")

def main():
    """Aplikasi utama Streamlit"""
    st.set_page_config(
        page_title="Simulasi Tangki Air Asrama",
        page_icon="💧",
        layout="wide"
    )
    
    st.title("💧 Simulasi Sistem Tangki Air Asrama")
    st.markdown("""
    Aplikasi ini mensimulasikan sistem tangki air untuk kebutuhan asrama dengan model fisika realistis:
    - **Kecepatan aliran dibatasi** maksimum 3 m/s (standar SNI)
    - **Tekanan hidrostatik** mempengaruhi laju pengisian
    - **Hukum Torricelli** untuk aliran keluar
    - **Koefisien kerugian** akibat gesekan dan belokan pipa
    """)
    
    config = create_sidebar()
    
    st.subheader("🎮 Pilih Skenario Simulasi")
    scenario = st.radio(
        "Mode Operasi:",
        ["Pengisian Saja", "Pengosongan Saja", "Pengisian & Pengosongan Bersamaan"],
        horizontal=True
    )
    
    if scenario == "Pengisian Saja":
        inlet_active, outlet_active = True, False
        scenario_desc = "Hanya Pengisian"
    elif scenario == "Pengosongan Saja":
        inlet_active, outlet_active = False, True
        scenario_desc = "Hanya Pengosongan"
    else:
        inlet_active, outlet_active = True, True
        scenario_desc = "Pengisian & Pengosongan Bersamaan"
    
    with st.spinner("Menjalankan simulasi..."):
        simulator = WaterTankSimulator(config)
        results = simulator.run_simulation(inlet_active, outlet_active, skip_metrics=False)
    
    st.success("✅ Simulasi selesai!")
    display_results(simulator, results, scenario_desc)
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Profil Ketinggian", 
        "📊 Analisis Aliran", 
        "🕒 Waktu Pengisian/Pengosongan",
        "📋 Dashboard Status"
    ])
    
    with tab1:
        st.subheader(f"Profil Ketinggian Air - {scenario_desc}")
        fig_height = PlotlyVisualization.plot_water_height(simulator)
        st.plotly_chart(fig_height, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"""
            **📦 Informasi Tangki:**
            - Volume Total: {config.tank_volume:.2f} m³ ({config.tank_volume * 1000:.0f} Liter)
            - Ketinggian Maksimum: {config.tank_height:.2f} m
            - Ketinggian Saat Ini: {results['final_height']:.2f} m
            - Volume Saat Ini: {results['final_volume']:.2f} m³
            """)
        
        with col2:
            st.info(f"""
            **👥 Kebutuhan Air Asrama:**
            - Jumlah Penghuni: {config.building_occupants} orang
            - Konsumsi per Orang: {config.water_consumption_per_person} L/hari
            - Total Kebutuhan: {config.daily_water_demand:.2f} m³/hari
            - Kebutuhan per Jam: {config.daily_water_demand/24:.2f} m³/jam
            """)
    
    with tab2:
        st.subheader("Analisis Laju Aliran")
        fig_flow = PlotlyVisualization.plot_flow_rates(simulator)
        st.plotly_chart(fig_flow, use_container_width=True)
    
    with tab3:
        st.subheader("Analisis Waktu Pengisian dan Pengosongan")
        
        st.markdown("""
        **📊 Fenomena Fisika Realistis:**
        - ⬇️ **Laju aliran masuk menurun** saat tangki penuh (tekanan hidrostatik meningkat)
        - ⬆️ **Laju aliran keluar menurun** saat tangki kosong (hukum Torricelli)
        - 🔧 **Kecepatan dibatasi** maksimum 3 m/s untuk keamanan pipa
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("**⏱️ Waktu Pengisian (dari kosong ke penuh)**")
            if st.button("Hitung Waktu Pengisian", key="btn_fill"):
                with st.spinner("Menghitung..."):
                    fill_results = simulator.calculate_fill_time()
                    display_fill_time_results(fill_results)
        
        with col2:
            st.info("**⏱️ Waktu Pengosongan (dari penuh ke kosong)**")
            if st.button("Hitung Waktu Pengosongan", key="btn_empty"):
                with st.spinner("Menghitung..."):
                    empty_results = simulator.calculate_empty_time()
                    display_empty_time_results(empty_results)
    
    with tab4:
        st.subheader("Dashboard Status Tangki")
        fig_status = PlotlyVisualization.plot_tank_status(simulator)
        st.plotly_chart(fig_status, use_container_width=True)

if __name__ == "__main__":
    main()