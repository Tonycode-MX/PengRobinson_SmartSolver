import numpy as np
import scipy.optimize as opt
import CoolProp.CoolProp as CP
from typing import Dict, List, Any, Tuple

from .eos import (
    UNIVERSAL_GAS_CONSTANT,
    calculate_volume,
    calculate_pressure,
    calculate_pr_parameters,
    calculate_compressibility_factor
)

from utils.conversions import (
    convert_temperature_to_si,
    convert_pressure_to_si,
    convert_volume_to_si,
    convert_molar_volume_to_si,
    convert_energy_to_si,
    convert_molar_energy_to_si,
    convert_molar_entropy_to_si,
    convert_amount_to_moles
    )

"""
PR-SmartSolver Path Functions & Process Simulators.
Computes thermodynamic trajectories (Isobaric, Isothermal, Isochoric, Adiabatic-Isentropic)
for real fluids and multicomponent mixtures using the Peng-Robinson Cubic EOS.
All internal metadata and dictionary keys are strictly in English to match repository standards.
"""
def _calculate_residual_properties(
    press_val: float,
    press_unit: str,
    temp_val: float,
    temp_unit: str,
    vol_val: float,
    vol_unit: str,
    fluids: List[str],
    fractions: List[float],
    kij_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates the exact analytical residual Enthalpy (H^R), Entropy (S^R), and 
    Gibbs Free Energy (G^R) for a single component or multicomponent mixture.

    This internal helper function applies the Peng-Robinson Equation of State (EOS) 
    analytical derivations to compute the deviation of the thermodynamic properties 
    from an ideal gas behavior at the same temperature and pressure.

    Args:
        press_val (float): The numerical value of the absolute pressure.
        press_unit (str): The unit of the pressure as written in the prompt (e.g., 'Pa', 'atm', 'psi', 'bar', 'MPa').
        temp_val (float): The numerical value of the absolute temperature.
        temp_unit (str): The unit of the temperature as written in the prompt (e.g., 'C', 'F', 'K', 'R').
        vol_val (float): The numerical value of the molar volume.
        vol_unit (str): The unit of the molar volume as written in the prompt (e.g., 'm^3/mol', 'L/mol', 'cm^3/mol').
        fluids (List[str]): List of fluid names recognized by CoolProp.
        fractions (List[float]): Molar fractions of each component in the mixture.
        kij_matrix (np.ndarray): A 2D symmetric NumPy array of shape (n, n) representing 
                                 the binary interaction parameters (k_ij).

    Returns:
        Tuple[float, float, float]: A tuple containing the residual properties:
            - h_res (float): Residual Enthalpy (H^R) in Joules per mole (J/mol).
            - s_res (float): Residual Entropy (S^R) in Joules per mole-Kelvin (J/(mol*K)).
            - g_res (float): Residual Gibbs Free Energy (G^R) in Joules per mole (J/mol).

    Raises:
        ValueError: If pressure, temperature, or molar volume are less than or equal to zero after conversion to SI.
        ValueError: If the molar volume is less than or equal to the mixture co-volume (b_m), 
                    which violates physical boundaries and results in a math domain error 
                    (negative logarithm arguments in the S^R and H^R calculations).
        ValueError: If there is a dimension mismatch between fluids, fractions, and kij_matrix,
                    or if fractions are invalid (propagated from `calculate_pr_parameters`).
    """
    # Convert inputs to SI units (Pa for pressure, K for temperature, m^3/mol for molar volume)
    pressure = convert_pressure_to_si(press_val, press_unit)
    temperature = convert_temperature_to_si(temp_val, temp_unit)
    volume = convert_molar_volume_to_si(vol_val, vol_unit)
    
    if pressure <= 0 or temperature <= 0 or volume <= 0:
        raise ValueError("Pressure, temperature, and molar volume must be strictly positive after conversion to SI.")

    a_m, b_m, da_dT_m = calculate_pr_parameters(temperature, 'K', fluids, fractions, kij_matrix)
    if volume <= b_m:
        raise ValueError(
            f"Physically impossible state: Molar volume (V = {volume:.5e}) "
            f"must be strictly greater than the mixture co-volume (b_m = {b_m:.5e})."
        )

    Z = (pressure * volume) / (UNIVERSAL_GAS_CONSTANT * temperature)
    B_coeff = (b_m * pressure) / (UNIVERSAL_GAS_CONSTANT * temperature)
    if Z - B_coeff <= 0:
        raise ValueError(
            f"Physically impossible state: (Z - B) = {Z - B_coeff:.5e} must be strictly positive."
        )

    sqrt2 = np.sqrt(2.0)
    ln_term = np.log((volume + b_m * (1.0 + sqrt2)) / (volume + b_m * (1.0 - sqrt2)))

    # Enthalpy Residual (H^R) analytical expression
    h_res = (UNIVERSAL_GAS_CONSTANT * temperature * (Z - 1.0) + 
             (temperature * da_dT_m - a_m) / (2.0 * sqrt2 * b_m) * ln_term)

    # Entropy Residual (S^R) analytical expression
    s_res = (UNIVERSAL_GAS_CONSTANT * np.log(Z - B_coeff) + 
             da_dT_m / (2.0 * sqrt2 * b_m) * ln_term)

    # Gibbs Free Energy Residual (G^R = H^R - T*S^R)
    g_res = h_res - temperature * s_res

    return h_res, s_res, g_res


# Precompute 12-point Gauss-Legendre nodes & weights on [-1, 1] for fast, high-accuracy Cp^ig integration
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(12)


def _mixture_ideal_gas_cp_molar(
    temperature_K: float,
    fluids: List[str],
    fractions: List[float],
) -> float:
    """
    Computes the ideal-gas molar heat capacity Cp^ig(T) [J/(mol*K)] of a fluid mixture
    using CoolProp's ideal-gas Helmholtz correlations (Cp0molar).
    """
    cp_mix = 0.0
    for fluid, x_i in zip(fluids, fractions):
        # Cp0molar depends only on temperature; low reference pressure avoids saturation edge cases
        cp_i = float(CP.PropsSI("Cp0molar", "T", temperature_K, "P", 1.0, fluid))
        cp_mix += x_i * cp_i
    return cp_mix


def _ideal_gas_changes(
    t_start: float,
    t_end: float,
    p_start: float,
    p_end: float,
    fluids: List[str],
    fractions: List[float],
) -> Tuple[float, float, float]:
    """
    Computes exact ideal-gas property changes between (t_start, p_start) and (t_end, p_end):
        - delta_h_ig = integral_{t_start}^{t_end} Cp^ig(T) dT                     [J/mol]
        - delta_s_ig = integral_{t_start}^{t_end} (Cp^ig(T)/T) dT - R*ln(P2/P1)  [J/(mol*K)]
        - delta_u_ig = delta_h_ig - R * (t_end - t_start)                         [J/mol]
    """
    if np.isclose(t_start, t_end):
        delta_h_ig = 0.0
        delta_s_ig_t = 0.0
    else:
        half_span = 0.5 * (t_end - t_start)
        midpoint = 0.5 * (t_end + t_start)
        t_points = midpoint + half_span * _GL_NODES
        cp_values = np.array(
            [_mixture_ideal_gas_cp_molar(float(t), fluids, fractions) for t in t_points]
        )
        delta_h_ig = float(half_span * np.sum(_GL_WEIGHTS * cp_values))
        delta_s_ig_t = float(half_span * np.sum(_GL_WEIGHTS * (cp_values / t_points)))

    delta_s_ig = delta_s_ig_t - UNIVERSAL_GAS_CONSTANT * float(np.log(p_end / p_start))
    delta_u_ig = delta_h_ig - UNIVERSAL_GAS_CONSTANT * (t_end - t_start)
    return delta_h_ig, delta_s_ig, delta_u_ig


def _get_fluid_temp_bounds(fluids: List[str]) -> Tuple[float, float]:
    """Returns safe (T_min, T_max) bounds in Kelvin supported by CoolProp for all mixture fluids."""
    t_mins, t_maxs = [], []
    for fluid in fluids:
        try:
            t_mins.append(float(CP.PropsSI("Tmin", fluid)))
            t_maxs.append(float(CP.PropsSI("Tmax", fluid)))
        except ValueError:
            t_mins.append(50.0)
            t_maxs.append(3000.0)
    return max(max(t_mins), 10.0), min(min(t_maxs), 5000.0)


def simulate_isobaric_process(
    press_val: float,
    press_unit: str,
    t_start_val: float,
    t_start_unit: str,
    t_end_val: float,
    t_end_unit: str,
    fluids: List[str],
    fractions: List[float],
    kij_matrix: np.ndarray,
    points: int = 20
) -> Dict[str, Any]:
    """
    Simulates an isobaric (constant pressure) thermodynamic heating or cooling trajectory.

    This function calculates the evolution of the compressibility factor (Z), 
    molar volume (V), and the relative changes in residual enthalpy (ΔH^R),
    residual entropy (ΔS^R), and residual Gibbs free energy (ΔG^R)
    across a defined temperature range.

    Args:
        press_val (float): The numerical value of the constant absolute pressure.
        press_unit (str): The unit of the pressure as written in the prompt (e.g., 'Pa', 'atm', 'psi', 'bar', 'MPa').
        t_start_val (float): The numerical value of the initial absolute temperature.
        t_start_unit (str): The unit of the initial temperature (e.g., 'C', 'F', 'K', 'R').
        t_end_val (float): The numerical value of the final absolute temperature.
        t_end_unit (str): The unit of the final temperature (e.g., 'C', 'F', 'K', 'R').
        fluids (List[str]): List of fluid names recognized by CoolProp.
        fractions (List[float]): Molar fractions of each component in the mixture.
        kij_matrix (np.ndarray): A 2D symmetric NumPy array of shape (n, n) representing 
                                 the binary interaction parameters (k_ij).
        points (int, optional): Number of discrete temperature points to simulate 
                                along the trajectory. Defaults to 20.

    Returns:
        Dict[str, Any]: A dictionary containing the simulation trajectory arrays:
            - 'process' (str): The name of the simulated process ("Isobaric").
            - 'x_axis_name' (str): Label for the independent variable ("Temperature (K)").
            - 'x_values' (List[float]): The discrete temperature points evaluated (K).
            - 'z_factors' (List[float]): Compressibility factors (Z) at each evaluated point.
            - 'volumes_m3_mol' (List[float]): Molar volumes at each point (m^3/mol).
            - 'delta_H_J_mol' (List[float]): Change in residual enthalpy relative to initial state (J/mol).
            - 'delta_S_J_mol_K' (List[float]): Change in residual entropy relative to initial state (J/(mol*K)).
            - 'delta_G_J_mol' (List[float]): Change in residual Gibbs Free Energy relative to initial state (J/mol).

    Raises:
        ValueError: If `pressure`, `t_start`, or `t_end` are less than or equal to zero after conversion to SI.
        ValueError: Propagates EOS errors if physical boundaries are violated during 
                    the simulation (e.g., if volume attempts to drop below co-volume b_m).
    """
    # Convert inputs to SI units (Pa for pressure, K for temperature)
    pressure = convert_pressure_to_si(press_val, press_unit)
    t_start = convert_temperature_to_si(t_start_val, t_start_unit)
    t_end = convert_temperature_to_si(t_end_val, t_end_unit)

    if pressure <= 0 or t_start <= 0 or t_end <= 0:
        raise ValueError("Pressure and Temperatures must be strictly positive.")
        
    t_space = np.linspace(t_start, t_end, points)
    
    z_factors: List[float] = []
    volumes: List[float] = []
    delta_H: List[float] = []
    delta_S: List[float] = []
    delta_G: List[float] = []
    
    v_init = calculate_volume(pressure, 'Pa', t_start, 'K', fluids, fractions, kij_matrix)
    h_init, s_init, g_init = _calculate_residual_properties(pressure, 'Pa', t_start, 'K', v_init, 'm^3/mol', fluids, fractions, kij_matrix)
    
    for t in t_space:
        v = calculate_volume(pressure, 'Pa', t, 'K', fluids, fractions, kij_matrix)
        z = (pressure * v) / (UNIVERSAL_GAS_CONSTANT * t)
        h_res, s_res, g_res = _calculate_residual_properties(pressure, 'Pa', t, 'K', v, 'm^3/mol', fluids, fractions, kij_matrix)
        
        volumes.append(float(v))
        z_factors.append(float(z))
        delta_H.append(float(h_res - h_init))
        delta_S.append(float(s_res - s_init))
        delta_G.append(float(g_res - g_init))
        
    return {
        "process": "Isobaric",
        "x_axis_name": "Temperature (K)",
        "x_values": t_space.tolist(),
        "z_factors": z_factors,
        "volumes_m3_mol": volumes,
        "delta_H_J_mol": delta_H,
        "delta_S_J_mol_K": delta_S,
        "delta_G_J_mol": delta_G
    }


def simulate_isothermal_process(
    temp_val: float,
    temp_unit: str,
    p_start_val: float,
    p_start_unit: str,
    p_end_val: float,
    p_end_unit: str,
    fluids: List[str],
    fractions: List[float],
    kij_matrix: np.ndarray,
    points: int = 20
) -> Dict[str, Any]:
    """
    Simulates an isothermal (constant temperature) thermodynamic trajectory.

    This function calculates the evolution of the compressibility factor (Z), 
    molar volume (V), and the relative changes in residual enthalpy (ΔH^R),
    residual entropy (ΔS^R), and residual Gibbs free energy (ΔG^R)
    across a defined pressure range. 

    Tracking the shifts in these properties, particularly Gibbs Free Energy, is 
    valuable for evaluating phase stability and the spontaneity of processes 
    (e.g., in nanopores or separation units).

    Args:
        temp_val (float): The numerical value of the constant absolute temperature.
        temp_unit (str): The unit of the temperature as written in the prompt (e.g., 'C', 'F', 'K', 'R').
        p_start_val (float): The numerical value of the initial absolute pressure.
        p_start_unit (str): The unit of the initial pressure (e.g., 'Pa', 'atm', 'psi', 'bar', 'MPa').
        p_end_val (float): The numerical value of the final absolute pressure.
        p_end_unit (str): The unit of the final pressure (e.g., 'Pa', 'atm', 'psi', 'bar', 'MPa').
        fluids (List[str]): List of fluid names recognized by CoolProp.
        fractions (List[float]): Molar fractions of each component in the mixture.
        kij_matrix (np.ndarray): A 2D symmetric NumPy array of shape (n, n) representing 
                                 the binary interaction parameters (k_ij).
        points (int, optional): Number of discrete pressure points to simulate 
                                along the trajectory. Defaults to 20.

    Returns:
        Dict[str, Any]: A dictionary containing the simulation trajectory arrays:
            - 'process' (str): The name of the simulated process ("Isothermal").
            - 'x_axis_name' (str): Label for the independent variable ("Pressure (Pa)").
            - 'x_values' (List[float]): The discrete pressure points evaluated (Pa).
            - 'z_factors' (List[float]): Compressibility factors (Z) at each evaluated point.
            - 'volumes_m3_mol' (List[float]): Molar volumes at each point (m^3/mol).
            - 'delta_H_J_mol' (List[float]): Change in residual enthalpy relative to initial state (J/mol).
            - 'delta_S_J_mol_K' (List[float]): Change in residual entropy relative to initial state (J/(mol*K)).
            - 'delta_G_J_mol' (List[float]): Change in residual Gibbs Free Energy relative to initial state (J/mol).

    Raises:
        ValueError: If `temperature`, `p_start`, or `p_end` are less than or equal to zero after conversion to SI.
        ValueError: Propagates EOS errors if physical boundaries are violated during 
                    the simulation (e.g., if volume attempts to drop below co-volume b_m 
                    at extreme pressures).
    """
    # Convert inputs to SI units (Pa for pressure, K for temperature)
    temperature = convert_temperature_to_si(temp_val, temp_unit)
    p_start = convert_pressure_to_si(p_start_val, p_start_unit)
    p_end = convert_pressure_to_si(p_end_val, p_end_unit)

    if temperature <= 0 or p_start <= 0 or p_end <= 0:
        raise ValueError("Temperature and Pressures must be strictly positive.")
        
    p_space = np.linspace(p_start, p_end, points)
    
    z_factors: List[float] = []
    volumes: List[float] = []
    delta_H: List[float] = []
    delta_S: List[float] = []
    delta_G: List[float] = []
    
    v_init = calculate_volume(p_start, 'Pa', temperature, 'K', fluids, fractions, kij_matrix)
    h_init, s_init, g_init = _calculate_residual_properties(p_start, 'Pa', temperature, 'K', v_init, 'm^3/mol', fluids, fractions, kij_matrix)
    
    for p in p_space:
        v = calculate_volume(p, 'Pa', temperature, 'K', fluids, fractions, kij_matrix)
        z = (p * v) / (UNIVERSAL_GAS_CONSTANT * temperature)
        h_res, s_res, g_res = _calculate_residual_properties(p, 'Pa', temperature, 'K', v, 'm^3/mol', fluids, fractions, kij_matrix)
        
        volumes.append(float(v))
        z_factors.append(float(z))
        delta_H.append(float(h_res - h_init))
        delta_S.append(float(s_res - s_init))
        delta_G.append(float(g_res - g_init))
        
    return {
        "process": "Isothermal",
        "x_axis_name": "Pressure (Pa)",
        "x_values": p_space.tolist(),
        "z_factors": z_factors,
        "volumes_m3_mol": volumes,
        "delta_H_J_mol": delta_H,
        "delta_S_J_mol_K": delta_S,
        "delta_G_J_mol": delta_G
    }

def simulate_isochoric_process(
    vol_val: float,
    vol_unit: str,
    t_start_val: float,
    t_start_unit: str,
    t_end_val: float,
    t_end_unit: str,
    fluids: List[str],
    fractions: List[float],
    kij_matrix: np.ndarray,
    points: int = 20
) -> Dict[str, Any]:
    """
    Simulates an isochoric (constant molar volume) thermodynamic heating or cooling trajectory.

    This function evaluates the evolution of absolute pressure (P), compressibility 
    factor (Z), and the relative changes in residual internal energy (ΔU^R),
    residual enthalpy (ΔH^R), residual entropy (ΔS^R), residual Gibbs
    Free Energy (ΔG^R), and residual Helmholtz Free Energy (ΔA^R) across 
    a defined temperature range.

    Args:
        vol_val (float): The numerical value of the constant molar volume.
        vol_unit (str): The unit of the molar volume as written in the prompt (e.g., 'm^3/mol', 'L/mol', 'cm^3/mol').
        t_start_val (float): The numerical value of the initial absolute temperature.
        t_start_unit (str): The unit of the initial temperature (e.g., 'C', 'F', 'K', 'R').
        t_end_val (float): The numerical value of the final absolute temperature.
        t_end_unit (str): The unit of the final temperature (e.g., 'C', 'F', 'K', 'R').
        fluids (List[str]): List of fluid names recognized by CoolProp.
        fractions (List[float]): Molar fractions of each component in the mixture.
        kij_matrix (np.ndarray): A 2D symmetric NumPy array of shape (n, n) representing 
                                 the binary interaction parameters (k_ij).
        points (int, optional): Number of discrete temperature points to simulate 
                                along the trajectory. Defaults to 20.

    Returns:
        Dict[str, Any]: A dictionary containing the simulation trajectory arrays:
            - 'process' (str): The name of the simulated process ("Isochoric").
            - 'x_axis_name' (str): Label for the independent variable ("Temperature (K)").
            - 'x_values' (List[float]): The discrete temperature points evaluated (K).
            - 'z_factors' (List[float]): Compressibility factors (Z) at each evaluated point.
            - 'volumes_m3_mol' (List[float]): Constant molar volumes repeated for each point (m^3/mol).
            - 'pressures_pa' (List[float]): Calculated absolute pressures at each point (Pa).
            - 'delta_U_J_mol' (List[float]): Change in residual internal energy (J/mol).
            - 'delta_H_J_mol' (List[float]): Change in residual enthalpy (J/mol).
            - 'delta_S_J_mol_K' (List[float]): Change in residual entropy (J/(mol*K)).
            - 'delta_G_J_mol' (List[float]): Change in residual Gibbs Free Energy (J/mol).
            - 'delta_A_J_mol' (List[float]): Change in residual Helmholtz Free Energy (J/mol).

    Raises:
        ValueError: If `vol_val`, `t_start_val`, or `t_end_val` are less than or equal to zero after conversion to SI.
        ValueError: Propagates EOS errors if the constant volume is mathematically 
                    invalid (e.g., if v_m3_mol <= b_m).
    """
    # Convert inputs to SI units (m^3/mol for molar volume, K for temperature)
    v_m3_mol = convert_molar_volume_to_si(vol_val, vol_unit)
    t_start = convert_temperature_to_si(t_start_val, t_start_unit)
    t_end = convert_temperature_to_si(t_end_val, t_end_unit)

    if v_m3_mol <= 0 or t_start <= 0 or t_end <= 0:
        raise ValueError("Molar volume and Temperatures must be strictly positive.")
        
    t_space = np.linspace(t_start, t_end, points)
    
    z_factors: List[float] = []
    pressures: List[float] = []
    delta_U: List[float] = []
    delta_H: List[float] = []
    delta_S: List[float] = []
    delta_G: List[float] = []
    delta_A: List[float] = []
    
    # --- Initial State Calculations ---
    p_init = calculate_pressure(v_m3_mol, 'm^3/mol', t_start, 'K', fluids, fractions, kij_matrix)
    z_init = (p_init * v_m3_mol) / (UNIVERSAL_GAS_CONSTANT * t_start)
    h_init, s_init, g_init = _calculate_residual_properties(p_init, 'Pa', t_start, 'K', v_m3_mol, 'm^3/mol', fluids, fractions, kij_matrix)
    
    # Rigorous residual internal energy: U^R = H^R - RT(Z-1)
    u_init = h_init - UNIVERSAL_GAS_CONSTANT * t_start * (z_init - 1.0)
    # Residual Helmholtz free energy: A^R = U^R - TS^R
    a_init = u_init - t_start * s_init
    
    # --- Trajectory Calculations ---
    for t in t_space:
        p = calculate_pressure(v_m3_mol, 'm^3/mol', t, 'K', fluids, fractions, kij_matrix)
        z = (p * v_m3_mol) / (UNIVERSAL_GAS_CONSTANT * t)
        h_res, s_res, g_res = _calculate_residual_properties(p, 'Pa', t, 'K', v_m3_mol, 'm^3/mol', fluids, fractions, kij_matrix)
        
        u_res = h_res - UNIVERSAL_GAS_CONSTANT * t * (z - 1.0)
        a_res = u_res - t * s_res
        
        pressures.append(float(p))
        z_factors.append(float(z))
        
        # Calculate relative changes (Delta)
        delta_H.append(float(h_res - h_init))
        delta_S.append(float(s_res - s_init))
        delta_G.append(float(g_res - g_init))
        delta_U.append(float(u_res - u_init))
        delta_A.append(float(a_res - a_init))
        
    return {
        "process": "Isochoric",
        "x_axis_name": "Temperature (K)",
        "x_values": t_space.tolist(),
        "z_factors": z_factors,
        "volumes_m3_mol": [v_m3_mol] * points,
        "pressures_pa": pressures,
        "delta_U_J_mol": delta_U,
        "delta_H_J_mol": delta_H,
        "delta_S_J_mol_K": delta_S,
        "delta_G_J_mol": delta_G,
        "delta_A_J_mol": delta_A
    }

def simulate_adiabatic_process(
    p_start_val: float,
    p_start_unit: str,
    p_end_val: float,
    p_end_unit: str,
    t_start_val: float,
    t_start_unit: str,
    fluids: List[str],
    fractions: List[float],
    kij_matrix: np.ndarray,
    points: int = 20
) -> Dict[str, Any]:
    """
    Simulates a reversible adiabatic (isentropic) thermodynamic trajectory.

    This function calculates the temperature profile of a fluid undergoing an
    adiabatic compression or expansion where the total entropy change is zero
    (ΔS_total = ΔS^ig + ΔS^R = 0). It evaluates ideal-gas heat capacity integrals
    using CoolProp (Cp0molar) with 12-point Gauss-Legendre quadrature, combines
    them with analytical Peng-Robinson residual departures, and solves for the
    exact isentropic temperature at each pressure step using Brent's method (brentq).

    It comprehensively tracks the evolution of the compressibility factor (Z),
    molar volume (V), steady-flow work (-ΔH_total), total energy shifts
    (ΔH_total, ΔU_total, ΔS_total), and residual property shifts
    (ΔH^R, ΔS^R, ΔG^R, ΔU^R, ΔA^R).

    Args:
        p_start_val (float): The numerical value of the initial absolute pressure.
        p_start_unit (str): The unit of the initial pressure (e.g., 'Pa', 'atm', 'psi', 'bar', 'MPa').
        p_end_val (float): The numerical value of the final absolute pressure.
        p_end_unit (str): The unit of the final pressure (e.g., 'Pa', 'atm', 'psi', 'bar', 'MPa').
        t_start_val (float): The numerical value of the initial absolute temperature.
        t_start_unit (str): The unit of the initial temperature (e.g., 'C', 'F', 'K', 'R').
        fluids (List[str]): List of fluid names recognized by CoolProp.
        fractions (List[float]): Molar fractions of each component in the mixture.
        kij_matrix (np.ndarray): A 2D symmetric NumPy array representing the 
                                 binary interaction parameters (k_ij).
        points (int, optional): Number of discrete pressure points to simulate 
                                along the trajectory. Defaults to 20.

    Returns:
        Dict[str, Any]: A dictionary containing the simulation trajectory arrays:
            - 'process' (str): The name of the simulated process ("Adiabatic").
            - 'x_axis_name' (str): Label for the independent variable ("Pressure (Pa)").
            - 'x_values' (List[float]): The discrete pressure points evaluated (Pa).
            - 'z_factors' (List[float]): Compressibility factors (Z) at each evaluated point.
            - 'volumes_m3_mol' (List[float]): Molar volumes at each point (m^3/mol).
            - 'temperatures_K' (List[float]): Calculated isentropic temperatures (K).
            - 'work_produced_J_mol' (List[float]): Cumulative steady-flow work (J/mol).
            - 'delta_H_J_mol' (List[float]): Change in residual enthalpy (J/mol).
            - 'delta_S_J_mol_K' (List[float]): Change in residual entropy (should be ~0) (J/(mol*K)).
            - 'delta_G_J_mol' (List[float]): Change in residual Gibbs Free Energy (J/mol).
            - 'delta_U_J_mol' (List[float]): Change in residual internal energy (J/mol).
            - 'delta_A_J_mol' (List[float]): Change in residual Helmholtz Free Energy (J/mol).

    Raises:
        ValueError: If `p_start`, `p_end`, or `t_start` are less than or equal to zero after conversion to SI.
        ValueError: If the numerical Secant solver fails to converge on a valid 
                    isentropic temperature for any given pressure point.
    """
    # Convert inputs to SI units (Pa for pressure, K for temperature)
    p_start = convert_pressure_to_si(p_start_val, p_start_unit)
    p_end = convert_pressure_to_si(p_end_val, p_end_unit)
    t_start = convert_temperature_to_si(t_start_val, t_start_unit)

    if p_start <= 0 or p_end <= 0 or t_start <= 0:
        raise ValueError("Pressures and Initial Temperature must be strictly positive.")

    p_space = np.linspace(p_start, p_end, points)
    t_min_bound, t_max_bound = _get_fluid_temp_bounds(fluids)

    # --- Initial State Calculations ---
    v_init = calculate_volume(p_start, 'Pa', t_start, 'K', fluids, fractions, kij_matrix)
    z_init = (p_start * v_init) / (UNIVERSAL_GAS_CONSTANT * t_start)
    h_res_init, s_res_init, g_res_init = _calculate_residual_properties(
        p_start, 'Pa', t_start, 'K', v_init, 'm^3/mol', fluids, fractions, kij_matrix
    )

    u_res_init = h_res_init - UNIVERSAL_GAS_CONSTANT * t_start * (z_init - 1.0)
    a_res_init = u_res_init - t_start * s_res_init

    z_factors: List[float] = []
    volumes: List[float] = []
    temperatures: List[float] = []
    work_produced: List[float] = []

    delta_H: List[float] = []
    delta_S: List[float] = []
    delta_G: List[float] = []
    delta_U: List[float] = []
    delta_A: List[float] = []
    delta_H_total_list: List[float] = []
    delta_U_total_list: List[float] = []
    delta_S_total_list: List[float] = []

    t_prev = t_start
    p_prev = p_start

    # --- Trajectory Calculations ---
    for idx, p in enumerate(p_space):
        if idx == 0:
            t_real = t_start
        else:
            def total_entropy_objective(t_est: float) -> float:
                v_est = calculate_volume(p, 'Pa', t_est, 'K', fluids, fractions, kij_matrix)
                _, s_res_est, _ = _calculate_residual_properties(
                    p, 'Pa', t_est, 'K', v_est, 'm^3/mol', fluids, fractions, kij_matrix
                )
                _, delta_s_ig, _ = _ideal_gas_changes(
                    t_start, t_est, p_start, p, fluids, fractions
                )
                return delta_s_ig + (s_res_est - s_res_init)

            # Seed guess using local ideal-gas isentropic relation: T2 = T1 * (P2/P1)^(R/Cp)
            cp_local = _mixture_ideal_gas_cp_molar(
                min(max(t_prev, t_min_bound), t_max_bound), fluids, fractions
            )
            gamma_exp = UNIVERSAL_GAS_CONSTANT / max(cp_local, UNIVERSAL_GAS_CONSTANT * 1.1)
            t_guess = t_prev * float((p / p_prev) ** gamma_exp)
            t_guess = min(max(t_guess, t_min_bound * 1.01), t_max_bound * 0.99)

            # Expand bracket around t_guess until root is bracketed (f(t_low) <= 0 <= f(t_high))
            span = max(0.05 * t_guess, 5.0)
            t_low = max(t_min_bound, t_guess - span)
            t_high = min(t_max_bound, t_guess + span)

            f_low = total_entropy_objective(t_low)
            f_high = total_entropy_objective(t_high)

            for _ in range(25):
                if f_low <= 0.0 <= f_high:
                    break
                if f_low > 0.0:
                    t_high, f_high = t_low, f_low
                    t_low = max(t_min_bound, t_low * 0.8)
                    f_low = total_entropy_objective(t_low)
                elif f_high < 0.0:
                    t_low, f_low = t_high, f_high
                    t_high = min(t_max_bound, t_high * 1.25)
                    f_high = total_entropy_objective(t_high)

            if f_low * f_high > 0.0:
                raise ValueError(
                    f"Isentropic temperature could not be bracketed at P={p:.2e} Pa "
                    f"within [{t_min_bound:.1f} K, {t_max_bound:.1f} K]."
                )

            sol = opt.root_scalar(
                total_entropy_objective,
                bracket=[t_low, t_high],
                method="brentq",
                xtol=1e-6,
                maxiter=100,
            )

            if not sol.converged:
                raise ValueError(f"Isentropic convergence failure at pressure P={p:.2e} Pa.")

            t_real = float(sol.root)

        v_real = calculate_volume(p, 'Pa', t_real, 'K', fluids, fractions, kij_matrix)
        z_real = (p * v_real) / (UNIVERSAL_GAS_CONSTANT * t_real)
        h_res_real, s_res_real, g_res_real = _calculate_residual_properties(
            p, 'Pa', t_real, 'K', v_real, 'm^3/mol', fluids, fractions, kij_matrix
        )

        u_res_real = h_res_real - UNIVERSAL_GAS_CONSTANT * t_real * (z_real - 1.0)
        a_res_real = u_res_real - t_real * s_res_real

        delta_h_ig, delta_s_ig, delta_u_ig = _ideal_gas_changes(
            t_start, t_real, p_start, p, fluids, fractions
        )

        d_h_res = float(h_res_real - h_res_init)
        d_s_res = float(s_res_real - s_res_init)
        d_g_res = float(g_res_real - g_res_init)
        d_u_res = float(u_res_real - u_res_init)
        d_a_res = float(a_res_real - a_res_init)

        d_h_total = float(delta_h_ig + d_h_res)
        d_u_total = float(delta_u_ig + d_u_res)
        d_s_total = float(delta_s_ig + d_s_res)

        temperatures.append(t_real)
        volumes.append(float(v_real))
        z_factors.append(float(z_real))
        # Steady-flow reversible adiabatic work produced: w_s = -ΔH_total (positive for expansion, negative for compression)
        work_produced.append(float(-d_h_total))

        delta_H.append(d_h_res)
        delta_S.append(d_s_res)
        delta_G.append(d_g_res)
        delta_U.append(d_u_res)
        delta_A.append(d_a_res)
        delta_H_total_list.append(d_h_total)
        delta_U_total_list.append(d_u_total)
        delta_S_total_list.append(d_s_total)

        t_prev = t_real
        p_prev = float(p)

    return {
        "process": "Adiabatic",
        "x_axis_name": "Pressure (Pa)",
        "x_values": p_space.tolist(),
        "z_factors": z_factors,
        "volumes_m3_mol": volumes,
        "temperatures_K": temperatures,
        "work_produced_J_mol": work_produced,
        "delta_H_total_J_mol": delta_H_total_list,
        "delta_U_total_J_mol": delta_U_total_list,
        "delta_S_total_J_mol_K": delta_S_total_list,
        "delta_H_J_mol": delta_H,
        "delta_S_J_mol_K": delta_S,
        "delta_G_J_mol": delta_G,
        "delta_U_J_mol": delta_U,
        "delta_A_J_mol": delta_A,
    }