"""Editable browser inputs for analytical validation cases."""

from dataclasses import replace

import streamlit as st

from pyfea_solver import MAX_EXPANSION_UM_PER_M_C, MAX_TEMPERATURE_C, MIN_TEMPERATURE_C, Temperature
from validation_presets import ValidationInputs, validation_defaults


def validation_inputs(name: str, materials) -> ValidationInputs:
    """Expose the material and the load or motion used by the case's equation."""
    defaults = validation_defaults(name)
    key = f"validation_input:{name}"
    material = st.selectbox("Material preset", tuple(materials), key=f"{key}:material")
    young, poisson, _, expansion = materials[material]
    if material == "Custom":
        modulus_control, poisson_control = st.columns(2)
        young = modulus_control.number_input("Young’s modulus (MPa)", min_value=0.01, max_value=1e7,
                                             value=young, format="%.2f", key=f"{key}:young")
        poisson = poisson_control.number_input("Poisson ratio", min_value=-0.95, max_value=0.49,
                                               value=poisson, step=0.01, format="%.3f", key=f"{key}:poisson")
    else:
        st.caption(f"Young’s modulus {young:,.0f} MPa · Poisson ratio {poisson:g}")
    parameters = replace(defaults, young_mpa=young, poisson=poisson)

    if defaults.temperature is not None:
        reference, specimen = st.columns(2)
        reference_c = reference.number_input("Reference (°C)", min_value=MIN_TEMPERATURE_C,
                                             max_value=MAX_TEMPERATURE_C, value=defaults.temperature.reference_c,
                                             step=1.0, key=f"{key}:reference")
        specimen_c = specimen.number_input("Specimen (°C)", min_value=MIN_TEMPERATURE_C,
                                           max_value=MAX_TEMPERATURE_C, value=defaults.temperature.specimen_c,
                                           step=1.0, key=f"{key}:specimen")
        coefficient = st.number_input("Linear expansion coefficient (µm/(m·°C))", value=expansion,
                                      min_value=-MAX_EXPANSION_UM_PER_M_C, max_value=MAX_EXPANSION_UM_PER_M_C,
                                      step=0.1, format="%.3f", key=f"{key}:expansion:{material}")
        return replace(parameters, temperature=Temperature(reference_c, specimen_c, coefficient))

    if name == "Pure shear":
        strain = st.number_input("Engineering shear strain γ (mm/mm)", min_value=-0.05, max_value=0.05,
                                 value=defaults.shear_strain, step=0.001, format="%.5f", key=f"{key}:shear")
        return replace(parameters, shear_strain=strain)

    beam = name == "Cantilever beam"
    force = st.number_input("Tip force Fz (N)" if beam else "Axial force Fx (N)",
                            min_value=-1e6 if beam or name == "Uniaxial Stress" else 0.0, max_value=1e6,
                            value=defaults.force_n, step=10.0, format="%.2f", key=f"{key}:force")
    return replace(parameters, force_n=force)
