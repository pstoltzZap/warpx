#!/usr/bin/env python3
#
# --- Input file for ion stopping testing. This input script runs the same
# --- test as inputs_test_3d_ion_stopping, but via Python (PICMI).

import numpy as np

from pywarpx import picmi

constants = picmi.constants

max_steps = 10

max_ion_energy = 100.0  # eV
# Speeds of the protons (ions1, ions2) and of the mass 4 ions (ions3, ions4)
v12 = np.sqrt(2.0 * max_ion_energy * constants.q_e / constants.m_p)
v34 = np.sqrt(2.0 * max_ion_energy * constants.q_e / (4.0 * constants.m_p))

#################################
############ GRID ###############
#################################

grid = picmi.Cartesian3DGrid(
    number_of_cells=[8, 8, 8],
    lower_bound=[-1.0, -1.0, -1.0],
    upper_bound=[1.0, 1.0, 1.0],
    lower_boundary_conditions=["periodic"] * 3,
    upper_boundary_conditions=["periodic"] * 3,
    lower_boundary_conditions_particles=["periodic"] * 3,
    upper_boundary_conditions_particles=["periodic"] * 3,
)

solver = picmi.ElectromagneticSolver(grid=grid, cfl=0.7)

#################################
########### SPECIES #############
#################################

# ions1 and ions3 start at the origin, moving in different directions.
# ions2 and ions4 start at different positions, sampling the parsed backgrounds.
dist_origin = dict(x=[0.0] * 4, y=[0.0] * 4, z=[0.0] * 4, weight=[1.0] * 4)
dist_spread = dict(
    x=[-0.1, 0.1, -0.1, 0.1], y=[-0.1, -0.1, 0.1, 0.1], z=[0.0] * 4, weight=[1.0] * 4
)


def directions(v):
    return dict(
        ux=[v, 0.0, 0.0, v / 2.0],
        uy=[0.0, v, 0.0, v / 2.0],
        uz=[0.0, 0.0, -v, -v / 2.0],
    )


def along_x(v):
    return dict(ux=[v] * 4, uy=[0.0] * 4, uz=[0.0] * 4)


ions1 = picmi.Species(
    particle_type="proton",
    name="ions1",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(
        **dist_origin, **directions(v12)
    ),
)
ions2 = picmi.Species(
    particle_type="proton",
    name="ions2",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(**dist_spread, **along_x(v12)),
)
ions3 = picmi.Species(
    charge=constants.q_e,
    mass=4.0 * constants.m_p,
    name="ions3",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(
        **dist_origin, **directions(v34)
    ),
)
ions4 = picmi.Species(
    charge=constants.q_e,
    mass=4.0 * constants.m_p,
    name="ions4",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(**dist_spread, **along_x(v34)),
)
# ions5: same as ions1, but stopping with a fixed (user supplied) Coulomb logarithm
ions5 = picmi.Species(
    particle_type="proton",
    name="ions5",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(
        **dist_origin, **directions(v12)
    ),
)
# ions6: same as ions1, but stopping with the full Chandrasekhar energy relaxation rate
ions6 = picmi.Species(
    particle_type="proton",
    name="ions6",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(
        **dist_origin, **directions(v12)
    ),
)
# ions7: same as ions3, but stopping on hot background ions with the Chandrasekhar rate
ions7 = picmi.Species(
    charge=constants.q_e,
    mass=4.0 * constants.m_p,
    name="ions7",
    warpx_do_not_deposit=1,
    initial_distribution=picmi.ParticleListDistribution(
        **dist_origin, **directions(v34)
    ),
)

#################################
########## COLLISIONS ###########
#################################

eV_in_K = constants.q_e / constants.kb

stopping_on_electrons_constant = picmi.BackgroundStoppingCollisions(
    name="stopping_on_electrons_constant",
    species=ions1,
    background_type="electrons",
    background_mass=constants.m_e,
    background_density=1.0e20,
    background_temperature=1.0 * eV_in_K,
)
stopping_on_electrons_parsed = picmi.BackgroundStoppingCollisions(
    name="stopping_on_electrons_parsed",
    species=ions2,
    background_type="electrons",
    background_density="if(x>0,1.e20,1.e21)",
    background_temperature="if(y>0,1.,2.)*q_e/kb",
)
stopping_on_ions_constant = picmi.BackgroundStoppingCollisions(
    name="stopping_on_ions_constant",
    species=ions3,
    background_type="ions",
    background_mass=constants.m_p,
    background_charge_state=1.0,
    background_density=1.0e20,
    background_temperature=0.05 * eV_in_K,
)
stopping_on_ions_parsed = picmi.BackgroundStoppingCollisions(
    name="stopping_on_ions_parsed",
    species=ions4,
    background_type="ions",
    background_mass=constants.m_p,
    background_charge_state=1.0,
    background_density="if(x>0,1.e20,1.e21)",
    background_temperature="if(y>0,0.05,0.10)*q_e/kb",
)
stopping_on_electrons_fixed_log = picmi.BackgroundStoppingCollisions(
    name="stopping_on_electrons_fixed_log",
    species=ions5,
    background_type="electrons",
    background_mass=constants.m_e,
    background_density=1.0e20,
    background_temperature=1.0 * eV_in_K,
    CoulombLog=10.0,
)
stopping_on_electrons_chandrasekhar = picmi.BackgroundStoppingCollisions(
    name="stopping_on_electrons_chandrasekhar",
    species=ions6,
    background_type="electrons",
    background_mass=constants.m_e,
    background_density=1.0e20,
    background_temperature=1.0 * eV_in_K,
    use_chandrasekhar=True,
)
stopping_on_ions_chandrasekhar = picmi.BackgroundStoppingCollisions(
    name="stopping_on_ions_chandrasekhar",
    species=ions7,
    background_type="ions",
    background_mass=constants.m_p,
    background_charge_state=1.0,
    background_density=1.0e20,
    background_temperature=20.0 * eV_in_K,
    use_chandrasekhar=True,
)

#################################
######### DIAGNOSTICS ###########
#################################

field_diag = picmi.FieldDiagnostic(
    name="diag1", grid=grid, period=10, warpx_format="plotfile"
)
particle_diag = picmi.ParticleDiagnostic(
    name="diag1", period=10, warpx_format="plotfile"
)

#################################
####### SIMULATION SETUP ########
#################################

sim = picmi.Simulation(
    solver=solver,
    max_steps=max_steps,
    particle_shape=1,
    warpx_collisions=[
        stopping_on_electrons_constant,
        stopping_on_electrons_parsed,
        stopping_on_ions_constant,
        stopping_on_ions_parsed,
        stopping_on_electrons_fixed_log,
        stopping_on_electrons_chandrasekhar,
        stopping_on_ions_chandrasekhar,
    ],
)

for species in [ions1, ions2, ions3, ions4, ions5, ions6, ions7]:
    sim.add_species(species, layout=None)

sim.add_diagnostic(field_diag)
sim.add_diagnostic(particle_diag)

sim.step(max_steps)
