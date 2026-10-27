import os
import shutil
import subprocess
from ase import Atoms
from ase.io import write, read
from ase.data import atomic_masses, chemical_symbols
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
model_root = "/capstor/store/cscs/userlab/lp133/cmalosso/mad-sol/models/"
model = model_root + "pet_sol-s-best_nostress.pt"  #"pet-mad-1.5-s_40nn_nostress.pt" #pet_sol-s-best_nostress.pt pet_sol-s-best_nostress_D3_r20.pt
ions = ['Li', 'Na', 'K', 'Rb', 'Cs', 'Fr', 'F', 'Cl', 'Br', 'I']          # ions list
ions = ['Fe']
counter = 'Cl'
water_dir = '/capstor/scratch/cscs/mfaschin/FeCl/water.pdb'      # path
box_size = 19.7                    
n_ions = 1                         
n_counter = int(sys.argv[1])
n_water = 256
temperature = 330.0                # temperature in K
dt = 0.0005                        # timestep in ps
steps_equil = 20000                # NVT equilibration steps
steps_prod = int(150/dt)               # NVT production steps
restart_every = 5000               # write restart file every N steps
dump_every = 100                   # dump frequency for production
job_name_prefix = 'ion-solHF'
for ion in ions:
    os.makedirs(os.path.join(script_dir,ion))
    for c in [counter]:
         
        # 2. Crea il file PDB dell'atomo dentro la cartella
        atoms = Atoms(c, positions=[[0.0, 0.0, 0.0]])
        write(os.path.join(script_dir,ion, f'{c}.pdb'), atoms, format='proteindatabank')
    # 1. Crea la cartella con il nome dell'ione
    
    # 2. Crea il file PDB dell'atomo dentro la cartella
    atoms = Atoms(ion, positions=[[0.0, 0.0, 0.0]])
    write(os.path.join(script_dir,ion, f'{ion}.pdb'), atoms, format='proteindatabank')
     
    if n_counter == 0: 
        packmol_input = f"""tolerance 2.0
filetype pdb
output box_{ion}.pdb
pbc {box_size} {box_size} {box_size}

structure {water_dir}
  number {n_water}
  maxit 200
  inside box 0.0 0.0 0.0 {box_size} {box_size} {box_size}
end structure

structure {ion}.pdb
  number {n_ions}
  maxit 200
  inside box 0.0 0.0 0.0 {box_size} {box_size} {box_size}
end structure
"""
    else:
        packmol_input = f"""tolerance 2.0
filetype pdb
output box_{ion}.pdb
pbc {box_size} {box_size} {box_size}

structure {water_dir}
  number {n_water}
  maxit 200
  inside box 0.0 0.0 0.0 {box_size} {box_size} {box_size}
end structure

structure {ion}.pdb
  number {n_ions}
  maxit 200
  inside box 0.0 0.0 0.0 {box_size} {box_size} {box_size}
end structure

structure {counter}.pdb
  number {n_counter}
  maxit 200
  inside box 0.0 0.0 0.0 {box_size} {box_size} {box_size}
end structure
"""
    with open(os.path.join(script_dir, ion, f'packmol_{ion}.inp'), 'w') as f:
        f.write(packmol_input)
    
    packmol_file = os.path.join(script_dir, ion, f'packmol_{ion}.inp')
    
    with open(packmol_file, 'r') as f:
        result = subprocess.run(['packmol'], stdin=f, capture_output=True, text=True, cwd=ion)
    if result.returncode == 0:
        print(f'[{ion}] PACKMOL done, box_{ion}.pdb created')
    else:
        print(f'[{ion}] PACKMOL ERROR:')
        print(result.stdout)
        print(result.stderr)
        continue 


      
    box_pdb = os.path.join(script_dir, ion, f'box_{ion}.pdb')
    atoms = read(box_pdb, format='proteindatabank')
    atoms.set_cell([box_size, box_size, box_size])
    write(os.path.join(script_dir, ion, 'lammps.data'), atoms, specorder=chemical_symbols[1:103],
          format='lammps-data', masses=True) 

    element_list = ' '.join(chemical_symbols[1:103])
    lammps_input = f"""units metal  # Angstroms, eV, picoseconds
boundary p p p
atom_style atomic/kk
read_data lammps.data
#read_restart restart.*.meta
run_style verlet/kk

# loads pet-mad model
pair_style metatomic/kk &
    {model} &
    device cuda &
#Lammps 
pair_coeff * * {' '.join(str(i) for i in range(1, 103))}

neigh_modify one 50000 page 500000
neighbor 2.0 bin

variable dt equal {dt}
timestep ${{dt}}

thermo 100
thermo_style custom step temp pe etotal press vol

#MINIMIZATION 
min_style cg/kk
minimize 1.0e-6 1.0e-8 5000 10000
write_data lammps_min.data

velocity all create {temperature} 87287 mom yes rot yes

# NVT EQUILIBRATION 
fix 1 all temp/csvr {temperature} {temperature} 0.05 6547
fix 2 all nve
restart {restart_every} restart.equil.*
run {steps_equil}
unfix 1
unfix 2

# NpT PRODUCTION 
dump dump_positions all custom {dump_every} positions.lammpstrj id mass type element xu yu zu vx vy vz
dump_modify dump_positions element {element_list} sort id
dump_modify dump_positions append yes

fix 4 all npt temp {temperature} {temperature} 0.05 iso 1.0 1.0 0.5
restart {restart_every} restart.prod.*
run {steps_prod}

write_data lammps_prod_{ion}.data
write_restart restart.prod.final
"""
    with open(os.path.join(script_dir, ion, f'lammps.in'), 'w') as f:
        f.write(lammps_input)

    # 8. Generate SLURM submission script
    slurm_script = f"""#!/bin/bash
#SBATCH --job-name={ion}-{job_name_prefix}
#SBATCH --account=lp133
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Processors per task:
#SBATCH --cpus-per-task=5
# Number of GPUs
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --uenv=pytorch/v2.9.1:v1:/user-environment
#SBATCH --view=default

set -euo pipefail

source "/capstor/store/cscs/userlab/lp133/cmalosso/lammps_D3/lammpsenv/bin/activate"

export OMP_NUM_THREADS=1
export MPICH_GPU_SUPPORT_ENABLED=1
export LMP="/capstor/store/cscs/userlab/lp133/cmalosso/lammps_D3/lammps/build/lmp"

export OMP_PROC_BIND=spread
export OMP_PLACES=threads
srun -u   --cpu-bind=socket $LMP   -in lammps.in >> lammps.out -sf kk -pk kokkos neigh half comm host newton on   -k on g 1
"""
    with open(os.path.join(script_dir, ion, f'run.sh'), 'w') as f:
        f.write(slurm_script)
      
