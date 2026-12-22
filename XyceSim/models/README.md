# Xyce device models

- `memristor.va`: Verilog-A memristor (Technion model family: linear ion drift,
  Simmons, TEAM, nonlinear ion drift, VTEAM), compiled into a Xyce plugin with ADMS.
  `patch.md` records the change to `ddt()` state integration on an internal node,
  which applies only to `window_type = 0`; the other windows still use the
  time-step-dependent `x = x_last + dt*dxdt` update.
- `vteam_check.cir`: one VTEAM device on a 1 V, 50 MHz sine, with the same
  parameters as `MemristorODE.VTEAMParams()`.

The VTEAM defaults inside `memristor.va` (K_ON = -8e-13, K_OFF = 8e-13,
ALPHA = 3, V_ON = -1.78, V_OFF = 0.0115) are the TEAM column of the manual,
not VTEAM values; always pass VTEAM parameters explicitly, as `vteam_check.cir` does.

## Building the plugin

`buildxyceplugin.sh` generates the C++ code but its own CMake step fails here
("CMake Error at CMakeLists.txt:2 (project)"), so compile the generated files with
the CMake project in `Jyce/plugins/`:

```bash
mkdir -p build/gen build/cm && cd build
CXX=g++ CC=gcc /usr/local/XyceNF_7.10/bin/buildxyceplugin.sh -o vteam_memristor "$PWD/../memristor.va" "$PWD/gen"
cp gen/N_DEV_ADMSMemristor.C gen/N_DEV_ADMSMemristor.h gen/vteam_memristor_bootstrap.C cm/
cp ../../../../Jyce/plugins/CMakeLists.txt cm/
CXX=g++ CC=gcc cmake -S cm -B cm/build -DXYCE_INSTALL=/usr/local/XyceNF_7.10 -DPLUGIN_NAME=vteam_memristor
cmake --build cm/build -j
/usr/local/XyceNF_7.10/bin/Xyce -plugin cm/build/libvteam_memristor.so ../vteam_check.cir
```

## Known problem (2026-12-22): the VTEAM path does not work yet

Running `vteam_check.cir` with a plugin built from the current `memristor.va`:

1. The DC operating point puts the state node at 0, not at `INIT_STATE = 0.5`.
2. Before any switching (V below V_OFF, so dx/dt = 0), V(p)/I(V1) is a constant
   8.33 ohm. The linear I-V should give 50 ohm at x = 0 and 525 ohm at x = 0.5.
3. The transient fails at t = 64 ps, when V first exceeds V_OFF = 0.02 V
   ("Transient failure ... YMEMRISTOR!M1_x_node").

So Xyce cannot be the VTEAM reference until `memristor.va` is fixed. MemristorODE's
VTEAM was checked against the paper's Eq. (3) instead (see its tests).
