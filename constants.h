#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <cmath>

// Physical constants
const double RHO = 1.0;           // Density [kg/m³]
const double MU = 0.1;           // Dynamic viscosity [Pa·s]
const double NU = MU / RHO;       // Kinematic viscosity [m²/s]
const double U_INLET = 0.1;       // <<< ADD THIS: Inlet velocity [m/s]

// Domain and grid
const int NX = 16;                // Cells in x-direction
const int NY = 8;                // Cells in y-direction  
const int NZ = 8;                // Cells in z-direction
const double LX = 1.0;            // Domain length x [m]
const double LY = 0.2;            // Domain length y [m]
const double LZ = 0.2;            // Domain length z [m]
const double DX = LX / NX;        // Grid spacing x [m]
const double DY = LY / NY;        // Grid spacing y [m]
const double DZ = LZ / NZ;        // Grid spacing z [m]

// Time parameters
const double DT = 1e-2;          // Time step [s] changed from 0.001.
const double T_END = 5.0;         // End time [s]
const int MAX_TIME_STEPS = 50000; // Maximum time steps

// Solver parameters
const double PRESSURE_SOLVER_TOL = 1e-6;
const int PRESSURE_SOLVER_MAXIT = 3000;
const double MOMENTUM_SOLVER_TOL = 1e-6;
const int MOMENTUM_SOLVER_MAXIT = 100;
const double SOR_OMEGA = 1.7;     // SOR relaxation parameter

// Convergence criteria for steady-state
const bool CHECK_FOR_STEADY_STATE = true;
const double STEADY_STATE_TOL = 1e-8; // Stop when max RMS residual is below this

// Boundary conditions
const bool PERIODIC_X = false;
const bool PERIODIC_Y = false;
const bool PERIODIC_Z = false;

// Body forces
const double BODY_FORCE_X = 0.0;
const double BODY_FORCE_Y = 0.0;
const double BODY_FORCE_Z = 0.0;

// Output control
const bool PRINT_PROGRESS = true;
const int PRINT_EVERY = 50;

// Numerical schemes
enum class TimeScheme {EULER, RK2, RK4};
enum class ConvectionScheme {UPWIND, CENTRAL, QUICK};
const TimeScheme TIME_SCHEME = TimeScheme::EULER;
const ConvectionScheme CONVECTION_SCHEME = ConvectionScheme::QUICK;

// Parallelization
const bool USE_OPENMP = true;

// Add these to constants.h for output control
const int OUTPUT_INTERVAL = 100;      // Write output every N steps
const bool WRITE_VTK_OUTPUT = true;  // Enable/disable VTK output

#endif