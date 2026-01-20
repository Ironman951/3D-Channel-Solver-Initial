#ifndef FLUID_SOLVER_H
#define FLUID_SOLVER_H

#include "field3d.h"
#include "boundary_conditions.h"
#include "linear_solvers.h"
#include "vtk_writer.h"
#include <memory>
#include <chrono>

class FluidSolver {
private:
    // ==========================================
    // Fields (Staggered Grid Layout)
    // ==========================================
    // p_: Scalar field at Cell Centers (NX x NY x NZ)
    // u_: Vector field at East/West Faces (NX+1 x NY x NZ)
    // v_: Vector field at North/South Faces (NX x NY+1 x NZ)
    // w_: Vector field at Top/Bottom Faces (NX x NY x NZ+1)
    Field3D u_, v_, w_, p_;
    
    // Previous time step (for time integration)
    Field3D u_old_, v_old_, w_old_;
    
    // Intermediate velocities (Predictor step)
    Field3D u_star_, v_star_, w_star_;
    
    // Pressure Correction
    Field3D p_prime_;
    
    // Matrix Coefficients (Diagonal 'aP' for Momentum equations)
    // Used to store (Vol * Density / dt) for the explicit step
    Field3D aP_u_, aP_v_, aP_w_;
    
    // Source Terms (Convection + Diffusion + Body Forces)
    // H = Mass * u_old - Advection + Diffusion
    Field3D Hx_, Hy_, Hz_;
    
    // ==========================================
    // Solvers & Helpers
    // ==========================================
    BoundaryConditionManager bc_manager_;
    PoissonSolver pressure_solver_; // We only need an implicit solver for Pressure

    // --- 1. Add the Solvers here ---
    SORSolver momentum_solver_;

    // --- 2. Add the Missing Time Stepping Functions here ---
    void timeStepEuler();
    void timeStepRK2();
    void timeStepRK4();

    double computeStableTimeStep() const; // <--- MATCHES STUB
    void enforceCFLCondition();           // <--- MATCHES STUB
    
    VTKWriter vtk_writer_;
    
    // ==========================================
    // Simulation State & Config
    // ==========================================
    double dx_, dy_, dz_;
    double vol_;        // Cell Volume
    double area_yz_;    // Face Area X
    double area_xz_;    // Face Area Y
    double area_xy_;    // Face Area Z
    
    double time_;
    int step_;
    std::chrono::steady_clock::time_point start_time_;
    int output_interval_;

public:
    FluidSolver();
    ~FluidSolver() = default;
    
    void initialize();
    void run();
    void outputResults() const;
    
private:
    // Workflow Steps
    void applyInitialConditions();
    
    // Physics Sub-routines
    void computeMomentumCoefficients(); // Step 1: Calc Convection/Diffusion -> H terms
    void solveMomentumEquations();      // Step 2: Predict U_star = H / aP
    void solvePressureCorrection();     // Step 3: Solve Poisson (div U = 0)
    void correctVelocitiesAndPressure();// Step 4: Update U, V, W, P
    void applyBoundaryConditions();     // Enforce BCs on Staggered Grid
    
    // Diagnostics
    double computeMaxDivergence();
    void writeOutput();
    
    // Staggered Grid Helpers
    // These calculate the physics at the specific Staggered Face locations
    double computeAdvectionU(int i, int j, int k) const;
    double computeAdvectionV(int i, int j, int k) const;
    double computeAdvectionW(int i, int j, int k) const;
    
    double computeDiffusionU(int i, int j, int k) const;
    double computeDiffusionV(int i, int j, int k) const;
    double computeDiffusionW(int i, int j, int k) const;
};

#endif // FLUID_SOLVER_H