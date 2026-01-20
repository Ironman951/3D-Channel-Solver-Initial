#include "fluid_solver.h"
#include "constants.h"
#include "vtk_writer.h"
#include "linear_solvers.h"
#include "boundary_conditions.h" 
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// =========================================================================
// CONSTRUCTOR
// =========================================================================

FluidSolver::FluidSolver() 
    // Initialize Fields with Staggered Dimensions
    : u_(NX + 1, NY, NZ), v_(NX, NY + 1, NZ), w_(NX, NY, NZ + 1), p_(NX, NY, NZ),
      u_old_(NX + 1, NY, NZ), v_old_(NX, NY + 1, NZ), w_old_(NX, NY, NZ + 1),
      u_star_(NX + 1, NY, NZ), v_star_(NX, NY + 1, NZ), w_star_(NX, NY, NZ + 1),
      p_prime_(NX, NY, NZ),
      
      // Coefficients correspond to momentum locations
      aP_u_(NX + 1, NY, NZ), aP_v_(NX, NY + 1, NZ), aP_w_(NX, NY, NZ + 1),
      Hx_(NX + 1, NY, NZ), Hy_(NX, NY + 1, NZ), Hz_(NX, NY, NZ + 1),
      
      // Geometry
      dx_(DX), dy_(DY), dz_(DZ),
      vol_(DX * DY * DZ), 
      area_yz_(DY * DZ), area_xz_(DX * DZ), area_xy_(DX * DY),
      
      // State
      time_(0.0), step_(0),
      momentum_solver_(SOR_OMEGA), pressure_solver_(SOR_OMEGA),
      vtk_writer_("flow", "vtk_output", false),
      output_interval_(OUTPUT_INTERVAL) {
}

void FluidSolver::initialize() {
    start_time_ = std::chrono::steady_clock::now();
    
    applyInitialConditions();
    
    std::cout << "Fluid Solver Initialized (Staggered Grid)" << std::endl;
    std::cout << "Grid: " << NX << "x" << NY << "x" << NZ << " Pressure Cells" << std::endl;
    std::cout << "U-Grid: " << u_.nx() << "x" << u_.ny() << "x" << u_.nz() << std::endl;
    std::cout << "Reynolds Number: " << (RHO * U_INLET * LY / MU) << std::endl;
    std::cout << "CFL Number: " << (U_INLET * DT / DX) << std::endl;
    
    if (WRITE_VTK_OUTPUT) {
        writeOutput();
    }
}

void FluidSolver::applyInitialConditions() {
    // Start with zero velocity everywhere
    u_.setTo(0.0);
    v_.setTo(0.0);
    w_.setTo(0.0);
    p_.setTo(0.0);
    
    // CRITICAL: Initialize inlet velocity PROPERLY
    // For staggered grid, U faces are at i=0,1,2,...,NX
    // Face i=0 is the INLET boundary
    
    // Set inlet to desired velocity
    for (int j = 0; j < NY; ++j) {
        for (int k = 0; k < NZ; ++k) {
            u_(0, j, k) = U_INLET;  // Inlet face
        }
    }
    
    // Apply all boundary conditions
    applyBoundaryConditions();
    
    // Copy to old fields
    u_old_ = u_;
    v_old_ = v_;
    w_old_ = w_;
    
    // Initialize star fields
    u_star_ = u_;
    v_star_ = v_;
    w_star_ = w_;
    
    std::cout << "Initial conditions applied. Max U: " << u_.maxAbs() << std::endl;
}

// =========================================================================
// MAIN RUN LOOP
// =========================================================================

void FluidSolver::run() {
    std::cout << "Starting simulation..." << std::endl;

    while (time_ < T_END && step_ < MAX_TIME_STEPS) {
        step_++;
        
        // 1. Backup Old Fields
        u_old_ = u_;
        v_old_ = v_;
        w_old_ = w_;
        
        // 2. Perform Time Step
        timeStepEuler();
        
        // 3. Update Time
        time_ += DT;
        
        // 4. Output
        if (WRITE_VTK_OUTPUT && (step_ % output_interval_ == 0)) {
            writeOutput();
        }
        
        // 5. Progress Logging
        if (PRINT_PROGRESS && (step_ % PRINT_EVERY == 0)) {
            double max_div = computeMaxDivergence();
            double max_u = u_.maxAbs();
            std::cout << "Step " << step_ << " Time " << time_ 
                      << " MaxU: " << max_u << " MaxDiv: " << max_div << std::endl;
            
            if (max_div > 10.0) {
                std::cout << "Divergence explosion detected. Stopping." << std::endl;
                break;
            }
        }
    }
    
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = end - start_time_;
    std::cout << "Simulation finished in " << elapsed.count() << "s" << std::endl;
    
    if (WRITE_VTK_OUTPUT) writeOutput();
}

void FluidSolver::timeStepEuler() {
    // CRITICAL FIX: Apply BCs FIRST, before any calculations
    // This ensures advection/diffusion use correct boundary values
    applyBoundaryConditions();
    
    // 1. Calculate Forces (Convection, Diffusion)
    computeMomentumCoefficients();
    
    // 2. Predict Velocity (u_star) using Momentum Eq + Old Pressure
    solveMomentumEquations();
    
    // Apply BCs to u_star before computing divergence
    bc_manager_.applyVelocityBC(u_star_, v_star_, w_star_);
    
    // 3. Solve Poisson Equation for Pressure Correction (p_prime)
    solvePressureCorrection();
    
    // 4. Correct Velocity and Update Pressure
    correctVelocitiesAndPressure();
    
    // 5. Enforce Boundary Conditions on final velocity
    applyBoundaryConditions();
}


// =========================================================================
// PHYSICS CALCULATIONS
// =========================================================================

void FluidSolver::computeMomentumCoefficients() {
    double inertia = RHO * vol_ / DT;
    
    // -------------------------------------------------------------------------
    // X-MOMENTUM (U) - Loop internal faces (1 to NX-1)
    // -------------------------------------------------------------------------
    #pragma omp parallel for
    for (int i = 1; i < u_.nx() - 1; ++i) {
        for (int j = 0; j < u_.ny(); ++j) {
            for (int k = 0; k < u_.nz(); ++k) {
                
                auto get_ghost = [&](int face, double val) {
                    const auto& bc = bc_manager_.getUBC(face);
                    if (bc.type == BCType::NEUMANN) return val;
                    if (bc.type == BCType::DIRICHLET) return 2.0*bc.value - val;
                    return -val; // NO_SLIP
                };

                // Diffusion X (Normal)
                double d2u_dx2 = (u_(i+1,j,k) - 2*u_(i,j,k) + u_(i-1,j,k)) / (dx_*dx_);
                
                // Diffusion Y (Tangential)
                double u_north = (j < NY-1) ? u_(i,j+1,k) : get_ghost(3, u_(i,j,k));
                double u_south = (j > 0)    ? u_(i,j-1,k) : get_ghost(2, u_(i,j,k));
                double d2u_dy2 = (u_north - 2*u_(i,j,k) + u_south) / (dy_*dy_);
                
                // Diffusion Z (Tangential)
                double u_top = (k < NZ-1) ? u_(i,j,k+1) : get_ghost(5, u_(i,j,k));
                double u_bot = (k > 0)    ? u_(i,j,k-1) : get_ghost(4, u_(i,j,k));
                double d2u_dz2 = (u_top - 2*u_(i,j,k) + u_bot) / (dz_*dz_);
                
                double diff = MU * vol_ * (d2u_dx2 + d2u_dy2 + d2u_dz2);
                
                // --- Advection ---
                double adv = computeAdvectionU(i, j, k);

                // --- Source Assembly ---
                aP_u_(i,j,k) = inertia;
                Hx_(i,j,k) = (inertia * u_old_(i,j,k)) - adv + diff;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Y-MOMENTUM (V) - Loop internal faces (1 to NY-1)
    // -------------------------------------------------------------------------
    #pragma omp parallel for
    for (int i = 0; i < v_.nx(); ++i) {
        for (int j = 1; j < v_.ny() - 1; ++j) {
            for (int k = 0; k < v_.nz(); ++k) {
                
                auto get_ghost = [&](int face, double val) {
                    const auto& bc = bc_manager_.getVBC(face);
                    if (bc.type == BCType::NEUMANN) return val;
                    if (bc.type == BCType::DIRICHLET) return 2.0*bc.value - val;
                    return -val;
                };

                // Diffusion X (Tangential)
                double v_east = (i < NX-1) ? v_(i+1,j,k) : get_ghost(1, v_(i,j,k));
                double v_west = (i > 0)    ? v_(i-1,j,k) : get_ghost(0, v_(i,j,k));
                double d2v_dx2 = (v_east - 2*v_(i,j,k) + v_west) / (dx_*dx_);
                
                // Diffusion Y (Normal)
                double d2v_dy2 = (v_(i,j+1,k) - 2*v_(i,j,k) + v_(i,j-1,k)) / (dy_*dy_);
                
                // Diffusion Z (Tangential)
                double v_top = (k < NZ-1) ? v_(i,j,k+1) : get_ghost(5, v_(i,j,k));
                double v_bot = (k > 0)    ? v_(i,j,k-1) : get_ghost(4, v_(i,j,k));
                double d2v_dz2 = (v_top - 2*v_(i,j,k) + v_bot) / (dz_*dz_);
                
                double diff = MU * vol_ * (d2v_dx2 + d2v_dy2 + d2v_dz2);
                double adv = computeAdvectionV(i, j, k);

                aP_v_(i,j,k) = inertia;
                Hy_(i,j,k) = (inertia * v_old_(i,j,k)) - adv + diff;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Z-MOMENTUM (W) - Loop internal faces (1 to NZ-1)
    // -------------------------------------------------------------------------
    #pragma omp parallel for
    for (int i = 0; i < w_.nx(); ++i) {
        for (int j = 0; j < w_.ny(); ++j) {
            for (int k = 1; k < w_.nz() - 1; ++k) {
                
                auto get_ghost = [&](int face, double val) {
                    const auto& bc = bc_manager_.getWBC(face);
                    if (bc.type == BCType::NEUMANN) return val;
                    if (bc.type == BCType::DIRICHLET) return 2.0*bc.value - val;
                    return -val;
                };

                // Diffusion X (Tangential)
                double w_east = (i < NX-1) ? w_(i+1,j,k) : get_ghost(1, w_(i,j,k));
                double w_west = (i > 0)    ? w_(i-1,j,k) : get_ghost(0, w_(i,j,k));
                double d2w_dx2 = (w_east - 2*w_(i,j,k) + w_west) / (dx_*dx_);
                
                // Diffusion Y (Tangential)
                double w_north = (j < NY-1) ? w_(i,j+1,k) : get_ghost(3, w_(i,j,k));
                double w_south = (j > 0)    ? w_(i,j-1,k) : get_ghost(2, w_(i,j,k));
                double d2w_dy2 = (w_north - 2*w_(i,j,k) + w_south) / (dy_*dy_);
                
                // Diffusion Z (Normal)
                double d2w_dz2 = (w_(i,j,k+1) - 2*w_(i,j,k) + w_(i,j,k-1)) / (dz_*dz_);
                
                double diff = MU * vol_ * (d2w_dx2 + d2w_dy2 + d2w_dz2);
                double adv = computeAdvectionW(i, j, k);

                aP_w_(i,j,k) = inertia;
                Hz_(i,j,k) = (inertia * w_old_(i,j,k)) - adv + diff;
            }
        }
    }
}

void FluidSolver::solveMomentumEquations() {
    // =========================================================================
    // CRITICAL FIX: Don't use old pressure gradient!
    // In SIMPLE algorithm, we predict u* WITHOUT any pressure gradient
    // The pressure correction step will add the gradient back
    // =========================================================================
    
    // U-Momentum (internal faces only: i = 1 to NX-1)
    #pragma omp parallel for
    for (int i = 1; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                // Simple explicit update: u* = H / aP
                // NO pressure gradient here!
                if (std::abs(aP_u_(i,j,k)) > 1e-14) {
                    u_star_(i,j,k) = Hx_(i,j,k) / aP_u_(i,j,k);
                } else {
                    u_star_(i,j,k) = 0.0;
                }
            }
        }
    }

    // V-Momentum (internal faces: j = 1 to NY-1)
    #pragma omp parallel for
    for (int i = 0; i < NX; ++i) {
        for (int j = 1; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                if (std::abs(aP_v_(i,j,k)) > 1e-14) {
                    v_star_(i,j,k) = Hy_(i,j,k) / aP_v_(i,j,k);
                } else {
                    v_star_(i,j,k) = 0.0;
                }
            }
        }
    }

    // W-Momentum (internal faces: k = 1 to NZ-1)
    #pragma omp parallel for
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 1; k < NZ; ++k) {
                if (std::abs(aP_w_(i,j,k)) > 1e-14) {
                    w_star_(i,j,k) = Hz_(i,j,k) / aP_w_(i,j,k);
                } else {
                    w_star_(i,j,k) = 0.0;
                }
            }
        }
    }
    
    // Apply BCs to u_star IMMEDIATELY
    bc_manager_.applyVelocityBC(u_star_, v_star_, w_star_);
}

void FluidSolver::solvePressureCorrection() {
    Field3D rhs(NX, NY, NZ);
    
    // Compute Divergence of u_star
    double max_div = 0.0;
    double sum_div = 0.0;
    
    #pragma omp parallel for reduction(max:max_div) reduction(+:sum_div)
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                double div = (u_star_(i+1,j,k) - u_star_(i,j,k)) / dx_ +
                             (v_star_(i,j+1,k) - v_star_(i,j,k)) / dy_ +
                             (w_star_(i,j,k+1) - w_star_(i,j,k)) / dz_;
                
                rhs(i,j,k) = -RHO * div / DT;
                
                max_div = std::max(max_div, std::abs(div));
                sum_div += div;
            }
        }
    }
    
    // Compute RHS statistics
    double rhs_max = 0.0;
    double rhs_sum = 0.0;
    
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                rhs_max = std::max(rhs_max, std::abs(rhs(i,j,k)));
                rhs_sum += rhs(i,j,k);
            }
        }
    }
    
    if (step_ % PRINT_EVERY == 0) {
        std::cout << "  Divergence: max=" << max_div << " sum=" << sum_div << std::endl;
        std::cout << "  RHS: max=" << rhs_max << " sum=" << rhs_sum << std::endl;
    }
    
    // Check for catastrophic failure
    if (max_div > 1e3) {
        std::cout << "ERROR: Divergence explosion! max_div=" << max_div << std::endl;
        std::cout << "  Max u_star=" << u_star_.maxAbs() << std::endl;
        std::cout << "  Max v_star=" << v_star_.maxAbs() << std::endl;
        std::cout << "  Max w_star=" << w_star_.maxAbs() << std::endl;
        
        // Emergency brake - set everything to zero
        u_star_ = u_old_;
        v_star_ = v_old_;
        w_star_ = w_old_;
        p_prime_.setTo(0.0);
        return;
    }
    
    // Normalize RHS
    double correction = rhs_sum / (NX * NY * NZ);
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                rhs(i,j,k) -= correction;
            }
        }
    }
    
    // Solve
    p_prime_.setTo(0.0);
    bool converged = pressure_solver_.solve(p_prime_, rhs, dx_, dy_, dz_, 
                                            bc_manager_, PRESSURE_SOLVER_TOL, 
                                            PRESSURE_SOLVER_MAXIT);
    
    if (!converged && step_ % PRINT_EVERY == 0) {
        std::cout << "  WARNING: Pressure solver did not converge" << std::endl;
    }
    
    // Remove arbitrary constant
    double p_ref = p_prime_(NX/2, NY/2, NZ/2);
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                p_prime_(i,j,k) -= p_ref;
            }
        }
    }
}

void FluidSolver::correctVelocitiesAndPressure() {
    // =========================================================================
    // CRITICAL FIX: Proper velocity correction with under-relaxation
    // =========================================================================
    
    // 1. Update pressure with under-relaxation
    double alpha_p = 0.3;  // Pressure under-relaxation (0.3 = conservative)
    
    #pragma omp parallel for
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                p_(i,j,k) += alpha_p * p_prime_(i,j,k);
            }
        }
    }
    
    // 2. Correct velocities using pressure correction gradient
    // Formula: u_new = u_star - (dt/rho) * (vol/aP) * grad(p_prime)
    
    // For staggered grid, the correction coefficient at each face is:
    // coeff = (dt * vol) / (rho * aP)
    
    #pragma omp parallel for
    for (int i = 1; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                // Gradient of p_prime at U-face
                double grad_p_prime = (p_prime_(i,j,k) - p_prime_(i-1,j,k)) / dx_;
                
                // Correction coefficient
                double coeff = (std::abs(aP_u_(i,j,k)) > 1e-14) 
                             ? (vol_ / aP_u_(i,j,k)) 
                             : 0.0;
                
                // Apply correction with under-relaxation
                double du = -coeff * grad_p_prime;
                u_(i,j,k) = u_star_(i,j,k) + 0.7 * du;  // 0.7 = velocity under-relaxation
            }
        }
    }

    #pragma omp parallel for
    for (int i = 0; i < NX; ++i) {
        for (int j = 1; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                double grad_p_prime = (p_prime_(i,j,k) - p_prime_(i,j-1,k)) / dy_;
                double coeff = (std::abs(aP_v_(i,j,k)) > 1e-14) 
                             ? (vol_ / aP_v_(i,j,k)) 
                             : 0.0;
                double dv = -coeff * grad_p_prime;
                v_(i,j,k) = v_star_(i,j,k) + 0.7 * dv;
            }
        }
    }

    #pragma omp parallel for
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 1; k < NZ; ++k) {
                double grad_p_prime = (p_prime_(i,j,k) - p_prime_(i,j,k-1)) / dz_;
                double coeff = (std::abs(aP_w_(i,j,k)) > 1e-14) 
                             ? (vol_ / aP_w_(i,j,k)) 
                             : 0.0;
                double dw = -coeff * grad_p_prime;
                w_(i,j,k) = w_star_(i,j,k) + 0.7 * dw;
            }
        }
    }
}

void FluidSolver::applyBoundaryConditions() {
    bc_manager_.applyVelocityBC(u_, v_, w_);
    bc_manager_.applyPressureBC(p_);
    
    // SANITY CHECK: Verify inlet BC is actually applied
    if (step_ == 0) {
        std::cout << "  BC Check: u(0,NY/2,NZ/2) = " << u_(0, NY/2, NZ/2) 
                  << " (should be " << U_INLET << ")" << std::endl;
        std::cout << "  BC Check: u(NX,NY/2,NZ/2) = " << u_(NX, NY/2, NZ/2) 
                  << " (outlet)" << std::endl;
    }
}

// =========================================================================
// ADVECTION HELPERS - UPWIND SCHEME (STABLE)
// Replace the three computeAdvection functions in fluid_solver.cpp
// =========================================================================

double FluidSolver::computeAdvectionU(int i, int j, int k) const {
    // U-Advection at Face(i,j,k)
    // Terms: u*du/dx + v*du/dy + w*du/dz
    // Using FIRST-ORDER UPWIND for stability
    
    double u_c = u_(i,j,k);  // Central value
    
    // ===========================================
    // 1. TERM: u * du/dx
    // ===========================================
    double dudx;
    if (u_c > 0) {
        // Flow is LEFT-TO-RIGHT → Use backward difference
        // du/dx ≈ (u[i] - u[i-1]) / dx
        dudx = (u_(i,j,k) - u_(i-1,j,k)) / dx_;
    } else {
        // Flow is RIGHT-TO-LEFT → Use forward difference
        // du/dx ≈ (u[i+1] - u[i]) / dx
        dudx = (u_(i+1,j,k) - u_(i,j,k)) / dx_;
    }
    double termX = u_c * dudx * vol_;
    
    // ===========================================
    // 2. TERM: v * du/dy
    // ===========================================
    // Interpolate V to U-face location
    double v_avg = 0.25 * (v_(i,j,k) + v_(i-1,j,k) + v_(i,j+1,k) + v_(i-1,j+1,k));
    
    // Get boundary ghosts for U in Y-direction
    const auto& bc_y_min = bc_manager_.getUBC(2);
    const auto& bc_y_max = bc_manager_.getUBC(3);

    double u_north, u_south;
    
    if (j < NY-1) {
        u_north = u_(i,j+1,k);
    } else {
        if (bc_y_max.type == BCType::NEUMANN) u_north = u_(i,j,k);
        else if (bc_y_max.type == BCType::DIRICHLET) u_north = 2.0*bc_y_max.value - u_(i,j,k);
        else u_north = -u_(i,j,k);
    }

    if (j > 0) {
        u_south = u_(i,j-1,k);
    } else {
        if (bc_y_min.type == BCType::NEUMANN) u_south = u_(i,j,k);
        else if (bc_y_min.type == BCType::DIRICHLET) u_south = 2.0*bc_y_min.value - u_(i,j,k);
        else u_south = -u_(i,j,k);
    }

    // Upwind based on V direction
    double dudy;
    if (v_avg > 0) {
        // Flow is SOUTH-TO-NORTH → Use backward difference
        dudy = (u_(i,j,k) - u_south) / dy_;
    } else {
        // Flow is NORTH-TO-SOUTH → Use forward difference
        dudy = (u_north - u_(i,j,k)) / dy_;
    }
    double termY = v_avg * dudy * vol_;
    
    // ===========================================
    // 3. TERM: w * du/dz
    // ===========================================
    double w_avg = 0.25 * (w_(i,j,k) + w_(i-1,j,k) + w_(i,j,k+1) + w_(i-1,j,k+1));
    
    // Get boundary ghosts for U in Z-direction
    const auto& bc_z_min = bc_manager_.getUBC(4);
    const auto& bc_z_max = bc_manager_.getUBC(5);

    double u_top, u_bot;

    if (k < NZ-1) {
        u_top = u_(i,j,k+1);
    } else {
        if (bc_z_max.type == BCType::NEUMANN) u_top = u_(i,j,k);
        else if (bc_z_max.type == BCType::DIRICHLET) u_top = 2.0*bc_z_max.value - u_(i,j,k);
        else u_top = -u_(i,j,k);
    }

    if (k > 0) {
        u_bot = u_(i,j,k-1);
    } else {
        if (bc_z_min.type == BCType::NEUMANN) u_bot = u_(i,j,k);
        else if (bc_z_min.type == BCType::DIRICHLET) u_bot = 2.0*bc_z_min.value - u_(i,j,k);
        else u_bot = -u_(i,j,k);
    }

    // Upwind based on W direction
    double dudz;
    if (w_avg > 0) {
        // Flow is BACK-TO-FRONT → Use backward difference
        dudz = (u_(i,j,k) - u_bot) / dz_;
    } else {
        // Flow is FRONT-TO-BACK → Use forward difference
        dudz = (u_top - u_(i,j,k)) / dz_;
    }
    double termZ = w_avg * dudz * vol_;
    
    return termX + termY + termZ;
}

double FluidSolver::computeAdvectionV(int i, int j, int k) const {
    // V-Advection at Face(i,j,k)
    double v_c = v_(i,j,k);
    
    // ===========================================
    // 1. TERM: u * dv/dx
    // ===========================================
    double u_avg = 0.25 * (u_(i,j,k) + u_(i,j-1,k) + u_(i+1,j,k) + u_(i+1,j-1,k));
    
    // Get boundary ghosts for V in X-direction
    const auto& bc_x_min = bc_manager_.getVBC(0);
    const auto& bc_x_max = bc_manager_.getVBC(1);

    double v_east, v_west;

    if (i < NX-1) {
        v_east = v_(i+1,j,k);
    } else {
        if (bc_x_max.type == BCType::NEUMANN) v_east = v_(i,j,k);
        else if (bc_x_max.type == BCType::DIRICHLET) v_east = 2.0*bc_x_max.value - v_(i,j,k);
        else v_east = -v_(i,j,k);
    }

    if (i > 0) {
        v_west = v_(i-1,j,k);
    } else {
        if (bc_x_min.type == BCType::NEUMANN) v_west = v_(i,j,k);
        else if (bc_x_min.type == BCType::DIRICHLET) v_west = 2.0*bc_x_min.value - v_(i,j,k);
        else v_west = -v_(i,j,k);
    }

    // Upwind based on U direction
    double dvdx;
    if (u_avg > 0) {
        dvdx = (v_(i,j,k) - v_west) / dx_;
    } else {
        dvdx = (v_east - v_(i,j,k)) / dx_;
    }
    double termX = u_avg * dvdx * vol_;
    
    // ===========================================
    // 2. TERM: v * dv/dy
    // ===========================================
    double dvdy;
    if (v_c > 0) {
        // Backward difference
        dvdy = (v_(i,j,k) - v_(i,j-1,k)) / dy_;
    } else {
        // Forward difference
        dvdy = (v_(i,j+1,k) - v_(i,j,k)) / dy_;
    }
    double termY = v_c * dvdy * vol_;
    
    // ===========================================
    // 3. TERM: w * dv/dz
    // ===========================================
    double w_avg = 0.25 * (w_(i,j,k) + w_(i,j-1,k) + w_(i,j,k+1) + w_(i,j-1,k+1));
    
    // Get boundary ghosts for V in Z-direction
    const auto& bc_z_min = bc_manager_.getVBC(4);
    const auto& bc_z_max = bc_manager_.getVBC(5);

    double v_top, v_bot;

    if (k < NZ-1) {
        v_top = v_(i,j,k+1);
    } else {
        if (bc_z_max.type == BCType::NEUMANN) v_top = v_(i,j,k);
        else if (bc_z_max.type == BCType::DIRICHLET) v_top = 2.0*bc_z_max.value - v_(i,j,k);
        else v_top = -v_(i,j,k);
    }

    if (k > 0) {
        v_bot = v_(i,j,k-1);
    } else {
        if (bc_z_min.type == BCType::NEUMANN) v_bot = v_(i,j,k);
        else if (bc_z_min.type == BCType::DIRICHLET) v_bot = 2.0*bc_z_min.value - v_(i,j,k);
        else v_bot = -v_(i,j,k);
    }

    // Upwind based on W direction
    double dvdz;
    if (w_avg > 0) {
        dvdz = (v_(i,j,k) - v_bot) / dz_;
    } else {
        dvdz = (v_top - v_(i,j,k)) / dz_;
    }
    double termZ = w_avg * dvdz * vol_;
    
    return termX + termY + termZ;
}

double FluidSolver::computeAdvectionW(int i, int j, int k) const {
    // W-Advection at Face(i,j,k)
    double w_c = w_(i,j,k);
    
    // ===========================================
    // 1. TERM: u * dw/dx
    // ===========================================
    double u_avg = 0.25 * (u_(i,j,k) + u_(i,j,k-1) + u_(i+1,j,k) + u_(i+1,j,k-1));
    
    // Get boundary ghosts for W in X-direction
    const auto& bc_x_min = bc_manager_.getWBC(0);
    const auto& bc_x_max = bc_manager_.getWBC(1);

    double w_east, w_west;

    if (i < NX-1) {
        w_east = w_(i+1,j,k);
    } else {
        if (bc_x_max.type == BCType::NEUMANN) w_east = w_(i,j,k);
        else if (bc_x_max.type == BCType::DIRICHLET) w_east = 2.0*bc_x_max.value - w_(i,j,k);
        else w_east = -w_(i,j,k);
    }

    if (i > 0) {
        w_west = w_(i-1,j,k);
    } else {
        if (bc_x_min.type == BCType::NEUMANN) w_west = w_(i,j,k);
        else if (bc_x_min.type == BCType::DIRICHLET) w_west = 2.0*bc_x_min.value - w_(i,j,k);
        else w_west = -w_(i,j,k);
    }

    // Upwind based on U direction
    double dwdx;
    if (u_avg > 0) {
        dwdx = (w_(i,j,k) - w_west) / dx_;
    } else {
        dwdx = (w_east - w_(i,j,k)) / dx_;
    }
    double termX = u_avg * dwdx * vol_;
    
    // ===========================================
    // 2. TERM: v * dw/dy
    // ===========================================
    double v_avg = 0.25 * (v_(i,j,k) + v_(i,j,k-1) + v_(i,j+1,k) + v_(i,j+1,k-1));
    
    // Get boundary ghosts for W in Y-direction
    const auto& bc_y_min = bc_manager_.getWBC(2);
    const auto& bc_y_max = bc_manager_.getWBC(3);

    double w_north, w_south;

    if (j < NY-1) {
        w_north = w_(i,j+1,k);
    } else {
        if (bc_y_max.type == BCType::NEUMANN) w_north = w_(i,j,k);
        else if (bc_y_max.type == BCType::DIRICHLET) w_north = 2.0*bc_y_max.value - w_(i,j,k);
        else w_north = -w_(i,j,k);
    }

    if (j > 0) {
        w_south = w_(i,j-1,k);
    } else {
        if (bc_y_min.type == BCType::NEUMANN) w_south = w_(i,j,k);
        else if (bc_y_min.type == BCType::DIRICHLET) w_south = 2.0*bc_y_min.value - w_(i,j,k);
        else w_south = -w_(i,j,k);
    }

    // Upwind based on V direction
    double dwdy;
    if (v_avg > 0) {
        dwdy = (w_(i,j,k) - w_south) / dy_;
    } else {
        dwdy = (w_north - w_(i,j,k)) / dy_;
    }
    double termY = v_avg * dwdy * vol_;
    
    // ===========================================
    // 3. TERM: w * dw/dz
    // ===========================================
    double dwdz;
    if (w_c > 0) {
        // Backward difference
        dwdz = (w_(i,j,k) - w_(i,j,k-1)) / dz_;
    } else {
        // Forward difference
        dwdz = (w_(i,j,k+1) - w_(i,j,k)) / dz_;
    }
    double termZ = w_c * dwdz * vol_;
    
    return termX + termY + termZ;
}


// =========================================================================
// UTILITIES
// =========================================================================

double FluidSolver::computeMaxDivergence() {
    double max_div = 0.0;
    
    #pragma omp parallel for reduction(max:max_div)
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                double div = (u_(i+1,j,k) - u_(i,j,k))/dx_ + 
                             (v_(i,j+1,k) - v_(i,j,k))/dy_ + 
                             (w_(i,j,k+1) - w_(i,j,k))/dz_;
                max_div = std::max(max_div, std::abs(div));
            }
        }
    }
    return max_div;
}

void FluidSolver::writeOutput() {
    // Interpolate Staggered Velocities to Cell Centers for Visualization
    Field3D u_cc(NX, NY, NZ);
    Field3D v_cc(NX, NY, NZ);
    Field3D w_cc(NX, NY, NZ);
    
    #pragma omp parallel for
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                u_cc(i,j,k) = 0.5 * (u_(i,j,k) + u_(i+1,j,k));
                v_cc(i,j,k) = 0.5 * (v_(i,j,k) + v_(i,j+1,k));
                w_cc(i,j,k) = 0.5 * (w_(i,j,k) + w_(i,j,k+1));
            }
        }
    }
    
    // We pass cell-centered fields to the VTK writer
    // Note: This relies on VTKWriter taking generic Field3D objects
    // If your VTKWriter computes Vorticity/Q internally, it will assume collocated data, 
    // which is exactly what we are providing here (u_cc, v_cc, w_cc).
    
    Field3D vort = VTKWriter::computeVorticity(u_cc, v_cc, w_cc);
    Field3D q = VTKWriter::computeQCriterion(u_cc, v_cc, w_cc);
    
    vtk_writer_.writeTimeStep(time_, step_, u_cc, v_cc, w_cc, p_, vort, q);
}

void FluidSolver::outputResults() const {
    std::ofstream file("velocity_profile.csv");
    file << "x,u,v,w,p\n";
    
    int jm = NY / 2;
    int km = NZ / 2;

    for (int i = 0; i < NX; ++i) {
        double x = (i + 0.5) * dx_;
        
        // Interpolate Staggered Velocities to Cell Center
        double u_c = 0.5 * (u_(i, jm, km) + u_(i+1, jm, km));
        double v_c = 0.5 * (v_(i, jm, km) + v_(i, jm+1, km));
        double w_c = 0.5 * (w_(i, jm, km) + w_(i, jm, km+1));
        
        file << x << "," << u_c << "," << v_c << "," << w_c << "," << p_(i, jm, km) << "\n";
    }
    file.close();
    std::cout << "Centerline profile written to velocity_profile.csv" << std::endl;
}


// =========================================================================
// STUBS FOR HEADER COMPLIANCE
// =========================================================================
// These functions are declared in fluid_solver.h but not used in the Euler 
// Staggered solver. We define them as empty to prevent Linker Errors.

void FluidSolver::timeStepRK2() {
    // Placeholder for Runge-Kutta 2
}

void FluidSolver::timeStepRK4() {
    // Placeholder for Runge-Kutta 4
}

double FluidSolver::computeStableTimeStep() const { 
    return DT; 
}

void FluidSolver::enforceCFLCondition() {
    // Placeholder
}