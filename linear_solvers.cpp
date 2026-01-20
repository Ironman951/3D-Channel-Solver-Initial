#include "linear_solvers.h"
#include <cmath>
#include <iostream>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

// =========================================================================
// SOR SOLVER IMPLEMENTATION
// =========================================================================

bool SORSolver::solve(Field3D& x, const Field3D& b, const Field3D& aP, 
                      const Field3D& aW, const Field3D& aE, const Field3D& aS,
                      const Field3D& aN, const Field3D& aB, const Field3D& aT,
                      double tol, int max_iter) {
    
    int nx = x.nx();
    int ny = x.ny();
    int nz = x.nz();
    
    double residual_norm = 0.0;
    double initial_residual = 0.0;
    int cells = nx * ny * nz;

    for (int iter = 0; iter < max_iter; ++iter) {
        residual_norm = 0.0;

        // RED-BLACK GAUSS-SEIDEL (better for parallel + convergence)
        // Red pass (i+j+k even)
        for (int color = 0; color < 2; ++color) {
            #pragma omp parallel for reduction(+:residual_norm) collapse(3)
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < ny; ++j) {
                    for (int k = 0; k < nz; ++k) {
                        // Skip wrong color
                        if ((i + j + k) % 2 != color) continue;

                        // Get Neighbor Values
                        double xW = (i > 0)      ? x(i-1, j, k) : 0.0;
                        double xE = (i < nx - 1) ? x(i+1, j, k) : 0.0;
                        double xS = (j > 0)      ? x(i, j-1, k) : 0.0;
                        double xN = (j < ny - 1) ? x(i, j+1, k) : 0.0;
                        double xB = (k > 0)      ? x(i, j, k-1) : 0.0;
                        double xT = (k < nz - 1) ? x(i, j, k+1) : 0.0;

                        // Compute Neighbor Sum
                        double sigma = aW(i,j,k) * xW + aE(i,j,k) * xE +
                                       aS(i,j,k) * xS + aN(i,j,k) * xN +
                                       aB(i,j,k) * xB + aT(i,j,k) * xT;

                        // Compute new value (Gauss-Seidel update)
                        double x_old = x(i,j,k);
                        double x_new;
                        
                        if (std::abs(aP(i,j,k)) > 1e-14) {
                            x_new = (b(i,j,k) + sigma) / aP(i,j,k);
                            
                            // Apply SOR relaxation
                            x(i,j,k) = x_old + omega_ * (x_new - x_old);
                        } else {
                            x(i,j,k) = 0.0; // Safety for zero diagonal
                        }
                        
                        // Compute residual for convergence check
                        if (color == 1) { // Only compute on second pass
                            double residual = b(i,j,k) + sigma - aP(i,j,k) * x(i,j,k);
                            residual_norm += residual * residual;
                        }
                    }
                }
            }
        }

        residual_norm = std::sqrt(residual_norm / cells);

        // Track initial residual
        if (iter == 0) {
            initial_residual = residual_norm;
            if (initial_residual < 1e-14) return true; // Already converged
        }
        
        // Check convergence (absolute OR relative)
        if (residual_norm < tol || residual_norm < initial_residual * 1e-6) {
            if (PRINT_PROGRESS) {
                std::cout << "SOR converged: Iter " << iter 
                          << " Res " << residual_norm << std::endl;
            }
            return true;
        }

        // Early warning for divergence
        if (iter > 100 && residual_norm > initial_residual * 10.0) {
            std::cout << "WARNING: SOR diverging! Init=" << initial_residual 
                      << " Current=" << residual_norm << std::endl;
            return false;
        }
    }

    std::cout << "SOR Max It: " << max_iter 
              << " Init=" << initial_residual 
              << " Final=" << residual_norm << std::endl;
    return false;
}

// =========================================================================
// POISSON SOLVER SETUP - COMPLETELY REWRITTEN
// =========================================================================

bool PoissonSolver::solve(Field3D& p, const Field3D& rhs, double dx, double dy, double dz,
                         const BoundaryConditionManager& bc, double tol, int max_iter) {
    
    int nx = p.nx();
    int ny = p.ny();
    int nz = p.nz();

    // Coefficients
    Field3D aP(nx, ny, nz);
    Field3D aW(nx, ny, nz), aE(nx, ny, nz);
    Field3D aS(nx, ny, nz), aN(nx, ny, nz);
    Field3D aB(nx, ny, nz), aT(nx, ny, nz);

    double idx2 = 1.0 / (dx * dx);
    double idy2 = 1.0 / (dy * dy);
    double idz2 = 1.0 / (dz * dz);

    // Build Matrix Coefficients
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                
                // ==============================================
                // CORRECTED COEFFICIENT LOGIC
                // ==============================================
                
                // X-Direction (West/East faces)
                if (i == 0) {
                    // West boundary (Inlet)
                    // BC is typically Neumann (dp/dx = 0)
                    aW(i,j,k) = 0.0;  // No west neighbor
                } else {
                    aW(i,j,k) = idx2;
                }
                
                if (i == nx - 1) {
                    // East boundary (Outlet)
                    const auto& bc_east = bc.getPBC(1);
                    if (bc_east.type == BCType::DIRICHLET) {
                        // P = 0 at outlet (reference pressure)
                        // Include coefficient (connects to fixed value)
                        aE(i,j,k) = idx2;
                    } else {
                        // Neumann BC (dp/dx = 0)
                        aE(i,j,k) = 0.0;
                    }
                } else {
                    aE(i,j,k) = idx2;
                }

                // Y-Direction (South/North faces - Walls)
                aS(i,j,k) = (j == 0)      ? 0.0 : idy2;  // Neumann at walls
                aN(i,j,k) = (j == ny - 1) ? 0.0 : idy2;

                // Z-Direction (Back/Top faces - Walls)
                aB(i,j,k) = (k == 0)      ? 0.0 : idz2;  // Neumann at walls
                aT(i,j,k) = (k == nz - 1) ? 0.0 : idz2;

                // Compute Diagonal (sum of all active coefficients)
                aP(i,j,k) = aW(i,j,k) + aE(i,j,k) + 
                            aS(i,j,k) + aN(i,j,k) + 
                            aB(i,j,k) + aT(i,j,k);
                
                // ==============================================
                // CRITICAL FIX: Handle singular matrix
                // ==============================================
                // If ALL boundaries are Neumann, the matrix is singular
                // (pressure is defined up to a constant).
                // We fix this by pinning ONE cell's diagonal.
                
                if (i == nx/2 && j == ny/2 && k == nz/2) {
                    // Reference cell - add small diagonal perturbation
                    // This makes the matrix non-singular
                    aP(i,j,k) += 1e-10;
                }
                
                // Safety check for zero diagonal
                if (std::abs(aP(i,j,k)) < 1e-14) {
                    std::cout << "WARNING: Zero diagonal at (" << i << "," << j << "," << k << ")" << std::endl;
                    aP(i,j,k) = 1.0;  // Prevent division by zero
                }
            }
        }
    }

    // ==============================================
    // IMPORTANT: Normalize RHS to ensure compatibility
    // ==============================================
    // For Neumann BCs everywhere, the RHS must integrate to zero
    // (mass conservation globally)
    
    double rhs_sum = 0.0;
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                rhs_sum += rhs(i,j,k);
            }
        }
    }
    
    // Create normalized RHS
    Field3D rhs_normalized = rhs;
    double correction = rhs_sum / (nx * ny * nz);
    
    if (std::abs(correction) > 1e-10) {
        std::cout << "INFO: RHS correction = " << correction << std::endl;
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                for (int k = 0; k < nz; ++k) {
                    rhs_normalized(i,j,k) -= correction;
                }
            }
        }
    }

    // Call SOR Solver with normalized RHS
    bool converged = sor_solver_.solve(p, rhs_normalized, aP, aW, aE, aS, aN, aB, aT, tol, max_iter);
    
    // Pin pressure at reference cell to remove arbitrary constant
    double p_ref = p(nx/2, ny/2, nz/2);
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                p(i,j,k) -= p_ref;
            }
        }
    }
    
    return converged;
}