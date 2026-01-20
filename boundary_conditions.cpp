#include "boundary_conditions.h"
#include "constants.h"
#include <iostream>

BoundaryConditionManager::BoundaryConditionManager() 
    : 
    // Defaults: Walls are No-Slip, Outlet is Neumann
    u_bc{
        BoundaryCondition(BCType::DIRICHLET, U_INLET), // X-Min (Inlet)
        BoundaryCondition(BCType::NEUMANN, 0.0),       // X-Max (Outlet)
        BoundaryCondition(BCType::NO_SLIP), BoundaryCondition(BCType::NO_SLIP), // Y Walls
        BoundaryCondition(BCType::NO_SLIP), BoundaryCondition(BCType::NO_SLIP)  // Z Walls
    },
    v_bc{
        BoundaryCondition(BCType::NO_SLIP),            // X-Min (Inlet) - Tangential V=0
        BoundaryCondition(BCType::NEUMANN, 0.0),       // X-Max (Outlet) - Tangential dV/dX=0
        BoundaryCondition(BCType::DIRICHLET, 0.0),     // Y-Min (Wall Normal = 0)
        BoundaryCondition(BCType::DIRICHLET, 0.0),     // Y-Max (Wall Normal = 0)
        BoundaryCondition(BCType::NO_SLIP), BoundaryCondition(BCType::NO_SLIP)  // Z Walls
    },
    w_bc{
        BoundaryCondition(BCType::NO_SLIP),            // X-Min (Inlet) - Tangential W=0
        BoundaryCondition(BCType::NEUMANN, 0.0),       // X-Max (Outlet) - Tangential dW/dX=0
        BoundaryCondition(BCType::NO_SLIP), BoundaryCondition(BCType::NO_SLIP), // Y Walls
        BoundaryCondition(BCType::DIRICHLET, 0.0),     // Z-Min (Wall Normal = 0)
        BoundaryCondition(BCType::DIRICHLET, 0.0)      // Z-Max (Wall Normal = 0)
    },
    p_bc{
        BoundaryCondition(BCType::NEUMANN), BoundaryCondition(BCType::DIRICHLET, 0.0), // X- (Neumann), X+ (Pin P=0)
        BoundaryCondition(BCType::NEUMANN), BoundaryCondition(BCType::NEUMANN),
        BoundaryCondition(BCType::NEUMANN), BoundaryCondition(BCType::NEUMANN)
    }
{}

void BoundaryConditionManager::applyVelocityBC(Field3D& u, Field3D& v, Field3D& w) const {
    // ==========================================
    // 1. APPLY U-VELOCITY BCs (Normal Component)
    // ==========================================
    // U lives on X-faces. Range: 0 to NX.
    
    // Face 0 (X-Min): Inlet
    if (u_bc[0].type == BCType::DIRICHLET) {
        for (int j = 0; j < u.ny(); ++j) {
            for (int k = 0; k < u.nz(); ++k) {
                u(0, j, k) = u_bc[0].value; 
            }
        }
    }
    
    // Face 1 (X-Max): Outlet (Neumann)
    if (u_bc[1].type == BCType::NEUMANN) {
        for (int j = 0; j < u.ny(); ++j) {
            for (int k = 0; k < u.nz(); ++k) {
                u(u.nx()-1, j, k) = u(u.nx()-2, j, k); // Copy from neighbor
            }
        }
    }

    // ==========================================
    // 2. APPLY V-VELOCITY BCs (Normal Component)
    // ==========================================
    // V lives on Y-faces. Range: 0 to NY.

    // Face 2 (Y-Min): Bottom Wall (Normal = 0)
    if (v_bc[2].type == BCType::DIRICHLET) {
        for (int i = 0; i < v.nx(); ++i) {
            for (int k = 0; k < v.nz(); ++k) {
                v(i, 0, k) = v_bc[2].value;
            }
        }
    }

    // Face 3 (Y-Max): Top Wall (Normal = 0)
    if (v_bc[3].type == BCType::DIRICHLET) {
        for (int i = 0; i < v.nx(); ++i) {
            for (int k = 0; k < v.nz(); ++k) {
                v(i, v.ny()-1, k) = v_bc[3].value;
            }
        }
    }

    // ==========================================
    // 3. APPLY W-VELOCITY BCs (Normal Component)
    // ==========================================
    // W lives on Z-faces. Range: 0 to NZ.

    // Face 4 (Z-Min): Back Wall (Normal = 0)
    if (w_bc[4].type == BCType::DIRICHLET) {
        for (int i = 0; i < w.nx(); ++i) {
            for (int j = 0; j < w.ny(); ++j) {
                w(i, j, 0) = w_bc[4].value;
            }
        }
    }

    // Face 5 (Z-Max): Front Wall (Normal = 0)
    if (w_bc[5].type == BCType::DIRICHLET) {
        for (int i = 0; i < w.nx(); ++i) {
            for (int j = 0; j < w.ny(); ++j) {
                w(i, j, w.nz()-1) = w_bc[5].value;
            }
        }
    }
}

void BoundaryConditionManager::setVelocityBC(int face, BCType type, double value) {
    if (face < 0 || face > 5) return;

    // Update the boundary condition for the NORMAL component of the given face.
    // X-Faces (0, 1) -> Update U
    // Y-Faces (2, 3) -> Update V
    // Z-Faces (4, 5) -> Update W

    if (face == 0 || face == 1) { 
        u_bc[face] = BoundaryCondition(type, value);
    }
    else if (face == 2 || face == 3) { 
        v_bc[face] = BoundaryCondition(type, value);
    }
    else if (face == 4 || face == 5) { 
        w_bc[face] = BoundaryCondition(type, value);
    }
}

void BoundaryConditionManager::applyPressureBC(Field3D& p) const {
    int nx = p.nx();
    int ny = p.ny();
    int nz = p.nz();

    // 1. X-Min Face (Inlet)
    if (p_bc[0].type == BCType::NEUMANN) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                p(0, j, k) = p(1, j, k); // dp/dx = 0
            }
        }
    } else if (p_bc[0].type == BCType::DIRICHLET) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                // ERROR FIXED: Use .value directly
                p(0, j, k) = p_bc[0].value; 
            }
        }
    }

    // 2. X-Max Face (Outlet)
    if (p_bc[1].type == BCType::DIRICHLET) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                // ERROR FIXED: Use .value directly
                p(nx - 1, j, k) = p_bc[1].value; 
            }
        }
    } else if (p_bc[1].type == BCType::NEUMANN) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                p(nx - 1, j, k) = p(nx - 2, j, k);
            }
        }
    }

    // 3. Walls (Y-Min, Y-Max, Z-Min, Z-Max) - Usually Neumann (Zero Gradient)
    
    // Y-Min
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            p(i, 0, k) = p(i, 1, k); 
        }
    }
    
    // Y-Max
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            p(i, ny - 1, k) = p(i, ny - 2, k); 
        }
    }

    // Z-Min
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            p(i, j, 0) = p(i, j, 1); 
        }
    }

    // Z-Max
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            p(i, j, nz - 1) = p(i, j, nz - 2); 
        }
    }
}