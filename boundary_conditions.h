#ifndef BOUNDARY_CONDITIONS_H
#define BOUNDARY_CONDITIONS_H

#include "field3d.h"
#include <vector>

// Simple types needed for MAC method
enum class BCType {
    DIRICHLET,  // Fixed Value (e.g., Inlet = 1.0)
    NEUMANN,    // Zero Gradient (e.g., Outlet)
    NO_SLIP     // Wall (Velocity = 0, implicitly handled)
};

struct BoundaryCondition {
    BCType type;
    double value;
    
    BoundaryCondition(BCType t, double val = 0.0) 
        : type(t), value(val) {}
};

class BoundaryConditionManager {
private:
    // Store BC configuration for 6 faces: [x-, x+, y-, y+, z-, z+]
    // Indices: 0:X-Min, 1:X-Max, 2:Y-Min, 3:Y-Max, 4:Z-Min, 5:Z-Max
    BoundaryCondition u_bc[6];
    BoundaryCondition v_bc[6];
    BoundaryCondition w_bc[6];
    BoundaryCondition p_bc[6];
    
public:
    BoundaryConditionManager();
    
    // Setup functions
    void setVelocityBC(int face, BCType type, double value = 0.0);
    
    // Application functions
    // In Staggered grid, this sets the NORMAL components on boundary faces directly
    void applyVelocityBC(Field3D& u, Field3D& v, Field3D& w) const;
    void applyPressureBC(Field3D& p) const;
    
    // Getters - CRITICAL for the Solver to know how to handle ghosts
    const BoundaryCondition& getUBC(int face) const { return u_bc[face]; }
    const BoundaryCondition& getVBC(int face) const { return v_bc[face]; }
    const BoundaryCondition& getWBC(int face) const { return w_bc[face]; }
    const BoundaryCondition& getPBC(int face) const { return p_bc[face]; }
};

#endif // BOUNDARY_CONDITIONS_H