#ifndef LINEAR_SOLVERS_H
#define LINEAR_SOLVERS_H

#include "field3d.h"
#include "boundary_conditions.h"

// Abstract Base Class for Linear Solvers
class LinearSolver {
public:
    virtual ~LinearSolver() = default;
    
    // Solves Ax = b
    // x:  Solution (Initial guess on input)
    // b:  RHS vector
    // aP: Diagonal coefficient (Central)
    // aW, aE, aS, aN, aB, aT: Neighbor coefficients (West, East, South, North, Back, Top)
    virtual bool solve(Field3D& x, const Field3D& b, const Field3D& aP, 
                      const Field3D& aW, const Field3D& aE, const Field3D& aS,
                      const Field3D& aN, const Field3D& aB, const Field3D& aT,
                      double tol, int max_iter) = 0;
};

class SORSolver : public LinearSolver {
private:
    double omega_;
    BoundaryConditionManager bc_manager_;
    
public:
    // Default Omega 1.2 is safer for Staggered Grid
    SORSolver(double omega = 1.2) : omega_(omega) {}
    
    bool solve(Field3D& x, const Field3D& b, const Field3D& aP, 
               const Field3D& aW, const Field3D& aE, const Field3D& aS,
               const Field3D& aN, const Field3D& aB, const Field3D& aT,
               double tol, int max_iter) override;
               
    void setBoundaryConditions(const BoundaryConditionManager& bc) { bc_manager_ = bc; }
};

// Specialized wrapper that sets up the A-Matrix for Pressure
class PoissonSolver {
private:
    SORSolver sor_solver_;
    
public:
    PoissonSolver(double omega = 1.2) : sor_solver_(omega) {}
    
    // Configures coefficients based on Grid and Boundary Conditions, then solves
    bool solve(Field3D& p, const Field3D& rhs, double dx, double dy, double dz,
               const BoundaryConditionManager& bc, double tol, int max_iter);
};

#endif // LINEAR_SOLVERS_H