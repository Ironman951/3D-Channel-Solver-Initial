#include <iostream>
#include "constants.h"
#include <exception>
#include "boundary_conditions.h"
#include "vtk_writer.h"
#include "field3d.h"
#include "linear_solvers.h"
#include "fluid_solver.h"

int main() {
    try {
        FluidSolver solver;
        solver.initialize();
        solver.run();
        solver.outputResults();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}