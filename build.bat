@echo off
echo Compiling fluid simulation...
g++ -std=c++14 -O2 -fopenmp main.cpp fluid_solver.cpp field3d.cpp boundary_conditions.cpp linear_solvers.cpp vtk_writer.cpp -o main.exe
if %errorlevel% == 0 (
    echo Compilation successful!
    echo Running simulation...
    main.exe
) else (
    echo Compilation failed with C++14!
    echo Please fix the errors above.
)
pause