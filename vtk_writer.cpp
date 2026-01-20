#include "vtk_writer.h"
#include "constants.h"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <cmath>
#include <sys/stat.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// Constructor
VTKWriter::VTKWriter(const std::string& base_name, 
                     const std::string& output_dir, bool binary)
    : base_name_(base_name), output_dir_(output_dir), 
      file_counter_(0), write_binary_(binary) {
    ensureDirectoryExists();
}

// -----------------------------------------------------------------------------
// MAIN TIME STEP WRITER
// -----------------------------------------------------------------------------
void VTKWriter::writeTimeStep(double time, int step,
                              const Field3D& u, const Field3D& v, const Field3D& w,
                              const Field3D& p, const Field3D& vorticity,
                              const Field3D& q_criterion) {
    
    std::string filename = generateFileName(time, step);
    std::ofstream file(filename);
    
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << " for writing" << std::endl;
        return;
    }
    
    // We use the Pressure Grid (Cell Centers) as the reference dimensions
    int nx = p.nx(); 
    int ny = p.ny(); 
    int nz = p.nz();
    int num_cells = nx * ny * nz;
    
    // 1. Write Header & Grid
    writeVTKHeader(file, nx, ny, nz);
    writeVTKPoints(file, nx, ny, nz);
    writeVTKCellDataHeader(file, num_cells);
    
    // 2. Write Pressure (Already at Cell Centers)
    auto p_vec = fieldToVector(p);
    writeVTKScalarData(file, p_vec, "pressure");
    
    // 3. Interpolate Velocity to Cell Centers
    // Staggered grid: u is at faces, we need it at centers for VTK
    std::vector<double> u_c(num_cells), v_c(num_cells), w_c(num_cells);
    std::vector<double> vel_mag(num_cells);

    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int idx = k*(nx*ny) + j*nx + i; // Standard VTK ordering
                
                // Average the two faces surrounding the cell center
                double uc = 0.5 * (u(i, j, k) + u(i+1, j, k));
                double vc = 0.5 * (v(i, j, k) + v(i, j+1, k));
                double wc = 0.5 * (w(i, j, k) + w(i, j, k+1));

                u_c[idx] = uc;
                v_c[idx] = vc;
                w_c[idx] = wc;
                vel_mag[idx] = std::sqrt(uc*uc + vc*vc + wc*wc);
            }
        }
    }
    
    writeVTKVectorData(file, u_c, v_c, w_c, "velocity");
    writeVTKScalarData(file, vel_mag, "velocity_magnitude");
    
    // 4. Write Vorticity (if computed)
    if (vorticity.nx() == nx) { 
         auto vort_vec = fieldToVector(vorticity);
         writeVTKScalarData(file, vort_vec, "vorticity_magnitude");
    }
    
    // 5. Write Q-criterion (if computed)
    if (q_criterion.nx() == nx) {
        auto q_vec = fieldToVector(q_criterion);
        writeVTKScalarData(file, q_vec, "q_criterion");
    }
    
    file.close();
    std::cout << "Written: " << filename << std::endl;
    file_counter_++;
}

// -----------------------------------------------------------------------------
// SLICE FUNCTIONS (Y, X, Z)
// -----------------------------------------------------------------------------

void VTKWriter::writeSliceY(double time, int step, double y_pos,
                           const Field3D& u, const Field3D& v, const Field3D& w,
                           const Field3D& p) {
    int nx = p.nx();
    int ny = p.ny();
    int nz = p.nz();
    
    int j = static_cast<int>(y_pos / DY);
    if (j < 0 || j >= ny) return;

    std::string filename = generateFileName(time, step, "_slice_y");
    std::ofstream file(filename);

    file << "# vtk DataFile Version 3.0\nFluid Slice Y\nASCII\nDATASET STRUCTURED_GRID\n";
    file << "DIMENSIONS " << nx+1 << " 1 " << nz+1 << "\n";
    
    // Points
    file << "POINTS " << (nx+1)*(nz+1) << " float\n";
    for (int k = 0; k <= nz; ++k) {
        for (int i = 0; i <= nx; ++i) {
            file << i*DX << " " << y_pos << " " << k*DZ << "\n";
        }
    }
    
    // Cells
    int num_cells = nx * nz;
    file << "CELLS " << num_cells << " " << num_cells * 5 << "\n";
    for (int k = 0; k < nz; ++k) {
        for (int i = 0; i < nx; ++i) {
            int idx0 = k*(nx+1) + i;
            int idx1 = k*(nx+1) + (i+1);
            int idx2 = (k+1)*(nx+1) + (i+1);
            int idx3 = (k+1)*(nx+1) + i;
            file << "4 " << idx0 << " " << idx1 << " " << idx2 << " " << idx3 << "\n";
        }
    }
    
    file << "CELL_TYPES " << num_cells << "\n";
    for (int i = 0; i < num_cells; ++i) file << "9\n"; 

    file << "CELL_DATA " << num_cells << "\n";

    std::vector<double> p_slice(num_cells), u_vec(num_cells), v_vec(num_cells), w_vec(num_cells);
    
    for (int k = 0; k < nz; ++k) {
        for (int i = 0; i < nx; ++i) {
            int idx = k*nx + i;
            p_slice[idx] = p(i, j, k);
            u_vec[idx]   = 0.5 * (u(i, j, k) + u(i+1, j, k));
            v_vec[idx]   = 0.5 * (v(i, j, k) + v(i, j+1, k));
            w_vec[idx]   = 0.5 * (w(i, j, k) + w(i, j, k+1));
        }
    }
    
    writeVTKScalarData(file, p_slice, "pressure");
    writeVTKVectorData(file, u_vec, v_vec, w_vec, "velocity");
    file.close();
}

void VTKWriter::writeSliceX(double time, int step, double x_pos,
                           const Field3D& u, const Field3D& v, const Field3D& w,
                           const Field3D& p) {
    int nx = p.nx(); int ny = p.ny(); int nz = p.nz();
    int i = static_cast<int>(x_pos / DX);
    if (i < 0 || i >= nx) return;

    std::string filename = generateFileName(time, step, "_slice_x");
    std::ofstream file(filename);

    file << "# vtk DataFile Version 3.0\nFluid Slice X\nASCII\nDATASET STRUCTURED_GRID\n";
    file << "DIMENSIONS 1 " << ny+1 << " " << nz+1 << "\n";
    
    file << "POINTS " << (ny+1)*(nz+1) << " float\n";
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            file << x_pos << " " << j*DY << " " << k*DZ << "\n";
        }
    }
    
    int num_cells = ny * nz;
    file << "CELLS " << num_cells << " " << num_cells * 5 << "\n";
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            int idx0 = k*(ny+1) + j;
            int idx1 = k*(ny+1) + (j+1);
            int idx2 = (k+1)*(ny+1) + (j+1);
            int idx3 = (k+1)*(ny+1) + j;
            file << "4 " << idx0 << " " << idx1 << " " << idx2 << " " << idx3 << "\n";
        }
    }
    
    file << "CELL_TYPES " << num_cells << "\n";
    for (int c = 0; c < num_cells; ++c) file << "9\n";

    file << "CELL_DATA " << num_cells << "\n";
    
    std::vector<double> p_slice(num_cells), u_vec(num_cells), v_vec(num_cells), w_vec(num_cells);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            int idx = k*ny + j;
            p_slice[idx] = p(i, j, k);
            u_vec[idx] = 0.5 * (u(i, j, k) + u(i+1, j, k));
            v_vec[idx] = 0.5 * (v(i, j, k) + v(i, j+1, k));
            w_vec[idx] = 0.5 * (w(i, j, k) + w(i, j, k+1));
        }
    }

    writeVTKScalarData(file, p_slice, "pressure");
    writeVTKVectorData(file, u_vec, v_vec, w_vec, "velocity");
    file.close();
}

void VTKWriter::writeSliceZ(double time, int step, double z_pos,
                           const Field3D& u, const Field3D& v, const Field3D& w,
                           const Field3D& p) {
    int nx = p.nx(); int ny = p.ny(); int nz = p.nz();
    int k = static_cast<int>(z_pos / DZ);
    if (k < 0 || k >= nz) return;

    std::string filename = generateFileName(time, step, "_slice_z");
    std::ofstream file(filename);

    file << "# vtk DataFile Version 3.0\nFluid Slice Z\nASCII\nDATASET STRUCTURED_GRID\n";
    file << "DIMENSIONS " << nx+1 << " " << ny+1 << " 1\n";
    
    file << "POINTS " << (nx+1)*(ny+1) << " float\n";
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            file << i*DX << " " << j*DY << " " << z_pos << "\n";
        }
    }
    
    int num_cells = nx * ny;
    file << "CELLS " << num_cells << " " << num_cells * 5 << "\n";
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx0 = j*(nx+1) + i;
            int idx1 = j*(nx+1) + (i+1);
            int idx2 = (j+1)*(nx+1) + (i+1);
            int idx3 = (j+1)*(nx+1) + i;
            file << "4 " << idx0 << " " << idx1 << " " << idx2 << " " << idx3 << "\n";
        }
    }
    
    file << "CELL_TYPES " << num_cells << "\n";
    for (int c = 0; c < num_cells; ++c) file << "9\n";

    file << "CELL_DATA " << num_cells << "\n";

    std::vector<double> p_slice(num_cells), u_vec(num_cells), v_vec(num_cells), w_vec(num_cells);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j*nx + i;
            p_slice[idx] = p(i, j, k);
            u_vec[idx] = 0.5 * (u(i, j, k) + u(i+1, j, k));
            v_vec[idx] = 0.5 * (v(i, j, k) + v(i, j+1, k));
            w_vec[idx] = 0.5 * (w(i, j, k) + w(i, j, k+1));
        }
    }

    writeVTKScalarData(file, p_slice, "pressure");
    writeVTKVectorData(file, u_vec, v_vec, w_vec, "velocity");
    file.close();
}

// -----------------------------------------------------------------------------
// DERIVED QUANTITIES (Updated for Staggered)
// -----------------------------------------------------------------------------

Field3D VTKWriter::computeVorticity(const Field3D& u, const Field3D& v, const Field3D& w) {
    // We compute vorticity on the Cell Centers (same as Pressure)
    int nx = u.nx() - 1; 
    int ny = v.ny() - 1;
    int nz = w.nz() - 1;
    
    Field3D vorticity(nx, ny, nz);
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3)
    #endif
    for (int i = 1; i < nx-1; ++i) {
        for (int j = 1; j < ny-1; ++j) {
            for (int k = 1; k < nz-1; ++k) {
                // Central Difference on Staggered Grid
                // dw/dy: (w(i,j+1,k) - w(i,j,k)) / dy (approx)
                // To do this accurately at cell center (i,j,k):
                // We need w at (i, j+0.5, k) and (i, j-0.5, k)... 
                
                // SIMPLIFIED APPROACH: Interpolate to center, then differentiate.
                double w_yp = 0.5 * (w(i, j+1, k) + w(i, j+1, k+1));
                double w_ym = 0.5 * (w(i, j-1, k) + w(i, j-1, k+1));
                double dwdy = (w_yp - w_ym) / (2.0 * DY);

                double v_zp = 0.5 * (v(i, j, k+1) + v(i, j+1, k+1));
                double v_zm = 0.5 * (v(i, j, k-1) + v(i, j+1, k-1));
                double dvdz = (v_zp - v_zm) / (2.0 * DZ);

                double u_zp = 0.5 * (u(i, j, k+1) + u(i+1, j, k+1));
                double u_zm = 0.5 * (u(i, j, k-1) + u(i+1, j, k-1));
                double dudz = (u_zp - u_zm) / (2.0 * DZ);

                double w_xp = 0.5 * (w(i+1, j, k) + w(i+1, j, k+1));
                double w_xm = 0.5 * (w(i-1, j, k) + w(i-1, j, k+1));
                double dwdx = (w_xp - w_xm) / (2.0 * DX);

                double v_xp = 0.5 * (v(i+1, j, k) + v(i+1, j+1, k));
                double v_xm = 0.5 * (v(i-1, j, k) + v(i-1, j+1, k));
                double dvdx = (v_xp - v_xm) / (2.0 * DX);

                double u_yp = 0.5 * (u(i, j+1, k) + u(i+1, j+1, k));
                double u_ym = 0.5 * (u(i, j-1, k) + u(i+1, j-1, k));
                double dudy = (u_yp - u_ym) / (2.0 * DY);

                double wx = dwdy - dvdz;
                double wy = dudz - dwdx;
                double wz = dvdx - dudy;

                vorticity(i,j,k) = std::sqrt(wx*wx + wy*wy + wz*wz);
            }
        }
    }
    return vorticity;
}

Field3D VTKWriter::computeQCriterion(const Field3D& u, const Field3D& v, const Field3D& w) {
    // Placeholder: Q-Criterion is very complex to implement robustly on a Staggered Grid
    // without introducing noise. Returning 0 field to prevent compilation errors.
    int nx = u.nx() - 1;
    int ny = v.ny() - 1;
    int nz = w.nz() - 1;
    return Field3D(nx, ny, nz);
}

// -----------------------------------------------------------------------------
// PRIVATE HELPERS
// -----------------------------------------------------------------------------

void VTKWriter::ensureDirectoryExists() const {
    #ifdef _WIN32
    system(("mkdir " + output_dir_).c_str());
    #else
    system(("mkdir -p " + output_dir_).c_str());
    #endif
}

std::string VTKWriter::generateFileName(double time, int step, const std::string& suffix) const {
    std::ostringstream filename;
    filename << output_dir_ << "/" << base_name_;
    filename << std::setw(6) << std::setfill('0') << step;
    filename << "_t" << std::fixed << std::setprecision(4) << time;
    filename << suffix << ".vtk";
    return filename.str();
}

void VTKWriter::writeVTKHeader(std::ofstream& file, int nx, int ny, int nz) const {
    file << "# vtk DataFile Version 3.0\n";
    file << "Fluid Simulation Output\n";
    file << "ASCII\n";
    file << "DATASET STRUCTURED_GRID\n";
    file << "DIMENSIONS " << nx+1 << " " << ny+1 << " " << nz+1 << "\n";
}

void VTKWriter::writeVTKPoints(std::ofstream& file, int nx, int ny, int nz) const {
    file << "POINTS " << (nx+1)*(ny+1)*(nz+1) << " float\n";
    // Important: Nested loops must match the order in fieldToVector
    // Standard VTK Structured Grid: K (slow), J (medium), I (fast)
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                file << i*DX << " " << j*DY << " " << k*DZ << "\n";
            }
        }
    }
}

void VTKWriter::writeVTKCellDataHeader(std::ofstream& file, int num_cells) const {
    file << "CELL_DATA " << num_cells << "\n";
}

void VTKWriter::writeVTKScalarData(std::ofstream& file, const std::vector<double>& data, 
                                   const std::string& name) const {
    file << "SCALARS " << name << " double 1\n";
    file << "LOOKUP_TABLE default\n";
    for (const auto& val : data) {
        file << val << "\n";
    }
}

void VTKWriter::writeVTKVectorData(std::ofstream& file, 
                                   const std::vector<double>& u, const std::vector<double>& v, 
                                   const std::vector<double>& w, const std::string& name) const {
    file << "VECTORS " << name << " double\n";
    for (size_t i = 0; i < u.size(); ++i) {
        file << u[i] << " " << v[i] << " " << w[i] << "\n";
    }
}

std::vector<double> VTKWriter::fieldToVector(const Field3D& field) const {
    std::vector<double> result;
    result.reserve(field.nx() * field.ny() * field.nz());
    
    // IMPORTANT: Loop order must match writeVTKPoints exactly
    int nx = field.nx();
    int ny = field.ny();
    int nz = field.nz();
    
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                result.push_back(field(i, j, k));
            }
        }
    }
    return result;
}