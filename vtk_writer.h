#ifndef VTK_WRITER_H
#define VTK_WRITER_H

#include "field3d.h"
#include <string>
#include <vector>
#include <memory>

class VTKWriter {
private:
    std::string base_name_;
    std::string output_dir_;
    int file_counter_;
    bool write_binary_;

public:
    VTKWriter(const std::string& base_name = "output", 
              const std::string& output_dir = "vtk_output",
              bool binary = false);
    
    // Write complete 3D fields
    void writeTimeStep(double time, int step,
                      const Field3D& u, const Field3D& v, const Field3D& w,
                      const Field3D& p, const Field3D& vorticity = Field3D(0,0,0),
                      const Field3D& q_criterion = Field3D(0,0,0));
    
    // Write 2D slices
    void writeSliceX(double time, int step, double x_pos,
                    const Field3D& u, const Field3D& v, const Field3D& w,
                    const Field3D& p);
    void writeSliceY(double time, int step, double y_pos,
                    const Field3D& u, const Field3D& v, const Field3D& w,
                    const Field3D& p);
    void writeSliceZ(double time, int step, double z_pos,
                    const Field3D& u, const Field3D& v, const Field3D& w,
                    const Field3D& p);
    
    // Write isosurfaces
    void writeIsoSurface(double time, int step, const Field3D& field, double iso_value,
                        const Field3D& u, const Field3D& v, const Field3D& w,
                        const Field3D& p);
    
    // Compute derived quantities
    static Field3D computeVorticity(const Field3D& u, const Field3D& v, const Field3D& w);
    static Field3D computeQCriterion(const Field3D& u, const Field3D& v, const Field3D& w);
    static Field3D computeVelocityMagnitude(const Field3D& u, const Field3D& v, const Field3D& w);

private:
    void ensureDirectoryExists() const;
    std::string generateFileName(double time, int step, const std::string& suffix = "") const;
    
    void writeVTKHeader(std::ofstream& file, int nx, int ny, int nz) const;
    void writeVTKPoints(std::ofstream& file, int nx, int ny, int nz) const;
    void writeVTKCellDataHeader(std::ofstream& file, int num_cells) const;
    void writeVTKScalarData(std::ofstream& file, const std::vector<double>& data, 
                           const std::string& name) const;
    void writeVTKVectorData(std::ofstream& file, 
                           const std::vector<double>& u, const std::vector<double>& v, 
                           const std::vector<double>& w, const std::string& name) const;
    
    // Helper to convert Field3D to vector
    std::vector<double> fieldToVector(const Field3D& field) const;
};

#endif