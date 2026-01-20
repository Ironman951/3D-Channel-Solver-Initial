#ifndef FIELD3D_H
#define FIELD3D_H

#include <vector>
#include <algorithm>
#include "constants.h"

// Generic 3D Scalar Field
// Used for Pressure (Cell Centers) and Velocities (Face Centers)
class Field3D {
private:
    int nx_, ny_, nz_;
    std::vector<double> data_;

public:
    // Constructors
    Field3D();
    Field3D(int nx, int ny, int nz, double init_val = 0.0);
    
    // Accessors
    // We implement these in the .cpp, or you can inline them here for speed
    double& operator()(int i, int j, int k);
    double operator()(int i, int j, int k) const;
    
    // Raw Data Access
    double* data() { return data_.data(); }
    const double* data() const { return data_.data(); }
    int size() const { return data_.size(); }
    
    // Dimensions
    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    
    // Helper Operations
    void setTo(double value);
    void add(const Field3D& other);
    void scale(double factor);
    double maxAbs() const;
    double max() const;
};

#endif // FIELD3D_H