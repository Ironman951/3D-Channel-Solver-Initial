#include "field3d.h"
#include <algorithm>
#include <cmath>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

// ==========================================
// CONSTRUCTORS
// ==========================================

// Default Constructor
Field3D::Field3D() : nx_(0), ny_(0), nz_(0) {}

// Sized Constructor
Field3D::Field3D(int nx, int ny, int nz, double init_val) 
    : nx_(nx), ny_(ny), nz_(nz) {
    data_.assign(nx * ny * nz, init_val);
}

// ==========================================
// ACCESSORS
// ==========================================

double& Field3D::operator()(int i, int j, int k) {
    // Standard 1D mapping: index = (i * ny + j) * nz + k
    return data_[(i * ny_ + j) * nz_ + k];
}

double Field3D::operator()(int i, int j, int k) const {
    return data_[(i * ny_ + j) * nz_ + k];
}

// ==========================================
// OPERATIONS
// ==========================================

void Field3D::setTo(double value) {
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i = 0; i < data_.size(); ++i) {
        data_[i] = value;
    }
}

void Field3D::add(const Field3D& other) {
    // Safety check
    if (data_.size() != other.size()) return;

    const double* other_ptr = other.data();
    
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i = 0; i < data_.size(); ++i) {
        data_[i] += other_ptr[i];
    }
}

void Field3D::scale(double factor) {
    #ifdef _OPENMP
    #pragma omp parallel for
    #endif
    for (size_t i = 0; i < data_.size(); ++i) {
        data_[i] *= factor;
    }
}

// ==========================================
// STATISTICS
// ==========================================

double Field3D::max() const {
    if (data_.empty()) return 0.0;
    double max_val = -1e30; // Very small number
    
    for (double val : data_) {
        if (val > max_val) max_val = val;
    }
    return max_val;
}

double Field3D::maxAbs() const {
    double max_val = 0.0;
    
    for (double val : data_) {
        double abs_val = std::abs(val);
        if (abs_val > max_val) max_val = abs_val;
    }
    return max_val;
}