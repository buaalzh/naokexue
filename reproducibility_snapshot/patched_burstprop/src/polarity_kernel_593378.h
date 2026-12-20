#pragma once
#include <stdexcept>
inline double polarity_valence593378(double valence, double homeostasis, int polarity) {
    if(polarity!=1 && polarity!=-1) throw std::invalid_argument("polarity");
    return polarity*valence+homeostasis;
}
