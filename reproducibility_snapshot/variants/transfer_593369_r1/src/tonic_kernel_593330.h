#ifndef TONIC_KERNEL_593330_H
#define TONIC_KERNEL_593330_H
#include <vector>
#include <cstddef>
#include <stdexcept>

inline double tonic_extra_593330(const std::vector<double>& weighted_traces,
                                std::size_t index, int mode, double delta,
                                bool first_event, bool plasticity) {
    if (!first_event || !plasticity || mode == 0 || delta == 0.) return 0.;
    if (index >= weighted_traces.size()) throw std::out_of_range("tonic edge");
    if (mode != 1 && mode != 2 && mode != 3 && mode != 4 && mode != 5)
        throw std::invalid_argument("tonic mode");
    if (mode == 3 || mode == 4 || mode == 5) {
        double sum = 0.;
        for (double value : weighted_traces) sum += value;
        const double mean = sum / weighted_traces.size();
        const std::size_t selected = mode == 5 ? (index + weighted_traces.size()/2) % weighted_traces.size() : index;
        return delta * (mode == 3 ? mean : weighted_traces[selected] - mean);
    }
    const std::size_t selected = mode == 2 ?
        (index + weighted_traces.size()/2) % weighted_traces.size() : index;
    return delta * weighted_traces[selected];
}
#endif
