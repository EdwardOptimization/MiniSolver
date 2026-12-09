#pragma once
#include "minisolver/core/types.h"
#include <algorithm>
#include <array>
#include <utility>

namespace minisolver {

template <typename IterateStage, int MAX_N> class Trajectory {
public:
    using StageType = IterateStage;
    using TrajArray = std::array<IterateStage, MAX_N + 1>;

    TrajArray memory_A;
    TrajArray memory_B;

    TrajArray* active_ptr = nullptr;
    TrajArray* trial_ptr = nullptr;

    int N = 0;

    explicit Trajectory(int initial_N)
        : N(std::max(0, std::min(initial_N, MAX_N)))
    {
        active_ptr = &memory_A;
        trial_ptr = &memory_B;

        for (auto& st : *active_ptr) {
            st.initialize_defaults();
        }
        for (auto& st : *trial_ptr) {
            st.initialize_defaults();
        }
    }

    void resize(int new_n)
    {
        if (new_n < 0 || new_n > MAX_N) {
            return;
        }
        if (new_n > N) {
            for (int k = N + 1; k <= new_n; ++k) {
                (*active_ptr)[static_cast<std::size_t>(k)].set_zero();
                (*active_ptr)[static_cast<std::size_t>(k)].initialize_defaults();
                (*trial_ptr)[static_cast<std::size_t>(k)].set_zero();
                (*trial_ptr)[static_cast<std::size_t>(k)].initialize_defaults();
            }
        }
        N = new_n;
    }

    IterateStage& operator[](int k) { return (*active_ptr)[static_cast<std::size_t>(k)]; }
    const IterateStage& operator[](int k) const
    {
        return (*active_ptr)[static_cast<std::size_t>(k)];
    }

    TrajArray& active() { return *active_ptr; }
    const TrajArray& active() const { return *active_ptr; }

    TrajArray& trial() { return *trial_ptr; }
    const TrajArray& trial() const { return *trial_ptr; }

    void swap() { std::swap(active_ptr, trial_ptr); }

    void reset()
    {
        for (auto& st : *active_ptr) {
            st.set_zero();
            st.initialize_defaults();
        }
        for (auto& st : *trial_ptr) {
            st.set_zero();
            st.initialize_defaults();
        }
    }

    int size() const { return N + 1; }
};

} // namespace minisolver
