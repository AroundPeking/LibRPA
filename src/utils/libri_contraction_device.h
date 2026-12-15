#pragma once

#include <cstddef>
#include <map>
#include <memory>

#include <RI/parallel/Parallel_LRI_Equally_Weighted.h>
#include <RI/ri/LRI.h>

namespace librpa_int
{

template <typename T>
bool configure_libri_contraction_device(RI::LRI<int, int, 3, T> &lri,
                                        const std::map<int, std::size_t> &atom_nw,
                                        [[maybe_unused]] bool use_gpu)
{
#ifdef __GPU_RI
    if (use_gpu)
    {
        lri.cal_mode = RI::LRI_Cal_Mode::GPU;
        return true;
    }
#endif
#ifdef LIBRPA_LIBRI_HAS_FINE_GRAINED_LOCK
    lri.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
#else
    lri.cal_mode = RI::LRI_Cal_Mode::CPU;
#endif
    lri.parallel = std::make_shared<RI::Parallel_LRI_Equally_Weighted<int, int, 3, T>>(atom_nw);
    return false;
}

}  // namespace librpa_int
