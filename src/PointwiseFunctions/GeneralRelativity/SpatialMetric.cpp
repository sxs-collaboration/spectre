// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "PointwiseFunctions/GeneralRelativity/SpatialMetric.hpp"

#include <cmath>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/MakeWithValue.hpp"

namespace gr {
template <typename DataType, size_t SpatialDim, typename Frame>
KOKKOS_FUNCTION tnsr::ii<DataType, SpatialDim, Frame> spatial_metric(
    const tnsr::aa<DataType, SpatialDim, Frame>& spacetime_metric) {
  tnsr::ii<DataType, SpatialDim, Frame> local_spatial_metric{
      get_size(get<0, 0>(spacetime_metric))};
  spatial_metric(make_not_null(&local_spatial_metric), spacetime_metric);
  return local_spatial_metric;
}

template <typename DataType, size_t SpatialDim, typename Frame>
KOKKOS_FUNCTION void spatial_metric(
    const gsl::not_null<tnsr::ii<DataType, SpatialDim, Frame>*> spatial_metric,
    const tnsr::aa<DataType, SpatialDim, Frame>& spacetime_metric) {
  for (size_t i = 0; i < SpatialDim; ++i) {
    for (size_t j = i; j < SpatialDim; ++j) {
      spatial_metric->get(i, j) = spacetime_metric.get(i + 1, j + 1);
    }
  }
}

template <typename DataType, size_t SpatialDim, typename Frame>
tnsr::aa<DataType, SpatialDim, Frame> induced_spatial_metric(
    const tnsr::aa<DataType, SpatialDim, Frame>& spacetime_metric,
    const Scalar<DataType>& lapse) {
  tnsr::aa<DataType, SpatialDim, Frame> result{
      get_size(get<0, 0>(spacetime_metric))};
  induced_spatial_metric(make_not_null(&result), spacetime_metric, lapse);
  return result;
}

template <typename DataType, size_t SpatialDim, typename Frame>
void induced_spatial_metric(
    gsl::not_null<tnsr::aa<DataType, SpatialDim, Frame>*> result,
    const tnsr::aa<DataType, SpatialDim, Frame>& spacetime_metric,
    const Scalar<DataType>& lapse) {
  for (size_t a = 0; a < SpatialDim + 1; a++) {
    for (size_t b = a; b < SpatialDim + 1; b++) {
      result->get(a, b) = spacetime_metric.get(a, b);
    }
  }
  result->get(0, 0) += square(get(lapse));
}
}  // namespace gr

#define DIM(data) BOOST_PP_TUPLE_ELEM(0, data)
#define DTYPE(data) BOOST_PP_TUPLE_ELEM(1, data)
#define FRAME(data) BOOST_PP_TUPLE_ELEM(2, data)

#define INSTANTIATE(_, data)                                                  \
  template tnsr::ii<DTYPE(data), DIM(data), FRAME(data)> gr::spatial_metric(  \
      const tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>& spacetime_metric); \
  template void gr::spatial_metric(                                           \
      const gsl::not_null<tnsr::ii<DTYPE(data), DIM(data), FRAME(data)>*>     \
          spatial_metric,                                                     \
      const tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>& spacetime_metric); \
  template tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>                      \
  gr::induced_spatial_metric(                                                 \
      const tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>& spacetime_metric,  \
      const Scalar<DTYPE(data)>& lapse);                                      \
  template void gr::induced_spatial_metric(                                   \
      const gsl::not_null<tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>*>     \
          result,                                                             \
      const tnsr::aa<DTYPE(data), DIM(data), FRAME(data)>& spacetime_metric,  \
      const Scalar<DTYPE(data)>& lapse);

GENERATE_INSTANTIATIONS(INSTANTIATE, (1, 2, 3),
                        SPECTRE_DEVICE_AND_HOST_TYPES((double),
                                                      (double, DataVector)),
                        (Frame::Grid, Frame::Inertial))

#undef DIM
#undef DTYPE
#undef FRAME
#undef INSTANTIATE
