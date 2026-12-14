// Source-isolated Mitsuba 3.9.1 scalar-mirror transfer experiment.
// This is NOT the rejected intrinsic-cache experiment: all intrinsic math runs.
#include <mitsuba/render/sensor.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/transform.h>
#include <mitsuba/core/bbox.h>
#include <array>

#pragma push_macro("final")
#pragma push_macro("MI_EXPORT_PLUGIN")
#define final
#undef MI_EXPORT_PLUGIN
#define MI_EXPORT_PLUGIN(Name)
#define PerspectiveCamera SO101PackedSourcePerspectiveCamera
#include SO101_UPSTREAM_PERSPECTIVE
#undef PerspectiveCamera
#pragma pop_macro("MI_EXPORT_PLUGIN")
#pragma pop_macro("final")

NAMESPACE_BEGIN(mitsuba)
template <typename Float, typename Spectrum>
class SO101PackedPerspective final : public SO101PackedSourcePerspectiveCamera<Float, Spectrum> {
public:
    using Base = SO101PackedSourcePerspectiveCamera<Float, Spectrum>;
    using Base::Base;
    using HostTransform = typename Base::ScalarAffineTransform4f;
    using DeviceTransform = typename Base::AffineTransform4f;

    void parameters_changed(const std::vector<std::string> &keys) override {
        if (keys.size() != 1 || keys.front() != "to_world" ||
            dr::width(this->m_to_world.value()) != 1) {
            Base::parameters_changed(keys);
            return;
        }
        // Retain original Sensor/Endpoint notifications, their transform update,
        // scalar synchronization and opacity, and the original scale rejection.
        ProjectiveCamera<Float, Spectrum>::parameters_changed(keys);
        if (this->m_to_world.scalar().has_scale())
            Throw("Scale factors in the camera-to-world transformation are not allowed!");

        DeviceTransform updated = this->m_to_world.value().update();
        // Evaluate the SAME original transform leaves before packing, so the
        // copy cannot fuse arithmetic through its storage operation. This exact
        // pack/unpack also runs in scalar CPU controls (not a skipped JIT branch).
        dr::eval(updated);
        dr::Array<Float, 32> leaves;
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j) {
                leaves.entry(4 * i + j) = updated.matrix.entry(i, j);
                leaves.entry(16 + 4 * i + j) = updated.inverse_transpose.entry(i, j);
            }
        std::array<float, 32> host;
        dr::store(host.data(), dr::detach(dr::ravel(leaves)));
        HostTransform scalar;
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j) {
                scalar.matrix.entry(i, j) = host[4 * i + j];
                scalar.inverse_transpose.entry(i, j) = host[16 + 4 * i + j];
            }
        // field<> has no independent scalar setter. Set its scalar mirror
        // through the public HostType assignment, then restore the original
        // DeviceType graph (including AD identities) via its public value().
        this->m_to_world = scalar;
        this->m_to_world.value() = updated;
        // Unlike the rejected candidate, retain EVERY original intrinsic update.
        this->update_camera_transforms();
    }
};

#undef MI_REGISTER_PLUGIN
#define MI_REGISTER_PLUGIN(cb, id, Name) \
    cb(id, "scalar_rgb", Name<float, Color<float, 3>>::Type, [](void *, const Properties &p) -> ref<Object> { return new Name<float, Color<float, 3>>(p); }); \
    cb(id, "llvm_ad_rgb", Name<dr::DiffArray<JitBackend::LLVM, float>, Color<dr::DiffArray<JitBackend::LLVM, float>, 3>>::Type, [](void *, const Properties &p) -> ref<Object> { return new Name<dr::DiffArray<JitBackend::LLVM, float>, Color<dr::DiffArray<JitBackend::LLVM, float>, 3>>(p); }); \
    cb(id, "metal_ad_rgb", Name<dr::DiffArray<JitBackend::Metal, float>, Color<dr::DiffArray<JitBackend::Metal, float>, 3>>::Type, [](void *, const Properties &p) -> ref<Object> { return new Name<dr::DiffArray<JitBackend::Metal, float>, Color<dr::DiffArray<JitBackend::Metal, float>, 3>>(p); });
MI_EXPORT_PLUGIN(SO101PackedPerspective)
NAMESPACE_END(mitsuba)
