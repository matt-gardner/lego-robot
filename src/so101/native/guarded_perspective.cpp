// An opt-in, source-isolated Mitsuba 3.9.1 perspective-camera experiment.
// The upstream source is supplied to the builder and hash-checked, not patched
// in site-packages. All ray, differential and importance implementations remain
// upstream. See scripts/build_guarded_perspective.py and docs for provenance.
#include <mitsuba/render/sensor.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/transform.h>
#include <mitsuba/core/bbox.h>

// Include the exact original implementation under a private class name, allowing
// derivation without editing its contents. All its headers were included above.
#pragma push_macro("final")
#pragma push_macro("MI_EXPORT_PLUGIN")
#define final
#undef MI_EXPORT_PLUGIN
#define MI_EXPORT_PLUGIN(Name)
#define PerspectiveCamera SO101SourcePerspectiveCamera
#include SO101_UPSTREAM_PERSPECTIVE
#undef PerspectiveCamera
#pragma pop_macro("MI_EXPORT_PLUGIN")
#pragma pop_macro("final")

NAMESPACE_BEGIN(mitsuba)
template <typename Float, typename Spectrum>
class SO101GuardedPerspective final : public SO101SourcePerspectiveCamera<Float, Spectrum> {
public:
    using Base = SO101SourcePerspectiveCamera<Float, Spectrum>;
    using Base::Base;

    void parameters_changed(const std::vector<std::string> &keys) override {
        // Only a *sole* extrinsics update is eligible. Empty, mixed and unknown
        // keys conservatively retain the entire original invalidation path.
        if (m_projection_warmed && keys.size() == 1 && keys.front() == "to_world") {
            ProjectiveCamera<Float, Spectrum>::parameters_changed(keys);
            if (this->m_to_world.scalar().has_scale())
                Throw("Scale factors in the camera-to-world transformation are not allowed!");
            this->m_to_world = this->m_to_world.value().update();
        } else {
            Base::parameters_changed(keys);
            // Constructor-time JIT constant folding can differ from evaluation
            // with opaque intrinsics. Retain the first original update before
            // reusing its projection (never reuse the constructor's cache).
            m_projection_warmed = true;
        }
    }
private:
    bool m_projection_warmed = false;
};

// RGB variants only. This avoids presenting untested spectral variants as usable.
#undef MI_REGISTER_PLUGIN
#define MI_REGISTER_PLUGIN(cb, id, Name) \
    cb(id, "scalar_rgb", Name<float, Color<float, 3>>::Type, [](void *, const Properties &p) -> ref<Object> { return new Name<float, Color<float, 3>>(p); }); \
    cb(id, "llvm_ad_rgb", Name<dr::DiffArray<JitBackend::LLVM, float>, Color<dr::DiffArray<JitBackend::LLVM, float>, 3>>::Type, [](void *, const Properties &p) -> ref<Object> { return new Name<dr::DiffArray<JitBackend::LLVM, float>, Color<dr::DiffArray<JitBackend::LLVM, float>, 3>>(p); }); \
    cb(id, "metal_ad_rgb", Name<dr::DiffArray<JitBackend::Metal, float>, Color<dr::DiffArray<JitBackend::Metal, float>, 3>>::Type, [](void *, const Properties &p) -> ref<Object> { return new Name<dr::DiffArray<JitBackend::Metal, float>, Color<dr::DiffArray<JitBackend::Metal, float>, 3>>(p); });

#ifdef SO101_BUILD_REFERENCE
MI_EXPORT_PLUGIN(SO101SourcePerspectiveCamera)
#else
MI_EXPORT_PLUGIN(SO101GuardedPerspective)
#endif
NAMESPACE_END(mitsuba)
