/**
 * XmodHost.h - a minimal host for one RVF external-module bundle.
 *
 * Does for a single bundle what RVF's ExternalModuleProcessor does: dlopen
 * <bundle>/librvf_module.so (RTLD_NOW | RTLD_LOCAL, the bundle's own deps via
 * its $ORIGIN/lib rpath), check the ABI version, create one context from
 * string key/values, describe it and run frames through process(). The
 * contract is ExternalModuleApi.h (identical to RVF's copy).
 *
 * tools/prism_vo_lf_pipeline uses it to run RVF's lf-depth bundle (the CUDA
 * light-field depth estimator) and the PRISM-VO bundle on raw frames — the same
 * installations RVF loads, no build-time coupling. Kept C++11 so PRISM-VO's own
 * -std=c++0x build can include it too.
 *
 * Failures throw std::runtime_error with the plugin's own message.
 */

#pragma once

#include "ExternalModuleApi.h"

#include <dlfcn.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace prism_vo_rvf {

class XmodHost {
public:
    typedef std::vector<std::pair<std::string, std::string> > Config;

    /// One output of a process() call; @c data is plugin-owned and valid
    /// until the next process() / destruction.
    struct Output {
        std::string name;
        int format = 0;
        const void* data = nullptr;
        int width = 0, height = 0, stride = 0;
        bool valid = false;
    };

    /// Load @p bundleDir/librvf_module.so and create a context with @p config
    /// on GPU @p device (-1 = plugin default).
    XmodHost(const std::string& bundleDir, const Config& config, int device) : bundle_(bundleDir) {
        const std::string lib = bundleDir + "/librvf_module.so";
        handle_ = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) throw std::runtime_error(std::string("cannot load ") + lib + ": " + dlerror());
        abiVersion_ = sym<uint32_t (*)()>("rvf_xmod_abi_version");
        getInfo_ = sym<int32_t (*)(RvfXmodInfo*)>("rvf_xmod_get_info");
        create_ = sym<int32_t (*)(const RvfXmodCreateParams*, RvfXmodContext**)>("rvf_xmod_create");
        describe_ = sym<int32_t (*)(RvfXmodContext*, RvfXmodIoDesc*)>("rvf_xmod_describe");
        process_ = sym<int32_t (*)(RvfXmodContext*, const RvfXmodFrameIn*, RvfXmodFrameOut*, uint32_t,
                                   const RvfXmodKV**, uint32_t*)>("rvf_xmod_process");
        destroy_ = sym<void (*)(RvfXmodContext*)>("rvf_xmod_destroy");
        lastError_ = sym<const char* (*)(const RvfXmodContext*)>("rvf_xmod_last_error");
        takeGeometry_ = reinterpret_cast<int32_t (*)(RvfXmodContext*, RvfXmodGeometry*)>(
            dlsym(handle_, "rvf_xmod_take_geometry"));   // optional export
        if (abiVersion_() != RVF_XMOD_ABI_VERSION)
            fail(lib + ": ABI version " + std::to_string(abiVersion_()) + ", this host speaks " +
                 std::to_string(RVF_XMOD_ABI_VERSION));

        RvfXmodInfo info;
        std::memset(&info, 0, sizeof(info));
        info.struct_size = sizeof(info);
        if (getInfo_(&info) != 0) fail(lib + ": get_info: " + lastError_(nullptr));
        name_ = std::string(info.name ? info.name : "?") + " " + (info.version ? info.version : "");

        std::vector<RvfXmodKV> kv;
        for (size_t i = 0; i < config.size(); ++i) {
            RvfXmodKV e = {config[i].first.c_str(), config[i].second.c_str()};
            kv.push_back(e);
        }
        RvfXmodCreateParams cp;
        std::memset(&cp, 0, sizeof(cp));
        cp.struct_size = sizeof(cp);
        cp.bundle_root = bundle_.c_str();
        cp.device_index = device;
        cp.config = kv.empty() ? nullptr : &kv[0];
        cp.num_config = static_cast<uint32_t>(kv.size());
        if (create_(&cp, &ctx_) != 0) fail(name_ + ": create: " + lastError_(nullptr));

        std::memset(&io_, 0, sizeof(io_));
        io_.struct_size = sizeof(io_);
        if (describe_(ctx_, &io_) != 0) fail(name_ + ": describe: " + lastError_(ctx_));
        if (io_.num_outputs < 1 || io_.num_outputs > RVF_XMOD_MAX_OUTPUTS)
            fail(name_ + ": describe returned " + std::to_string(io_.num_outputs) + " outputs");
        outputs_.resize(io_.num_outputs);
        for (uint32_t i = 0; i < io_.num_outputs; ++i) {
            outputs_[i].name = io_.outputs[i].name;
            outputs_[i].format = io_.outputs[i].format;
        }
    }

    ~XmodHost() { release(); }

    const std::string& name() const { return name_; }
    int inputFormat() const { return io_.input_format; }

    /// Index of the output called @p name, or -1.
    int outputIndex(const std::string& name) const {
        for (size_t i = 0; i < outputs_.size(); ++i)
            if (outputs_[i].name == name) return static_cast<int>(i);
        return -1;
    }

    /// An auxiliary input (multi-input extension), in describe() order.
    struct Aux {
        const void* data = nullptr;   ///< nullptr = unbound
        int width = 0, height = 0, stride = 0, format = 0;
    };

    /// Run one frame (format = inputFormat()), with the auxiliary inputs the
    /// plugin declared. The outputs stay valid until the next call.
    const std::vector<Output>& process(const void* data, int width, int height, int strideBytes,
                                       uint64_t frameNumber, uint64_t timestampUs, float exposureUs,
                                       const std::vector<Aux>& aux = std::vector<Aux>()) {
        std::vector<RvfXmodFrameIn> auxIn(aux.size());
        for (size_t i = 0; i < aux.size(); ++i) {
            RvfXmodFrameIn& a = auxIn[i];
            std::memset(&a, 0, sizeof(a));
            a.struct_size = sizeof(a);
            a.data = static_cast<const uint8_t*>(aux[i].data);
            a.width = aux[i].width;
            a.height = aux[i].height;
            a.stride_bytes = aux[i].stride;
            a.format = aux[i].format;
            a.timestamp_us = timestampUs;
            a.frame_number = frameNumber;
        }
        RvfXmodFrameIn in;
        std::memset(&in, 0, sizeof(in));
        in.struct_size = sizeof(in);
        in.data = static_cast<const uint8_t*>(data);
        in.width = width;
        in.height = height;
        in.stride_bytes = strideBytes;
        in.format = io_.input_format;
        in.timestamp_us = timestampUs;
        in.frame_number = frameNumber;
        in.exposure_us = exposureUs;
        in.source_id = "prism_vo_rvf";
        in.aux = auxIn.empty() ? nullptr : &auxIn[0];
        in.num_aux = static_cast<uint32_t>(auxIn.size());

        std::vector<RvfXmodFrameOut> outs(outputs_.size());
        for (size_t i = 0; i < outs.size(); ++i) {
            std::memset(&outs[i], 0, sizeof(outs[i]));
            outs[i].struct_size = sizeof(outs[i]);
        }
        const RvfXmodKV* meta = nullptr;
        uint32_t nmeta = 0;
        if (process_(ctx_, &in, &outs[0], static_cast<uint32_t>(outs.size()), &meta, &nmeta) != 0)
            throw std::runtime_error(name_ + ": process(frame " + std::to_string(frameNumber) +
                                     "): " + lastError_(ctx_));
        for (size_t i = 0; i < outs.size(); ++i) {
            Output& o = outputs_[i];
            o.valid = outs[i].valid != 0 && outs[i].data != nullptr;
            o.data = outs[i].data;
            o.width = outs[i].width;
            o.height = outs[i].height;
            o.stride = outs[i].stride_bytes;
        }
        return outputs_;
    }

    uint32_t numAuxInputs() const { return io_.num_aux_inputs; }

    /// Geometry of the last processed frame (rvf_xmod_take_geometry). False
    /// when the plugin does not export it.
    bool takeGeometry(RvfXmodGeometry& out) {
        if (!takeGeometry_) return false;
        std::memset(&out, 0, sizeof(out));
        out.struct_size = sizeof(out);
        if (takeGeometry_(ctx_, &out) != 0)
            throw std::runtime_error(name_ + ": take_geometry: " + lastError_(ctx_));
        return true;
    }

private:
    XmodHost(const XmodHost&);
    XmodHost& operator=(const XmodHost&);

    template <typename F>
    F sym(const char* name) {
        void* p = dlsym(handle_, name);
        if (!p) fail(bundle_ + "/librvf_module.so does not export " + name);
        return reinterpret_cast<F>(p);
    }

    void release() {
        if (ctx_ && destroy_) destroy_(ctx_);
        ctx_ = nullptr;
        // The library stays loaded: a CUDA plugin may still have runtime
        // teardown registered, and unloading it is not needed by any caller.
    }

    [[noreturn]] void fail(const std::string& msg) {
        release();
        throw std::runtime_error(msg);
    }

    std::string bundle_, name_;
    void* handle_ = nullptr;
    RvfXmodContext* ctx_ = nullptr;
    RvfXmodIoDesc io_;
    std::vector<Output> outputs_;

    uint32_t (*abiVersion_)() = nullptr;
    int32_t (*getInfo_)(RvfXmodInfo*) = nullptr;
    int32_t (*create_)(const RvfXmodCreateParams*, RvfXmodContext**) = nullptr;
    int32_t (*describe_)(RvfXmodContext*, RvfXmodIoDesc*) = nullptr;
    int32_t (*process_)(RvfXmodContext*, const RvfXmodFrameIn*, RvfXmodFrameOut*, uint32_t,
                        const RvfXmodKV**, uint32_t*) = nullptr;
    void (*destroy_)(RvfXmodContext*) = nullptr;
    const char* (*lastError_)(const RvfXmodContext*) = nullptr;
    int32_t (*takeGeometry_)(RvfXmodContext*, RvfXmodGeometry*) = nullptr;
};

}  // namespace prism_vo_rvf
