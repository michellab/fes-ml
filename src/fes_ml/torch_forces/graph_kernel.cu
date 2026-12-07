// A CUDA kernel for openmm-torch's PythonTorchForce that replays a CUDA graph from C++.
//
// openmm-torch calls the Python computation of a PythonTorchForce at every evaluation, and reads
// the energy on the host, which makes the host wait for the GPU. This kernel calls the computation
// only until the computation offers a CUDA graph (see fes_ml's PythonComputation). From then on,
// each evaluation copies the positions, box and parameters into the graph's inputs, replays the
// graph on OpenMM's stream, and adds the forces and the energy into OpenMM's buffers on the GPU:
// no Python, and no wait. The graph must belong to OpenMM's CUDA context, so OpenMM must use the
// primary context (fes_ml.share_cuda_context); otherwise the kernel always calls the computation.
//
// The ML model and the MM forces then run at the same time: at the start of each force evaluation
// (an OpenMM ForcePreComputation), the kernel copies the inputs on OpenMM's stream and replays the
// graph on a stream of its own, which waits only for that copy. At the end of the evaluation (a
// ForcePostComputation, after the nonbonded kernels), OpenMM's stream waits for the graph and adds
// its forces and energy. In between, OpenMM queues all the MM forces, which run alongside the
// model. FES_ML_OVERLAP=0 turns this off.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include "openmm/OpenMMException.h"
#include "openmm/State.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/cuda/CudaContext.h"
#include "openmm/cuda/CudaPlatform.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/KernelFactory.h"
#include "PythonTorchForce.h"
#include "TorchKernels.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace OpenMM;
using namespace TorchPlugin;

namespace {

constexpr int MAX_SCALARS = 64;

struct Scalars {
    double values[MAX_SCALARS];
    int count;
};

// What the computation offers during a call: a graph and its static buffers
struct Offer {
    bool set = false;
    long long graphExec = 0;
    long long positions = 0, scalars = 0, energy = 0, forces = 0;
    int numParticles = 0;
    bool doubleInputs = false, doubleEnergy = false, doubleForces = false, periodic = false;
    std::vector<std::string> parameters;
};

thread_local Offer pendingOffer;

#define CHECK_CUDA(call, message)                                                                      \
    {                                                                                                  \
        CUresult result_ = (call);                                                                     \
        if (result_ != CUDA_SUCCESS)                                                                   \
            throw OpenMMException(std::string(message) + " (CUDA error " + std::to_string(result_) + ")"); \
    }

template <typename T>
__global__ void copyPositions(const float4* posq, const float4* correction, const int* rowOfSorted, T* out, int numAtoms) {
    for (int atom = blockIdx.x * blockDim.x + threadIdx.x; atom < numAtoms; atom += blockDim.x * gridDim.x) {
        int row = rowOfSorted[atom];
        if (row < 0)
            continue;
        float4 p = posq[atom];
        if (correction != nullptr) {
            float4 c = correction[atom];
            out[3 * row] = (T) ((double) p.x + (double) c.x);
            out[3 * row + 1] = (T) ((double) p.y + (double) c.y);
            out[3 * row + 2] = (T) ((double) p.z + (double) c.z);
        } else {
            out[3 * row] = (T) p.x;
            out[3 * row + 1] = (T) p.y;
            out[3 * row + 2] = (T) p.z;
        }
    }
}

template <typename T>
__global__ void copyPositionsDouble(const double4* posq, const int* rowOfSorted, T* out, int numAtoms) {
    for (int atom = blockIdx.x * blockDim.x + threadIdx.x; atom < numAtoms; atom += blockDim.x * gridDim.x) {
        int row = rowOfSorted[atom];
        if (row < 0)
            continue;
        double4 p = posq[atom];
        out[3 * row] = (T) p.x;
        out[3 * row + 1] = (T) p.y;
        out[3 * row + 2] = (T) p.z;
    }
}

template <typename T>
__global__ void setScalars(Scalars scalars, T* out) {
    int i = threadIdx.x;
    if (i < scalars.count)
        out[i] = (T) scalars.values[i];
}

template <typename T>
__global__ void addForces(const T* forces, long long* forceBuffer, const int* rowOfSorted, int numAtoms, int paddedNumAtoms) {
    for (int atom = blockIdx.x * blockDim.x + threadIdx.x; atom < numAtoms; atom += blockDim.x * gridDim.x) {
        int row = rowOfSorted[atom];
        if (row < 0)
            continue;
        forceBuffer[atom] += (long long) (forces[3 * row] * (T) 0x100000000);
        forceBuffer[atom + paddedNumAtoms] += (long long) (forces[3 * row + 1] * (T) 0x100000000);
        forceBuffer[atom + 2 * paddedNumAtoms] += (long long) (forces[3 * row + 2] * (T) 0x100000000);
    }
}

template <typename E, typename B>
__global__ void addEnergy(const E* energy, B* energyBuffer) {
    energyBuffer[0] += (B) energy[0];
}

class GraphPythonTorchForceKernel : public CalcPythonTorchForceKernel {
public:
    GraphPythonTorchForceKernel(std::string name, const Platform& platform, CudaContext& cu)
        : CalcPythonTorchForceKernel(name, platform), cu(cu) {}

    ~GraphPythonTorchForceKernel() {
        ContextSelector selector(cu);
        if (preComputation != nullptr)
            preComputation->owner = nullptr;  // OpenMM deletes them with its context
        if (postComputation != nullptr)
            postComputation->owner = nullptr;
        if (side != 0) {
            cuStreamSynchronize(side);
            cuEventDestroy(ready);
            cuEventDestroy(done);
            cuStreamDestroy(side);
        }
        if (rowOfSorted != 0)
            cuMemFree(rowOfSorted);
    }

    void initialize(const ContextImpl& context, const PythonTorchForce& force) override {
        ContextSelector selector(cu);
        computation = &force.getComputation();
        contextImpl = const_cast<ContextImpl*>(&context);
        forceGroup = force.getForceGroup();
        usePeriodic = force.usesPeriodicBoundaryConditions();
        particles = force.getParticles();
        numParticles = particles.empty() ? context.getSystem().getNumParticles() : (int) particles.size();
        CUcontext primary;
        CHECK_CUDA(cuDevicePrimaryCtxRetain(&primary, cu.getDevice()), "Error retaining the primary context");
        cuDevicePrimaryCtxRelease(cu.getDevice());
        if (primary != cu.getContext())
            throw OpenMMException("fes-ml's PythonTorchForce kernel needs OpenMM to use the primary CUDA context (fes_ml.share_cuda_context)");
        CHECK_CUDA(cuMemAlloc(&rowOfSorted, cu.getPaddedNumAtoms() * sizeof(int)), "Error allocating the atom map");
        sortParticles();
        cu.addReorderListener(new ReorderListener(*this));
        const char* overlap = std::getenv("FES_ML_OVERLAP");
        if (overlap == nullptr || std::strcmp(overlap, "0") != 0) {
            CHECK_CUDA(cuStreamCreate(&side, CU_STREAM_NON_BLOCKING), "Error creating a stream");
            CHECK_CUDA(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING), "Error creating an event");
            CHECK_CUDA(cuEventCreate(&done, CU_EVENT_DISABLE_TIMING), "Error creating an event");
            preComputation = new PreComputation(*this);
            cu.addPreComputation(preComputation);
            postComputation = new PostComputation(*this);
            cu.addPostComputation(postComputation);
        }
    }

    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override {
        if (cu.getContextIndex() != 0)
            return 0.0;
        if (pending)
            return 0.0;  // launched at the start of the evaluation; finish() adds the results
        if (graphExec != 0)
            return replay(context, includeForces, includeEnergy);
        return callComputation(context, includeForces, includeEnergy);
    }

    void sortParticles() {
        // rowOfSorted[atom] is the row of OpenMM's sorted atom in the computation's positions, or -1
        const std::vector<int>& order = cu.getAtomIndex();
        std::vector<int> rowOfAtom(cu.getNumAtoms(), -1);
        if (particles.empty())
            for (int i = 0; i < numParticles; i++)
                rowOfAtom[i] = i;
        else
            for (int i = 0; i < (int) particles.size(); i++)
                rowOfAtom[particles[i]] = i;
        std::vector<int> rows(cu.getPaddedNumAtoms(), -1);
        for (int i = 0; i < cu.getNumAtoms(); i++)
            rows[i] = rowOfAtom[order[i]];
        ContextSelector selector(cu);
        CHECK_CUDA(cuMemcpyHtoD(rowOfSorted, rows.data(), rows.size() * sizeof(int)), "Error uploading the atom map");
    }

    // At the start of a force evaluation that includes this force: launch the graph on the side stream
    void start(int groups) {
        if (graphExec == 0 || cu.getContextIndex() != 0 || (groups & (1 << forceGroup)) == 0)
            return;
        ContextSelector selector(cu);
        CUstream stream = cu.getCurrentStream();
        copyInputs(*contextImpl);
        CHECK_CUDA(cuEventRecord(ready, stream), "Error recording an event");
        CHECK_CUDA(cuStreamWaitEvent(side, ready, 0), "Error waiting for an event");
        CHECK_CUDA(cuGraphLaunch((CUgraphExec) graphExec, side), "Error replaying the CUDA graph of a PythonTorchForce");
        CHECK_CUDA(cuEventRecord(done, side), "Error recording an event");
        pending = true;
    }

    // At the end of the evaluation: OpenMM's stream waits for the graph, then adds its results
    void finish(bool includeForces, bool includeEnergy) {
        if (!pending)
            return;
        ContextSelector selector(cu);
        pending = false;
        CHECK_CUDA(cuStreamWaitEvent(cu.getCurrentStream(), done, 0), "Error waiting for the CUDA graph");
        addResults(includeForces, includeEnergy);
    }

private:
    class PreComputation : public ComputeContext::ForcePreComputation {
    public:
        PreComputation(GraphPythonTorchForceKernel& owner) : owner(&owner) {}
        void computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) override {
            if (owner != nullptr)
                owner->start(groups);
        }
        GraphPythonTorchForceKernel* owner;
    };

    class PostComputation : public ComputeContext::ForcePostComputation {
    public:
        PostComputation(GraphPythonTorchForceKernel& owner) : owner(&owner) {}
        double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) override {
            if (owner != nullptr)
                owner->finish(includeForces, includeEnergy);
            return 0.0;  // the energy is in OpenMM's energy buffer
        }
        GraphPythonTorchForceKernel* owner;
    };

    class ReorderListener : public ComputeContext::ReorderListener {
    public:
        ReorderListener(GraphPythonTorchForceKernel& owner) : owner(owner) {}
        void execute() override { owner.sortParticles(); }

    private:
        GraphPythonTorchForceKernel& owner;
    };

    int blocks() const { return std::min(cu.getNumThreadBlocks(), (cu.getNumAtoms() + 127) / 128); }

    template <typename T>
    void launchCopyPositions(T* out) {
        CUstream stream = cu.getCurrentStream();
        if (cu.getUseDoublePrecision())
            copyPositionsDouble<T><<<blocks(), 128, 0, stream>>>((const double4*) cu.getPosq().getDevicePointer(), (const int*) rowOfSorted, out, cu.getNumAtoms());
        else {
            const float4* correction = cu.getUseMixedPrecision() ? (const float4*) cu.getPosqCorrection().getDevicePointer() : nullptr;
            copyPositions<T><<<blocks(), 128, 0, stream>>>((const float4*) cu.getPosq().getDevicePointer(), correction, (const int*) rowOfSorted, out, cu.getNumAtoms());
        }
    }

    template <typename T>
    void launchAddForces(const T* forces) {
        addForces<T><<<blocks(), 128, 0, cu.getCurrentStream()>>>(forces, (long long*) cu.getLongForceBuffer().getDevicePointer(), (const int*) rowOfSorted,
                                                                 cu.getNumAtoms(), cu.getPaddedNumAtoms());
    }

    Scalars scalarValues(ContextImpl& context) {
        Scalars scalars;
        scalars.count = 0;
        if (usePeriodic) {
            Vec3 box[3];
            context.getPeriodicBoxVectors(box[0], box[1], box[2]);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    scalars.values[scalars.count++] = box[i][j];
        }
        for (const std::string& name : parameters)
            scalars.values[scalars.count++] = context.getParameter(name);
        return scalars;
    }

    // Copy the positions, box and parameters into the graph's inputs, on OpenMM's stream
    void copyInputs(ContextImpl& context) {
        CUstream stream = cu.getCurrentStream();
        Scalars scalars = scalarValues(context);
        if (doubleInputs) {
            launchCopyPositions<double>((double*) positionsPtr);
            setScalars<double><<<1, MAX_SCALARS, 0, stream>>>(scalars, (double*) scalarsPtr);
        } else {
            launchCopyPositions<float>((float*) positionsPtr);
            setScalars<float><<<1, MAX_SCALARS, 0, stream>>>(scalars, (float*) scalarsPtr);
        }
    }

    double replay(ContextImpl& context, bool includeForces, bool includeEnergy) {
        ContextSelector selector(cu);
        copyInputs(context);
        CHECK_CUDA(cuGraphLaunch((CUgraphExec) graphExec, cu.getCurrentStream()), "Error replaying the CUDA graph of a PythonTorchForce");
        addResults(includeForces, includeEnergy);
        return 0.0;  // the energy is in OpenMM's energy buffer
    }

    // Add the graph's forces and energy into OpenMM's buffers, on OpenMM's stream
    void addResults(bool includeForces, bool includeEnergy) {
        CUstream stream = cu.getCurrentStream();
        if (includeForces) {
            if (doubleForces)
                launchAddForces<double>((const double*) forcesPtr);
            else
                launchAddForces<float>((const float*) forcesPtr);
        }
        if (includeEnergy) {
            bool doubleBuffer = cu.getUseDoublePrecision() || cu.getUseMixedPrecision();
            void* buffer = (void*) cu.getEnergyBuffer().getDevicePointer();
            if (doubleEnergy && doubleBuffer)
                addEnergy<double, double><<<1, 1, 0, stream>>>((const double*) energyPtr, (double*) buffer);
            else if (doubleEnergy)
                addEnergy<double, float><<<1, 1, 0, stream>>>((const double*) energyPtr, (float*) buffer);
            else if (doubleBuffer)
                addEnergy<float, double><<<1, 1, 0, stream>>>((const float*) energyPtr, (double*) buffer);
            else
                addEnergy<float, float><<<1, 1, 0, stream>>>((const float*) energyPtr, (float*) buffer);
        }
    }

    double callComputation(ContextImpl& context, bool includeForces, bool includeEnergy) {
        ContextSelector selector(cu);
        CUstream stream = cu.getCurrentStream();
        auto options = torch::TensorOptions()
                           .device(torch::kCUDA, cu.getDeviceIndex())
                           .dtype(cu.getUseDoublePrecision() ? torch::kFloat64 : torch::kFloat32);
        if (!posTensor.defined())
            posTensor = torch::empty({numParticles, 3}, options);
        if (cu.getUseDoublePrecision())
            launchCopyPositions<double>(posTensor.data_ptr<double>());
        else
            launchCopyPositions<float>(posTensor.data_ptr<float>());
        State::StateBuilder builder(context.getTime(), context.getStepCount());
        builder.setParameters(context.getParameters());
        if (usePeriodic) {
            Vec3 a, b, c;
            context.getPeriodicBoxVectors(a, b, c);
            builder.setPeriodicBoxVectors(a, b, c);
        }
        State state = builder.getState();
        torch::Tensor forces;
        double energy;
        pendingOffer = Offer();
        {
            // The computation runs on OpenMM's stream, after the positions were copied
            c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, cu.getDeviceIndex()));
            torch::Tensor positions = posTensor.detach().requires_grad_(true);
            forces = computation->compute(state, positions, energy);
            if (includeForces) {
                forces = forces.to(options.dtype()).contiguous();
                if (cu.getUseDoublePrecision())
                    launchAddForces<double>(forces.data_ptr<double>());
                else
                    launchAddForces<float>(forces.data_ptr<float>());
            }
        }
        accept(pendingOffer);
        pendingOffer = Offer();
        return includeEnergy ? energy : 0.0;
    }

    void accept(const Offer& offer) {
        if (!offer.set || offer.numParticles != numParticles || offer.periodic != usePeriodic)
            return;
        if ((int) offer.parameters.size() + (usePeriodic ? 9 : 0) > MAX_SCALARS)
            return;
        graphExec = offer.graphExec;
        positionsPtr = offer.positions;
        scalarsPtr = offer.scalars;
        energyPtr = offer.energy;
        forcesPtr = offer.forces;
        doubleInputs = offer.doubleInputs;
        doubleEnergy = offer.doubleEnergy;
        doubleForces = offer.doubleForces;
        parameters = offer.parameters;
    }

    CudaContext& cu;
    ContextImpl* contextImpl = nullptr;
    int forceGroup = 0;
    CUstream side = 0;
    CUevent ready = 0, done = 0;
    bool pending = false;
    PreComputation* preComputation = nullptr;
    PostComputation* postComputation = nullptr;
    const PythonTorchForceComputation* computation = nullptr;
    bool usePeriodic = false;
    std::vector<int> particles;
    int numParticles = 0;
    CUdeviceptr rowOfSorted = 0;
    torch::Tensor posTensor;
    long long graphExec = 0, positionsPtr = 0, scalarsPtr = 0, energyPtr = 0, forcesPtr = 0;
    bool doubleInputs = false, doubleEnergy = false, doubleForces = false;
    std::vector<std::string> parameters;
};

class GraphKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        CudaPlatform::PlatformData& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        CudaContext& cu = *data.contexts[0];
        if (name == CalcPythonTorchForceKernel::Name())
            return new GraphPythonTorchForceKernel(name, platform, cu);
        throw OpenMMException((std::string("GraphKernelFactory: unknown kernel ") + name).c_str());
    }
};

bool registered = false;

void registerKernel() {
    // Replaces openmm-torch's CUDA kernel for PythonTorchForce in Contexts created from now on
    if (registered)
        return;
    Platform& platform = Platform::getPlatformByName("CUDA");
    platform.registerKernelFactory(CalcPythonTorchForceKernel::Name(), new GraphKernelFactory());
    registered = true;
}

void offer(long long graphExec, long long positions, long long scalars, long long energy, long long forces, int numParticles,
           bool doubleInputs, bool doubleEnergy, bool doubleForces, bool periodic, std::vector<std::string> parameters) {
    pendingOffer.set = true;
    pendingOffer.graphExec = graphExec;
    pendingOffer.positions = positions;
    pendingOffer.scalars = scalars;
    pendingOffer.energy = energy;
    pendingOffer.forces = forces;
    pendingOffer.numParticles = numParticles;
    pendingOffer.doubleInputs = doubleInputs;
    pendingOffer.doubleEnergy = doubleEnergy;
    pendingOffer.doubleForces = doubleForces;
    pendingOffer.periodic = periodic;
    pendingOffer.parameters = std::move(parameters);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("register_kernel", &registerKernel, "Use this kernel for PythonTorchForce on CUDA in new Contexts");
    m.def("offer", &offer, "Offer a CUDA graph to the kernel that is calling the computation");
}
