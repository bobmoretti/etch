// Shared shader definitions, including single sampler and single linear texture array

[[vk::binding(0, 0)]] public SamplerState linearSampler;

// Indexed by texture slot.
[[vk::binding(1, 0)]] public Texture2D textures[];

// Represents an slice of type `T`, intended to be sent via push constants from the CPU side
// via a c repr GpuSlice<T> struct .
public struct GpuSlice<T> {
    public T* data;
    public uint count;
    uint padding;
};
