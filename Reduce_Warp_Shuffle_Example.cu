#include <iostream>
#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <cmath>
#include <chrono>
#define BLOCK_SIZE 256

__global__ void reducenaive(const float* din, float* dout, int n) {
    // the __shared__ is used to create a varibal;e which can use a block super fast shared memory.
    __shared__ float sdata[BLOCK_SIZE];
    //local id of the thread
    unsigned int tid = threadIdx.x;
    // global id of the thread
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    //condition checker so that the extra thread just passes on 
    sdata[tid] = ( i < n) ? din[i] : 0.0f;
    __syncthreads();
    for (unsigned int stride = 1; stride < blockDim.x; stride *=2) {
        if (tid%(2*stride) == 0) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) dout[blockIdx.x] = sdata[0];
}
__global__ void reducestride(const float* din, float* dout, int n) {
    __shared__ float sdata[BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
    sdata[tid] = (i < n) ? din[i] : 0.0f;
    __syncthreads();
    for (unsigned int stride = blockDim.x /2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dout[blockIdx.x] = sdata[0];
    }
} 

__device__ inline float warpreductionsum(float val) {
    val += __shfl_down_sync(0xffffffff,val,16);
    val += __shfl_down_sync(0xffffffff,val,8);
    val += __shfl_down_sync(0xffffffff,val,4);
    val += __shfl_down_sync(0xffffffff,val,2);
    val += __shfl_down_sync(0xffffffff,val,1);
    return val;
}
__global__ void reducewarpshuffle(const float* din, float* dout, int n) {
    __shared__ float sdata[32];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = (i < n) ? din[i] : 0.0f;
    int lane = tid % 32;
    int warpid = tid / 32;
    sum = warpreductionsum(sum);
    if (lane == 0) { sdata[warpid] = sum;}
    __syncthreads();
    sum = (tid < (blockDim.x / 32)) ? sdata[lane] : 0.0f;\
    if (warpid == 0) {
        sum = warpreductionsum(sum);
        if (lane == 0) {
            dout[blockIdx.x ] = sum;
        }
    }
}

void runAndVerify(const char* name,void(kernel)(const float*,float*,int),const float* din,float* dout,std::vector<float>& hout,int n , int blocks,double expectedsum,float cputime) {
    cudaMemset(dout,0,blocks*sizeof(float));
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    kernel<<<blocks, BLOCK_SIZE>>>(din,dout,n);
    cudaDeviceSynchronize();
    cudaEventRecord(start);
    const int iteration = 50;
    for (int i =0;i < iteration ;i++) {
        kernel<<<blocks, BLOCK_SIZE>>>(din,dout,n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float totalms = 0.0f;
    cudaEventElapsedTime(&totalms,start,stop);
    float avgms = totalms/iteration;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaMemcpy(hout.data(),dout,blocks*sizeof(float),cudaMemcpyDeviceToHost);
    double gpusum = 0.0;
    for (int i =0;i < blocks; i++) {
        gpusum += hout[i];
    }
    bool match = (std::abs(gpusum -expectedsum) < 1e-3);
    std::cout << "\n" <<"Time : " << avgms << "ms" << "(" << (cputime/avgms) << "x fastere than cpu ) \n" << "answer  : " << (long long)gpusum << "| Match cpu : " <<(match ? "passed" : "failed") << "\n\n";

}

double cpu_addition(const std::vector<float>& hin,float& cputime) {
    auto start = std::chrono::high_resolution_clock::now();
    double sum =0.0;
    for (size_t i = 0; i<hin.size();++i) {
        sum += hin[i];
    }
    auto stop = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> elapsed = stop - start;
    cputime=elapsed.count();
    return sum;
}

int main() {
    const int N = 16*1024*1024;
    const size_t bytes = N * sizeof(float);
    const int numblocks = (N + BLOCK_SIZE -1)/BLOCK_SIZE;
    std::vector<float> hin(N,1.0f);
    std::vector<float> hout(numblocks);
    float cputime =0.0f;
    float *din = nullptr;
    float *dout = nullptr;
    cudaMalloc(&din,bytes);
    cudaMalloc(&dout, numblocks*sizeof(float));
    cudaMemcpy(din,hin.data(),bytes,cudaMemcpyHostToDevice);
    double cpuSum = cpu_addition(hin,cputime);
    std::cout << "0. CPU Doing The Sum \n" <<"Time : " << cputime << "ms/s \n" << "Answer : " << (long long)cpuSum << "\n\n";
    runAndVerify("1. Naive Reduction (Divergent)",reducenaive, din, dout, hout, N, numblocks, cpuSum, cputime);
    runAndVerify("2. Strided Reduction (Warp-Aligned)",reducestride, din, dout, hout, N, numblocks, cpuSum, cputime);
    runAndVerify("3. Warp Shuffle (Register Level)",reducewarpshuffle, din, dout, hout, N, numblocks, cpuSum, cputime);

}