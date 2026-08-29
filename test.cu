#include <stdio.h>

__global__ void hello()
{
    int id = threadIdx.x;
    printf("Hello from GPU thread %d\n", id);
}

int main()
{
    hello<<<1, 64>>>();
    cudaDeviceSynchronize();

    return 0;
}
