
#include <stdio.h>
#include <sys/time.h>
#include <random>

__global__ void reduction_kernel(unsigned int *input, /*@ add other needed parameters here */) {
  
  //@@ Insert code below to compute reduction using shared memory and atomics


}


int main(int argc, char **argv) {
  
  int inputLength;

  //@@ Insert code below to read in inputLength from args
  printf("The input length is %d\n", inputLength);
  
  /*@ add other needed data allocation on CPU and GPU here */

  
  //@@ Insert code below to initialize the input array with random values on CPU


  //@@ Insert code below to create reference result in CPU and add a timer


  //@@ Insert code to copy data from CPU to the GPU


  //@@ Initialize the grid and block dimensions here


  //@@ Launch the GPU Kernel here and add a timer


  //@@ Copy the GPU memory back to the CPU here


  //@@ Insert code below to compare the output with the reference


  //@@ Free memory here


  return 0;
}

