# HW4 Q1: Thread Scheduling and Execution Efficiency

Report section: `Q1.md`. Q1 is a pen-and-paper question; `warp_divergence.cu` is only used to check the answers.

## Reproduce
```bash
cd HW4/Q1
nvcc -O2 -arch=sm_75 warp_divergence.cu -o warp_divergence   # sm_75 (T4), sm_89 (L4), sm_90 (H100)
./warp_divergence          # runs the three cases: 800x600, 600x800, 600x899
./warp_divergence X Y      # any other picture size
```
For each case the program prints the grid size, the number of warps, and how many warps are fully inside, fully outside and divergent. The counts are taken on the GPU with `__ballot_sync` inside the PictureKernel and compared with a CPU reference (`MATCH`). It also checks that the output picture is 2 × input.
