#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif

#define N (80 * WORKLOAD_SCALE)
#define PASSES 800

int main(void) {
  static double image[N][N];
  static double output[N][N];
  static const double kernel[3][3] = {
      {1.0, 2.0, 1.0},
      {2.0, 4.0, 2.0},
      {1.0, 2.0, 1.0},
  };

  for (int row = 0; row < N; ++row) {
    for (int column = 0; column < N; ++column) {
      image[row][column] = (double)(((row + 3u) * (column + 5u)) % 101u);
    }
  }
  for (int pass = 0; pass < PASSES; ++pass) {
    for (int row = 1; row < N - 1; ++row) {
      for (int column = 1; column < N - 1; ++column) {
        double sum = 0.0;
        for (int kernel_row = -1; kernel_row <= 1; ++kernel_row) {
          for (int kernel_column = -1; kernel_column <= 1; ++kernel_column) {
            sum += image[row + kernel_row][column + kernel_column] *
                   kernel[kernel_row + 1][kernel_column + 1];
          }
        }
        output[row][column] = sum / 16.0;
      }
    }
    for (int row = 1; row < N - 1; ++row) {
      for (int column = 1; column < N - 1; ++column) {
        image[row][column] = output[row][column];
      }
    }
  }

  double checksum = 0.0;
  for (int row = 1; row < N - 1; ++row) {
    for (int column = 1; column < N - 1; ++column) {
      checksum += image[row][column] * (double)((row + column) % 17 + 1);
    }
  }
  printf("%.8f\n", checksum);
  return 0;
}
