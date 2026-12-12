#include <stdio.h>
#include <stdlib.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif
#define N (160 * WORKLOAD_SCALE)

int main(void) {
  static double a[N][N], b[N][N], c[N][N];
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      a[i][j] = (double)((i + j) % 17);
      b[i][j] = (double)((i * 3 + j) % 13);
    }
  }
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      for (int k = 0; k < N; ++k) {
        c[i][j] += a[i][k] * b[k][j];
      }
    }
  }
  unsigned long checksum = 0;
  for (int i = 0; i < N; ++i) {
    checksum += (unsigned long)c[i][(i * 7) % N];
  }
  printf("%lu\n", checksum);
  return checksum == 0;
}
