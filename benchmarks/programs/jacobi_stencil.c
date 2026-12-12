#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif
#define N (160 * WORKLOAD_SCALE)
#define STEPS (48 * WORKLOAD_SCALE)

int main(void) {
  static double a[N][N], b[N][N];
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      a[i][j] = (double)(i * N + j);
    }
  }
  for (int t = 0; t < STEPS; ++t) {
    for (int i = 1; i < N - 1; ++i) {
      for (int j = 1; j < N - 1; ++j) {
        b[i][j] =
            (a[i - 1][j] + a[i + 1][j] + a[i][j - 1] + a[i][j + 1]) * 0.25;
      }
    }
    for (int i = 1; i < N - 1; ++i) {
      for (int j = 1; j < N - 1; ++j) {
        a[i][j] = b[i][j];
      }
    }
  }
  printf("%.0f\n", a[N / 2][N / 2]);
  return 0;
}
