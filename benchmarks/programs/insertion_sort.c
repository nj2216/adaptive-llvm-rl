#include <stdio.h>

#ifndef WORKLOAD_SCALE
#define WORKLOAD_SCALE 1
#endif
#define N (8192 * WORKLOAD_SCALE)

int main(void) {
  static int values[N];
  for (int i = 0; i < N; ++i) {
    values[i] = (int)(((unsigned)i * 1103515245u + 12345u) & 0x7fffu);
  }
  for (int i = 1; i < N; ++i) {
    int value = values[i];
    int j = i;
    while (j > 0 && values[j - 1] > value) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = value;
  }
  printf("%d %d %d\n", values[0], values[N / 2], values[N - 1]);
  return 0;
}
