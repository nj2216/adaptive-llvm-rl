#include <stdio.h>

#define N 250000

int main(void) {
  static double left[N], right[N];
  double total = 0.0;
  for (int i = 0; i < N; ++i) {
    left[i] = (double)(i % 101) * 0.03125;
    right[i] = (double)((i * 7) % 97) * 0.0625;
    total += left[i] * right[i];
  }
  printf("%.6f\n", total);
  return 0;
}
